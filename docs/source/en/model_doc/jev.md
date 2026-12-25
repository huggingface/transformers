<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-11-09.*

# JEV

> [!WARNING]
> Decision models, the `decision` pipeline and `DecisionConfig` are experimental: their API may change at any time, without deprecation.

JEV is a decision head that scores single-token labels with a linear layer at the last token of the prompt, soft-capped like the logits of a language model head. It was introduced by [JEV](https://huggingface.co/autotrust/JEV-9B) and is also used by [GEV](https://huggingface.co/autotrust/GEV-26B-Decide).

[`JevForDecision`] is the model of the checkpoint and its head, like a `ForCausalLM` is the model and its `lm_head`. It
reads the files that the checkpoint ships its head with, next to its weights (`readout.safetensors` and
`decision_config.json` for vLLM decision models, `head.safetensors` and `judge_config.json` for JEV).

```python
from transformers import pipeline

decide = pipeline("decision", model="autotrust/GEV-26B-Decide")
decide(
    {
        "state": "I was charged twice for my order and want a refund.",
        "questions": {"refund": {"type": "noul", "instructions": "Is a refund requested?"}},
    }
)
```

See the [decision pipeline](../main_classes/pipelines#transformers.DecisionPipeline) for image assets.

## Inference with JevProcessor

[`JevProcessor`] uses the checkpoint's chat template to render one prompt per question or a single prompt for all
questions. For each prompt, pass the inputs and parsed questions from `render()` to `model.decide()`. Use
`Question.answer()` to turn the probabilities into answers.

> [!IMPORTANT]
> `from_pretrained` does not load the LoRA of checkpoints that keep it in a subfolder (`decision_config.adapter`, e.g.
> `adapter/` for JEV). The pipeline loads it for you; without the pipeline, call `load_adapter` yourself as below, or
> the model answers with the base weights.

```python
import torch
from transformers import AutoTokenizer, JevForDecision, JevProcessor

repo = "autotrust/JEV-9B"
model = JevForDecision.from_pretrained(repo, dtype=torch.bfloat16, device_map="auto")
tokenizer, config = AutoTokenizer.from_pretrained(repo), model.decision_config  # read from the checkpoint's files
if config.adapter:  # JEV keeps its LoRA in a subfolder: `from_pretrained` doesn't load it, the pipeline does
    model.load_adapter(repo, adapter_kwargs={"subfolder": config.adapter})

decision_processor = JevProcessor(tokenizer, config)
request = {
    "state": "I was charged twice for my order and I want my money back today.",
    "questions": {
        "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
        "urgency": {"type": "score", "criteria": ["Can wait", "This week", "Today", "Now"]},
    },
}
answers = {}
for inputs, questions in decision_processor.render(request):
    scores = model.decide(**inputs, decision_questions=questions)
    answers |= {q.name: q.answer(s.softmax(-1).tolist()) for q, s in zip(questions, scores)}
```

The same head reads the 255 answer codes of [pplx-decider](https://huggingface.co/perplexity-ai/pplx-decider-v1.1-27b)
and [d3](https://huggingface.co/vllm-sr/d3), whose Qwen3.5 backbone attends to the whole prompt
(`is_causal=False` in the `text_config` of their `JevForDecision`). Their head (`readout.safetensors`) and settings
(`decision_config.json`) are read as they are, next to their weights:

```python
pipeline("decision", model="vllm-sr/d3")(request)  # or perplexity-ai/pplx-decider-v1.1-27b
```

## Training

[JEV](https://huggingface.co/autotrust/JEV-9B#training-details) uses KL divergence over the active options and adds
half the ranked probability score for ordered Score questions.

Call [`JevProcessor`] with one target distribution per question. JEV accepts one rendered prompt per batch.
If the template renders a separate prompt for each question, train on one question at a time.
Pass a dictionary keyed by option name. The processor orders the probabilities and assigns zero to omitted options.
You can also pass a sequence starting with zero for the null option, followed by probabilities in option order.
For yes/no questions, the checkpoint sets this order in `config.noul_options`.

```python
refund_request = {"state": request["state"], "questions": {"refund": request["questions"]["refund"]}}

model.train()
probabilities = {"true": 0.9, "false": 0.1}
batch = decision_processor(refund_request, targets=[probabilities])
outputs = model(**batch.to(model.device))
outputs.loss.backward()
```

Pass `loss_weights` with shape `(1, num_questions)` to weight individual questions. The loss is divided by the number
of valid questions. If your `Trainer` dataset includes a `loss_weights` column, set `remove_unused_columns=False`
to pass it through to the model.

In a custom accumulation loop, pass the total valid-question count as `num_items_in_batch` to weight prompts with
different numbers of questions correctly. The standard `Trainer` averages the microbatch losses.

## JevConfig

[[autodoc]] JevConfig

## JevProcessor

See [decision processors](../main_classes/processors#decision-processors) for the shared rendering and batching API.

[[autodoc]] JevProcessor
    - prepare_batch

## JevForDecision

[[autodoc]] JevForDecision
    - forward
