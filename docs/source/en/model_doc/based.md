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
*This model was published in HF papers on 2024-02-28 and contributed to Hugging Face Transformers on 2026-12-15.*

# BASED

[BASED](https://huggingface.co/papers/2402.18668) is a causal language model introduced by Simran Arora et al. in *Simple linear attention language models balance the recall-throughput tradeoff*. It combines three types of layers.

- Gated depthwise convolutions mix nearby tokens.
- Sliding-window attention uses softmax over a short context. In the 360M checkpoint, each token attends to itself and up to 64 preceding tokens.
- Linear attention uses a second-order Taylor approximation of the exponential to attend to the entire prefix. During generation, each head caches a running sum of key features and a sum of their outer products with the values.

## Convert the original weights

The [original checkpoint](https://huggingface.co/hazyresearch/based-360m) uses a GPT-2 configuration with additional mixer settings and a custom weight layout. From the root of the Transformers repository, run the conversion script once to create a local Transformers checkpoint.

```bash
python src/transformers/models/based/convert_based_weights_to_hf.py \
    --checkpoint hazyresearch/based-360m \
    --output_dir ./based-360m
```

You can also pass a local directory containing `config.json` and `pytorch_model.bin` to `--checkpoint`.

## Generate text

Load the converted checkpoint with [`AutoModelForCausalLM`] and use the GPT-2 tokenizer.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
model = AutoModelForCausalLM.from_pretrained("./based-360m")
inputs = tokenizer("If I take one more step", return_tensors="pt")
output = model.generate(**inputs, max_new_tokens=12, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## BasedConfig

[[autodoc]] BasedConfig

## BasedModel

[[autodoc]] BasedModel
    - forward

## BasedForCausalLM

[[autodoc]] BasedForCausalLM
    - forward
