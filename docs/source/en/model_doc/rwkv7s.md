<!--Copyright 2023 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-11-26.*

# RWKV-7S

RWKV-7S lives in `transformers.models.rwkv7s`. The model source is
[`src/transformers/models/rwkv7s/modeling_rwkv7s.py`](https://github.com/rwkv-rs/transformers-rwkv/blob/main/src/transformers/models/rwkv7s/modeling_rwkv7s.py).
Import it with `from transformers import Rwkv7sForCausalLM, Rwkv7sConfig, RwkvTokenizer, Rwkv7sCache`.
`AutoModelForCausalLM` loads converted checkpoints without `trust_remote_code`. Loading an RWKV-4 checkpoint raises an error.

```bash
pip install "transformers[rwkv]"
```

| Transformers | Component | RWKV-LM | FLA / hf_rwkv |
| --- | --- | --- | --- |
| `Rwkv7sAttention` | TimeMix and WKV recurrence | `RWKV_Tmix_x070` | `RWKV7Attention` |
| `Rwkv7sFeedForward` | ChannelMix | `RWKV_CMix_x070` | `RWKV7FeedForward` |
| `Rwkv7sDecoderLayer` | TimeMix and ChannelMix block | `Block` | `RWKV7Block` |

## Cross-loop residual

The two-round RWKV-7S decoder runs its layers in the order `Prelude -> Core_1 -> Core_2 -> Coda`.
`loop_layer_index_start` and `loop_layer_index_end` define the half-open core range, split evenly between the two
rounds. A learned FP32 gate adds a per-channel fraction of the first round's change to the Prelude output at the
entry to `Core_2`. With the gate initialized to zero and `Core_2` initialized from the original core weights, the
two-round model starts with the same logits as the single-round model.

## Inference

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "/path/to/prepared-rwkv7s"
tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16).cuda()
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain recurrent language models briefly."}],
    add_generation_prompt=True,
    enable_thinking="auto",
    return_dict=True,
    return_tensors="pt",
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

## Training

RWKV-7S uses CUDA and BF16 activations. A dense batch contains token IDs and labels of shape `[batch, length]`.
The model uses causal next-token loss.

```python
model.train()
loss = model(input_ids=input_ids, labels=labels, use_cache=False).loss
loss.backward()
```

### Packing

Use [`DataCollatorWithFlattening`] to pack independent training examples into a batch of shape `[1, total_tokens]`. Enable
`return_flash_attn_kwargs` so the collator supplies `cu_seq_lens_q`. TimeMix, ChannelMix, and the WKV state start
from zero at each sequence boundary. The collator masks the first label of each sequence to keep next-token loss
within that sequence.

```python
from transformers import DataCollatorWithFlattening, Trainer

trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorWithFlattening(return_flash_attn_kwargs=True),
)
```

Packed batches run without a recurrent cache. Use dense batches to pass `cache` between chunks.

### Right padding

Dense training supports right padding with stateless batches. The RWKV-7S tokenizer uses `<|endoftext|>` (ID `0`)
for padding. Set padded labels to `-100` to exclude them from the loss, for example by using
[`DataCollatorForLanguageModeling`] with `mlm=False`. Left padding and padded stateful training are unsupported.
Use batches of equal-length prompts for inference and generation.

To score the last real token in each right-padded training batch, pass
`logits_to_keep=(lengths - 1)[:, None]` and read `outputs.logits[:, 0]`.
A one-dimensional index tensor selects the same positions for every sample.

### PEFT

A typical [PEFT](https://huggingface.co/docs/peft/) configuration targets these projections:

```python
from peft import LoraConfig, get_peft_model

model = get_peft_model(
    model,
    LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["r_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
    ),
)
```

| Adapter | Training and ordinary forward | CUDA Graph generation |
| --- | --- | --- |
| One active LoRA or NoRA adapter with no dropout or bias | Fused | Supported |
| One active LoRA or NoRA adapter with dropout | Unfused during training, fused in eval mode | Supported in eval mode |
| DoRA, LoRA with bias, multiple active adapters, IA3, VeRA, or LoKr | Unfused | Merge into fused-compatible BF16 weights first |
| QLoRA with bitsandbytes | Unfused | Use a BF16 model with compatible or merged adapters |

The output head is also a valid target. If any projection needs its own module forward, the entire forward uses the
unfused projection path. FlashRWKV2 still runs TimeMix token shift, WKV control preparation, WKV recurrence, readout,
ChannelMix token shift, and the DeepEmbed/ROSA epilogue. NoRA requires the Joluck/NoRA PEFT fork and `use_nora=True`.
During eval-mode inference and CUDA Graph generation, FP8 E4M3 TimeMix projections (`r_proj`, `k_proj`, `v_proj`, and
`o_proj` with per-channel or per-tensor FP32 `weight_scale`) automatically dispatch to FlashRWKV2's fused W8A16
(`<= 32` tokens) and W8A8 (`> 32` tokens) kernels.

## Chat and tool generation

The RWKV-7S template uses ChatML turns framed by `<|im_start|>` and `<|im_end|>`. It emits a single BOS for a
conversation beginning with a system or user message. Assistant and tool continuations start at the turn boundary.
Message content can be a string or a list of text parts. Use `return_assistant_tokens_mask=True` to supervise the
assistant body and its closing `<|im_end|>`.

- `enable_thinking=True` opens the assistant turn with `<think>\n`. This is also the default.
- `enable_thinking="auto"` or `False` opens the assistant turn with its role header. In `"auto"` mode, the template
  preserves non-empty reasoning after the most recent user query. `False` omits historical reasoning.
- `fake_cot_mode=True` with `enable_thinking` unset inserts an empty `<think>\n\n</think>\n\n` block. Load the Fake Think
  generation profile for this mode.

With thinking enabled, `reasoning_effort="low"` asks for brief reasoning and `"xhigh"` asks for thorough reasoning.
The default, `"medium"`, adds no guidance. Turns after the most recent user query (including intermediate tool turns)
keep their `<think>` blocks by default, while earlier user turns omit historical reasoning unless
`preserve_thinking=True`.

Pass tool definitions through `tools`. The template renders assistant calls as JSON inside `<tool_call>` blocks
and groups consecutive results as `<tool_response>` blocks in a user turn. Use the tools generation profile when
tools are present. The saved profiles stop on `<|im_end|>` or `<|endoftext|>`.

```python
from transformers import GenerationConfig

config_file_name = (
    "tools_generation_config.json"
    if tools
    else "fake_think_generation_config.json"
    if fake_cot_mode
    else "generation_config.json"
)
generation_config = GenerationConfig.from_pretrained(checkpoint, config_file_name=config_file_name)
```

## RWKV-7S vocabulary and checkpoint preparation

The Rust-backed `RwkvTokenizer` keeps the 65,530 base World IDs in its trie and registers six added tokens for
a total vocabulary of 65,536. Both `AutoTokenizer` and `RwkvTokenizer` load the saved tokenizer locally.

| ID | Token | Purpose |
| --- | --- | --- |
| 0 | `<\|endoftext\|>` | BOS and padding |
| 65530 | `<\|im_start\|>` | Start of a ChatML turn |
| 65531 | `<\|im_end\|>` | End of a ChatML turn and model EOS |
| 65532 | `<think>` | Start of reasoning |
| 65533 | `</think>` | End of reasoning |
| 65534 | `<\|reserved_65534\|>` | Reserved |
| 65535 | `<\|reserved_65535\|>` | Reserved |

`decode(..., skip_special_tokens=True)` strips the BOS and ChatML markers while preserving the thinking delimiters
and reserved tokens.

Run `temp/rwkv7s_vocab.py` on a converted RWKV-7S Safetensors checkpoint with a 65,536-row embedding and LM head.
The script initializes the four ChatML and thinking rows from the mean of their base World pieces and zeros the
two reserved rows in both matrices. It writes the tokenizer, chat template, and generation profiles alongside
the updated model config. It reuses the checkpoint's `tokenizer.json` offline when available, or downloads the
pinned World vocabulary. Use `--tokenizer-source` to supply a local canonical vocabulary file or an existing
`RwkvTrie` tokenizer.

```bash
./.venv/bin/python temp/rwkv7s_vocab.py \
  /path/to/converted-rwkv7s \
  /path/to/prepared-rwkv7s \
  --context-length 10240
```

Omit the output path to update the input checkpoint in place. For sharded checkpoints, the script replaces only
shards that hold the embedding or LM head. A separate output directory reuses the untouched shards through
hardlinks when possible.

## Stateful execution

Pass `outputs.cache` back as `cache` to continue a stream. [`Rwkv7sCache`] stores two token-shift vectors and one
WKV matrix per layer. Use `cache.clone()` to branch a stream and `cache.detach()` to start a truncated
backpropagation segment.

```python
from transformers import Rwkv7sCache

cache = Rwkv7sCache(model.config)
model(input_ids=inputs.input_ids, cache=cache)
continued = model(input_ids=torch.tensor([[42]], device=model.device), cache=cache)
```

### WKV state precision

The default `wkv_mode="fp32io16"` keeps the WKV state in FP32 and uses BF16 activations.
Set `model.config.wkv_mode = "fp16"` to halve WKV state storage for fused inference.
FP16 inference rounds the state after each token. Differentiable and unfused forwards use FP32 state.
Create a fresh cache when changing the state precision.

### CUDA Graph generation

`generate()` supports greedy decoding and sampling. It captures one graph for each distinct prefill chunk length and
one graph for single-token decode. Reusing the same batch shape and generation settings reuses those graphs.
Set `prefill_chunk_size` to control the prefill capture size.

### AutoDeco dynamic decoding parameters

`Rwkv7sForCausalLM` attaches [`Rwkv7sAutoDeco`] on top of the normalized second-to-last decoder layer
(`model.norm(layers[-2])`). During `generate(..., do_sample=True)` with `use_autodeco=True` (default), per-token
`temperature` and `top_p` tensors are predicted inside the CUDA Graph decode step and passed directly to FlashRWKV2
sampling. Set `train_autodeco=True` to freeze the backbone forward and train the AutoDeco heads.

### DeepEmbed and per-layer token-level ROSA

RWKV-7S includes `rwkv7a`-style low-rank DeepEmbed (`deep_embed_dim=32`) and low-rank per-layer token-level ROSA
(`rosa_dim=64`, `rosa_emb -> rosa_proj`) on every MoE FFN layer. Both are identity-initialized (`s2=0, s0=1` and
`rosa_proj=0`) for post-training. During training, DataLoader CPU workers can precompute
`rosa_ids = compute_rwkv7s_rosa_ids(input_ids, cu_seqlens)` asynchronously once per batch and pass `rosa_ids` into
`forward()`. During inference and CUDA Graph `generate()`, online suffix automatons advance in O(1) amortized time per
decode token on CPU using pinned staging buffers while every layer reads its own ROSA table inside the same CUDA Graph.

### LightMTP speculative decoding

`Rwkv7sForCausalLM` attaches a shared [`Rwkv7sMTP`] LightMTP block looped `mtp_depth` times with shared `embed_tokens`
and `lm_head`. Set `train_mtp=True` to train only the MTP head on a frozen backbone, or set
`mtp_loss_scaling_factor > 0` for joint LM + MTP training. During `generate(..., use_mtp=True)`, both greedy decoding
(`do_sample=False`, bit-exact) and zero-penalty AutoDeco sampling (`do_sample=True`, exact greedy-draft rejection
sampling) run with CUDA-graphed drafting and verification, using a single shared scratch WKV layer plus variable-length
WKV-only commit to keep high-concurrency VRAM low.

## Rwkv7sConfig

[[autodoc]] Rwkv7sConfig

## Rwkv7sCache

[[autodoc]] Rwkv7sCache

## Rwkv7sAutoDeco

[[autodoc]] Rwkv7sAutoDeco

## Rwkv7sMTP

[[autodoc]] Rwkv7sMTP

## Rwkv7sModelOutputWithPast

[[autodoc]] Rwkv7sModelOutputWithPast

## Rwkv7sCausalLMOutputWithPast

[[autodoc]] Rwkv7sCausalLMOutputWithPast

## Rwkv7sModel

[[autodoc]] Rwkv7sModel
    - forward

## Rwkv7sForCausalLM

[[autodoc]] Rwkv7sForCausalLM
    - forward

## Rwkv7sAttention

[[autodoc]] Rwkv7sAttention

## Rwkv7sFeedForward

[[autodoc]] Rwkv7sFeedForward

## Rwkv7sTopkRouter

[[autodoc]] Rwkv7sTopkRouter

## Rwkv7sExperts

[[autodoc]] Rwkv7sExperts

## Rwkv7sMLP

[[autodoc]] Rwkv7sMLP

## Rwkv7sDecoderLayer

[[autodoc]] Rwkv7sDecoderLayer

## Rwkv7sPreTrainedModel

[[autodoc]] Rwkv7sPreTrainedModel

## compute_rwkv7s_rosa_ids

[[autodoc]] compute_rwkv7s_rosa_ids
