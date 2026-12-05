<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# Sequence parallelism

Sequence parallelism (SP) splits each long sequence into contiguous slices across an `sp` group of GPUs. Because every GPU only holds `1 / sp_size` of the tokens, activation memory shrinks by `sp_size` and longer sequences fit on the same hardware.

Attention still needs every token to attend to every other token. Ulysses solves this by swapping **sequence slices** for **head slices** around attention:

```text
  8 tokens, 4 heads, sp_size = 2

                       Rank 0                         Rank 1
  Outside attention    tokens [0 1 2 3], 4 heads      tokens [4 5 6 7], 4 heads
                               │                              │
                               ├───────── all-to-all ─────────┤
                               │                              │
  Inside attention     all 8 tokens, heads [0 1]      all 8 tokens, heads [2 3]
                               │                              │
                               ├───────── all-to-all ─────────┤
                               │                              │
  Outside attention    tokens [0 1 2 3], 4 heads      tokens [4 5 6 7], 4 heads
```

**In [`DistributedConfig`], SP always runs with [FSDP2](./fsdp).** Because each rank only processes a slice of the sequence, backward produces partial weight gradients on every rank that must be reduced together. Setting `sp_size > 1` therefore always wraps the model with FSDP2 over `fsdp_size * sp_size` ranks (plus `dp_replicate_size` replicas for HSDP) to shard parameters and reduce gradients across both `fsdp` and `sp` — even when `fsdp_size=1`.

> [!NOTE]
> Transformers and Accelerate expose three sequence/context parallelism options:
> - **`DistributedConfig(fsdp_size=..., sp_size=...)`** (this page): native Ulysses SP + FSDP2 applied directly when the model loads.
> - **`parallelism_config.sp_size`** with `sp_backend="deepspeed"`: Ulysses through [DeepSpeed ALST](./deepspeed_alst).
> - **`parallelism_config.cp_size`**: ring attention context parallelism through Accelerate (see [FSDP2](./fsdp#evaluate-with-context-parallelism)).

## Usage

Every rank in an `sp` group must receive the **same full batch** — the model splits the sequence itself. Different `sp` groups receive different batches (there are `dp_replicate_size * fsdp_size` groups, or `world_size // sp_size` when `tp_size=1`).

<hfoptions id="sp-usage">
<hfoption id="Trainer">

Pass a model loaded with `DistributedConfig(fsdp_size=..., sp_size=...)` to [`Trainer`]. `Trainer` automatically gives every rank of an `sp` group the same batch, normalizes the loss, and counts tokens once per sequence so training matches a single-device run with the same global batch size.

```py
import os

import torch
from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
from transformers.distributed import DistributedConfig

SP_SIZE = 4
world_size = int(os.environ["WORLD_SIZE"])

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    distributed_config=DistributedConfig(fsdp_size=world_size // SP_SIZE, sp_size=SP_SIZE),
    attn_implementation="flash_attention_2",
    dtype=torch.bfloat16,
)

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="out", prediction_loss_only=True),
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)
trainer.train()
```

Evaluation requires `prediction_loss_only=True`: logits stay sharded along the sequence on each rank, so `Trainer` only supports evaluating the loss (not gathering predictions).

</hfoption>
<hfoption id="PyTorch loop">

In a plain training loop, give each `sp` group the same sampler rank (`rank // SP_SIZE`) so all ranks in the group load the exact same batch:

```py
import os

import torch
from torch.utils.data import DataLoader, DistributedSampler

from transformers import AutoModelForCausalLM
from transformers.distributed import DistributedConfig

SP_SIZE = 4
rank, world_size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])

distributed_config = DistributedConfig(fsdp_size=world_size // SP_SIZE, sp_size=SP_SIZE)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-8B",
    distributed_config=distributed_config,
    attn_implementation="flash_attention_2",
    dtype=torch.bfloat16,
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

# Ranks in the same `sp` group share one sampler replica so they see the same batch.
sampler = DistributedSampler(dataset, num_replicas=world_size // SP_SIZE, rank=rank // SP_SIZE)
loader = DataLoader(dataset, batch_size=1, sampler=sampler)

for batch in loader:
    batch = {name: value.to(model.device) for name, value in batch.items()}
    loss = model(**batch).loss  # full-sequence loss, identical on every rank in the group
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

</hfoption>
</hfoptions>

Launch with `torchrun`:

```shell
torchrun --nproc-per-node 8 train_sp.py
```

Key behaviors to keep in mind:

- **Full loss, local logits**: `output.loss` is the loss of the full sequence (summed across the `sp` group). `output.logits` holds only this rank's slice of the sequence.
- **Automatic padding**: if the sequence length is not divisible by `sp_size`, it is padded at the end with label `-100` so no real token attends to the padding or changes the loss.
- **Training only**: `past_key_values` is rejected, so `generate` is not supported.
- **PyTorch version**: requires `torch>=2.9`.

## How the sequence parallel plan works

Each model declares a default plan in `PreTrainedConfig.base_model_sp_plan`, and `DistributedConfig(sp_plan=...)` overrides individual rules (just like `tp_plan`). Three styles work together during a forward pass:

| style | module | what it does |
| :--- | :--- | :--- |
| `"sp_model"` | model root (`""`, added automatically) | pads sequences to a multiple of `sp_size`, splits shifted labels while normalizing by the full-sequence token count, and sums partial losses back |
| `"sp_split_sequence"` | decoder layers (`layers.*`) | the first layer slices `hidden_states`; every layer slices `position_embeddings` to match this rank's tokens |
| `"sp_ulysses"` | attention (`layers.*.self_attn`) | all-to-all swaps sequence slices for head slices, runs attention on the full sequence, and swaps back |

Because the model builds embeddings, rotary tables, and the attention mask on the **full sequence** before the first decoder layer slices it, every mask the model already supports works unchanged: sequence packing with `position_ids`, padding `attention_mask`, sliding windows, and chunked attention.

Models whose layers use different names define their own `base_model_sp_plan`; models incompatible with SP set it to `None`.

## Attention styles

`"sp_ulysses"` is the default attention style. It requires:

- `sp_size * tp_size` to divide both `num_attention_heads` and `num_key_value_heads`.
- A backend that takes the full-sequence mask through `ALL_ATTENTION_FUNCTIONS` (`sdpa`, `flash_attention_2`, `flash_attention_3`, or Hub flash kernels). `eager` and `flex_attention` are refused.

To plug in your own attention style, subclass `SequenceParallelAttention`, implement `attention`, and register it in `ALL_SP_STYLES` (override `install_forward` if you also want load-time validation):

```py
from transformers.distributed import DistributedConfig
from transformers.distributed.sequence_parallel import ALL_SP_STYLES, SequenceParallelAttention


class MyAttention(SequenceParallelAttention):
    def attention(self, sp_mesh, attention_function, module, query, key, value, attention_mask, **kwargs):
        ...  # run `attention_function` across `sp_mesh` and return `(output, attn_weights)` for this rank's slice


ALL_SP_STYLES["sp_mine"] = MyAttention()
distributed_config = DistributedConfig(fsdp_size=2, sp_size=4, sp_plan={"model.layers.*.self_attn": "sp_mine"})
```

## Combining with other parallelisms

With SP enabled, the dense device mesh is `(dp_replicate, fsdp, sp, tp)`:

- **[FSDP2](./fsdp) / HSDP (always on)**: parameters are sharded and gradients are reduced across `fsdp_size * sp_size` ranks (`fsdp_sp`). Set `dp_replicate_size > 1` for HSDP to shard within each replica and all-reduce gradients across replicas.
- **[Tensor parallelism](./tensor_parallelism) (`tp_size`)**: ranks in a `tp` group hold the same batch and the same sequence slice. Each TP rank runs Ulysses on its `num_heads / tp_size` heads (`sp_size * tp_size` must divide the attention and KV heads).
- **[Expert parallelism](./expert_parallelism) (`ep_size`)**: with token dispatch (`"ep_dispatch_experts"`), each rank dispatches tokens from its own sequence slice. `ep_size` must divide `fsdp_size * sp_size * tp_size`.
- **Pipeline parallelism (`pp_size`)**: not supported.

## What is not supported

- Models whose attention does not go through the [attention interface](./attention_interface) (`_supports_attention_backend = False`).
- Layers that mix tokens outside softmax attention: linear attention, recurrent layers, convolutions, and sparse indexers.
- Non-causal-LM heads (only `ForCausalLMLoss` is supported).
- Decoder layers that take full-sequence inputs other than `hidden_states` and `position_embeddings`.

Note that the `"sequence_parallel"` rule in a tensor parallel plan is unrelated: it shards LayerNorm activations across TP ranks rather than splitting long sequences across an `sp` group.
