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

# Add a quantized format

A quantized format is a recipe: what a checkpoint stores, which modules run it, and how its weights are read and
written. Each recipe has its own config and quantizer, even if an existing kernel could run it. A config describes one
recipe, and its options (block size, activation scheme, ...) are settings of that recipe, not other formats. Don't
load a new format through an existing quantizer such as fine-grained FP8.

| Part | Where | Example |
|---|---|---|
| Config | `utils/quantization_config.py` | [`NVFP4Config`] |
| Quantizer | `quantizers/quantizer_<format>.py` | `NVFP4HfQuantizer`, `Mxfp4HfQuantizer` |
| Modules, kernels, load ops | `integrations/<format>.py` | `NVFP4Linear`, `NVFP4Deserialize` |
| Checkpoint scheme reader (optional) | `quantizers/schema_readers.py` | `modelopt_plan` |

See [Contribute](./contribute) for the config, registration and tests. This page covers the format itself.

> [!WARNING]
> MXFP8 checkpoints currently load through fine-grained FP8 (`quant_method: "mxfp8"`). Don't take it as a model for a
> new format: MXFP8 is not just another dtype and granularity, it is natively accelerated on Blackwell and needs its
> scales interleaved and swizzled for the best performance.

## 1. The quantizer: what the checkpoint stores

The quantizer declares what the checkpoint stores for each parameter and how those tensors are loaded. A simplified
NVFP4 quantizer looks like this:

```py
class NVFP4HfQuantizer(HfQuantizer):
    # flat map `{serialized_leaf: canonical_leaf}` merged into the loader's `variants`
    serialized_names = {
        "weight": "weight",
        "weight_scale": "weight",
        "weight_scale_2": "weight",
        "input_scale": "weight",
    }
    checkpoint_renames = {"scale": "weight_scale"}

    def get_load_operations(self):
        return {"deserialize": NVFP4Deserialize, "dequantize": NVFP4Dequantize}

    def quantized_module(self, name, module):
        if isinstance(module, torch.nn.Linear):
            return NVFP4Linear(module.in_features, module.out_features)
```

- `serialized_names` is a flat `{serialized_leaf: canonical_leaf}` map merged into the loader's `variants` dict
  (alongside `{"weight": "weight", "bias": "weight"}`). All leaves sharing a canonical weight load together through
  the same converter.
- `checkpoint_renames` maps foreign checkpoint leaf names to your format's leaf names (applied in
  `prepare_for_conversion` via `WeightRenaming` when loading pre-quantized checkpoints, skipping any leaf that already
  exists as a parameter on the model).
- `get_load_operations` returns the op classes for `"deserialize"` and `"dequantize"`. `get_load_operation()` picks the
  one for the config (`dequantize=True` or not). Here `NVFP4Deserialize` turns the checkpoint's packed weights and
  scales into the swizzled layout that `NVFP4Linear` runs.
- `quantized_module` is called on meta for each module the plan gives the quantizer; returning `None` keeps the module.
  All quantizers of a plan swap their modules in one pass, so a quantizer never walks the model itself. Only formats
  that swap modules this way can be mixed with others in a plan.

## 2. The modules and kernels

The module holds the tensors under the checkpoint's names and runs the format's kernel. Add it to
`_HUB_KERNEL_MAPPING` in `integrations/hub_kernels.py`, then load it lazily where the module needs it:

```py
_HUB_KERNEL_MAPPING = {
    "nvfp4": {"repo_id": "kernels-community/nvfp4-gemm", "version": 1},
}

def load_nvfp4_kernel():
    return lazy_load_kernel("nvfp4")
```

NVFP4 needs its block scales swizzled for the GEMM and has a second, per-tensor scale, so `NVFP4Linear` keeps both
the checkpoint's scales and the swizzled ones (simplified):

```py
class NVFP4Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Buffer(torch.empty(out_features, in_features // 2, dtype=torch.uint8))  # e2m1 pairs
        self.weight_scale = nn.Buffer(torch.empty(out_features, in_features // 16, dtype=torch.uint8))
        self.weight_scale_2 = nn.Buffer(torch.empty(1))
        self.weight_sf = nn.Buffer(...)  # `weight_scale`, swizzled for the GEMM

    def forward(self, input):
        return nvfp4_linear(load_nvfp4_kernel(), input, self.weight, self.weight_sf, ...)
```

## 3. The load ops

The load ops subclass `QuantizationOp` and act on component dicts `{"": weight, "_scale": scale, ...}` for one
`(pattern, index)` at a time (passing `"bias"` through untouched via `skip_components`), always returning
`{component: tensor}`:
- `dequantize` runs **before** structural merges and collapses `{"": weight, "_scale": scale, ...} -> {"": dense}`, so
  `dequantize=True` gets plain weights and needs no kernel (or GPU).
- `deserialize` runs **after** structural merges to cast/view/swizzle components (e.g. NVFP4 adds swizzled `"_sf"`).
- `get_quantize_ops` (optional) runs **after** structural merges on a full-precision checkpoint to expand `{"": dense}`
  into `{"": weight, "_scale": scale, ...}`.

```py
class NVFP4HfQuantizer(HfQuantizer):
    serialized_names = {
        "weight": "weight",
        "weight_scale": "weight",
        "weight_scale_2": "weight",
        "input_scale": "weight",
        "weight_sf": "weight",
    }

    def get_load_operations(self):
        return {"deserialize": NVFP4Deserialize, "dequantize": NVFP4Dequantize}

    def get_quantize_ops(self):  # optional: quantize a full-precision checkpoint on load
        return NVFP4Quantize(self.quantization_device)
```

`split_variant` splits each key's dot-leaf into `(canonical_key, component)` using `variants` (`serialized_names`),
model converters collect every component under `collected_tensors[component][pattern]`, `weight_converter` attaches
the format's `QuantizationOp`, and `resolve_leaf` re-attaches each component on emit (for both loading and saving).

Under tensor parallelism, a param named after a planned one shards like it. A format whose scales can't be sharded
that way overrides `update_parallel_plan`, e.g. NVFP4 replicates its modules.

## 4. Read the checkpoint's own scheme

Transformers' format for a model quantized with several methods is a [quantization plan](./overview#quantization-plans),
`{module pattern: config}`. Some checkpoints describe their quantization in their own scheme instead, for example:

| Checkpoint scheme | Reader | Plan |
|---|---|---|
| ModelOpt `quant_algo`, or `MIXED_PRECISION` with one per layer under `quantized_layers` | `modelopt_plan` | each layer's `quant_algo` → its config, e.g. `NVFP4` → [`NVFP4Config`] |

Such a scheme gets a small reader in `quantizers/schema_readers.py`, converting it into a plan, instead of a special
case in the loading code. A reader takes the checkpoint's `quantization_config` dict and returns a plan, or `None` for
configs it doesn't handle:

```py
SCHEMA_READERS = [modelopt_plan]
```

`get_hf_quantizer` calls `read_quantization_schema(config)`, which returns the plan
of the first reader that handles the config. The plan's names are checkpoint module names: the
`QuantizationPlanHfQuantizer` renames them to the model's, like the keys of their params. A new method in an existing
scheme, e.g. a new ModelOpt `quant_algo`, maps to the config of its own quantizer.

`AutoHfQuantizer.from_plan` then builds one quantizer per distinct config, and the plan gives each module and param the
quantizer of its pattern, for the module swap, the load ops and the parallel plan alike.
