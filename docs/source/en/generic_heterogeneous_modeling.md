<!--Copyright 2026 The HuggingFace Team. All rights reserved.
Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Generic heterogeneous modeling

[Heterogeneous configurations](./heterogeneous_configurations) record per-layer differences — attribute values that
differ from the global configuration, or submodules that are skipped entirely — in the model configuration.
This guide explains how generic heterogeneous modeling works and how built-in and custom models opt into its patching
mechanism.

> [!NOTE]
> Generic heterogeneous modeling is a power feature for variants that remain close to an existing architecture. It
> provides modularity without requiring a new modeling implementation for every layer layout. If a heterogeneous
> layout becomes a common or prominent architecture, we will strive to model it explicitly in the architecture
> implementation rather than rely on generic patching. Prefer the explicit architecture when one exists.

## Architecture support

An architecture can use `per_layer_config` directly in its modeling code. Alternatively, it can opt into
**generic patching**: the library uses a `HeterogeneousModelingSpec` to pass each layer its resolved config and to
apply skips. Generic patching is active only when the config is heterogeneous and a modeling spec is declared:

| Model | Generic patching opt-in |
| --- | --- |
| Built-in model | Listed in `MODEL_TYPE_TO_SPEC_FACTORY` |
| Custom model | [Set a modeling spec](#configure-a-custom-model) |

The built-in declarations live in
[`supported_models.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/heterogeneity/supported_models.py).
A model that consumes `per_layer_config` directly, with a `model_type` listed there, opts out by setting
`_heterogeneous_modeling_spec = None` on its `PreTrainedModel` base class.

## How generic patching works

When a model is initialized with a heterogeneous configuration and has a heterogeneous modeling spec, the library
patches the initialization of the architecture's layer class so that:

1. Each layer is built from its resolved layer configuration, `config.per_layer_config[layer_idx]`, so per-layer
   attribute overrides such as `intermediate_size` or `num_key_value_heads` apply naturally.
2. Each skip type in the layer's `skip` applies a skip descriptor from the spec, replacing the layer members it lists
   with modules that turn them into a no-op.
3. Causal, bidirectional, sliding-window, and chunked attention masks are built for each layer from its own
   configuration and cache. Layers share a mask when their mask settings and cache geometry match. When the layers
   need different masks, the masks are packaged in a container keyed by layer index, and a forward pre-hook on each
   layer selects its mask.

All of this is driven by a single declaration, the `HeterogeneousModelingSpec`.

## The heterogeneous modeling spec

A spec names the layer class to patch and how to find each layer's index during initialization:

```py
from transformers.integrations.heterogeneity import HeterogeneousModelingSpec, LayerIdxFromArgument
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

spec = HeterogeneousModelingSpec(
    layer_cls=LlamaDecoderLayer,
    layer_idx_resolver=LayerIdxFromArgument("layer_idx"),
)
```

- `layer_cls` is the architecture's repeated layer class, typically its decoder layer. `per_layer_config` describes how
  its instances differ.
- `layer_idx_resolver` explicitly declares where the layer index comes from. Use `LayerIdxFromArgument("layer_idx")`
  when the index is an argument of `layer_cls.__init__`, as in most models. If the index is a local variable, such as
  a loop variable, in the code that builds the layers, use `LayerIdxFromModelInitStack`. If neither works, create a
  subclass of `LayerIdxResolver`.

A spec without `skip_support` is enough as long as no layer has a skip. Supporting `skip` additionally requires a
`SkipSupport`, which holds a skip descriptor for each skip type, defining its effect on the layer, and declarations of
the layer members that consume the attention mask or write to the cache (see
[Attention masks and caches](#attention-masks-and-caches)).

A model that builds its layers from several classes, like Jamba's attention and Mamba layers, needs a spec for each
class, given as a tuple of specs. Each layer uses the spec of its own class, so a skip type set on a layer needs a skip
descriptor in that class's spec.

## Skip descriptors

The strings accepted in a configuration's per-layer `skip` lists are the keys of `skip_descriptors` in the spec's
`skip_support`.
Each value is a dictionary mapping layer members, which are submodules of the layer, to factories that create
their no-op replacements:

```py
import torch

from transformers.integrations.heterogeneity import (
    HeterogeneousModelingSpec,
    LayerIdxFromArgument,
    ReturnEntry,
    SkipSupport,
    get_skip_replacement_factory,
)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer


def identity(hidden_states):
    return hidden_states


spec = HeterogeneousModelingSpec(
    layer_cls=LlamaDecoderLayer,
    layer_idx_resolver=LayerIdxFromArgument("layer_idx"),
    skip_support=SkipSupport(
        skip_descriptors={
            "attention": {
                "input_layernorm": get_skip_replacement_factory(
                    ReturnEntry(arg_name="hidden_states", transform=identity)
                ),
                "self_attn": get_skip_replacement_factory(
                    [ReturnEntry(arg_name="hidden_states", transform=torch.zeros_like), None]
                ),
            },
            "mlp": {
                "post_attention_layernorm": get_skip_replacement_factory(
                    ReturnEntry(arg_name="hidden_states", transform=identity)
                ),
                "mlp": get_skip_replacement_factory(ReturnEntry(arg_name="x", transform=torch.zeros_like)),
            },
        },
        attention_mask_consumers=["self_attn"],
        cache_writers={"self_attn": ["key_value"]},
    ),
)
```


### Replacements

The replaced members must make the layer's forward collapse to a no-op for that sublayer without editing the forward
itself. In a pre-norm residual layer, skipping attention means the norm passes the hidden states through unchanged and
the attention contributes zeros, so `residual + 0` leaves the residual stream untouched.

`get_skip_replacement_factory` builds a factory for such a no-op module from a description of what its forward should
return:

- `None` returns nothing (for members whose output is ignored).
- A `ReturnEntry` returns one of the forward's arguments, transformed. `ReturnEntry(arg_name="hidden_states",
  transform=torch.zeros_like)` returns zeros shaped like the input; `transform=identity` passes the input through.
- A list returns a tuple, with `None` for positions that should be `None`. `LlamaAttention` returns
  `(hidden_states, attention_weights)`, so its replacement returns `(zeros, None)`.

The `arg_name` must be an argument of the original class's `forward`.

Skip descriptors name layer members with member keys. A member key is either a path, such as `"self_attn"` or
`"block.attn"`, or a `(path, class)` tuple, which matches only if the member at that path is an instance of the class
and takes precedence over the plain path. `(path, class)` keys let one descriptor cover a member that has a different
class in different layers, like NemotronH's `mixer`. Here is the `"mixer"` skip descriptor of the built-in NemotronH
spec:

```py
skip_descriptors = {
    "mixer": {
        "norm": get_skip_replacement_factory(ReturnEntry(arg_name="hidden_states", transform=identity)),
        ("mixer", NemotronHAttention): get_skip_replacement_factory(
            [ReturnEntry(arg_name="hidden_states", transform=torch.zeros_like), None]
        ),
        ("mixer", NemotronHMoE): get_skip_replacement_factory(
            ReturnEntry(arg_name="hidden_states", transform=torch.zeros_like)
        ),
        ("mixer", NemotronHMamba2Mixer): get_skip_replacement_factory(
            ReturnEntry(arg_name="hidden_states", transform=torch.zeros_like)
        ),
        ("mixer", NemotronHMLP): get_skip_replacement_factory(ReturnEntry(arg_name="x", transform=torch.zeros_like)),
    },
}
```

If two skip types in a layer's `skip` list replace the same member, they must map it to the same replacement.

### Attention masks and caches

Next to the skip descriptors, a `SkipSupport` declares:

- `attention_mask_consumers`: every layer member that applies the attention mask, including members that no skip
  descriptor replaces. For example, `["self_attn"]`, or `[]` if there are none.
- `cache_writers`: every layer member that writes to the cache, including members that no skip descriptor replaces,
  mapped to the caches it writes: `"key_value"` if it calls `Cache.update`, and `"linear_attention"` if it calls
  `update_conv_state` or `update_recurrent_state`. For example,
  `{"self_attn": ["key_value"], "mamba": ["linear_attention"]}`, or `{}` if there are none.

In `attention_mask_consumers` and `cache_writers`, name members with [member keys](#replacements), as in skip
descriptors. For a member that only some layers build, use a `(path, class)` key: layers without a matching member
ignore it, while a plain path must name a member in each layer that has a skip.

Skipping all of a layer's attention mask consumers means that no attention mask is built for it, and skipping all
writers of a cache removes that cache from the layer.

## The resulting model

A heterogeneous modeling spec and a configuration together determine the resulting model. In the following
gpt-oss model, layer 1 is built with smaller experts, layer 2 uses a shorter sliding window, layer 3's attention is
replaced with a no-op:

```py
from transformers import GptOssConfig, GptOssForCausalLM

config = GptOssConfig(
    num_hidden_layers=4,
    intermediate_size=128,
    sliding_window=16,
    layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    per_layer_config={
        1: {"intermediate_size": 32},
        2: {"sliding_window": 8},
        3: {"skip": ["attention"]},
    },
)
model = GptOssForCausalLM(config)

# Expert weights have shape (num_local_experts, intermediate_size, hidden_size).
# Layer 0 uses the global intermediate size; layer 1 uses its override.
model.model.layers[0].mlp.experts.down_proj.shape
# torch.Size([128, 128, 2880])

model.model.layers[1].mlp.experts.down_proj.shape
# torch.Size([128, 32, 2880])

# Layer 0 uses the global sliding window; layer 2 uses its override. Internally,
# these two layers need different attention masks, so their masks are keyed by
# layer index.
model.model.layers[0].self_attn.sliding_window
# 16

model.model.layers[2].self_attn.sliding_window
# 8

# Layer 3's attention is a no-op replacement, which shows the class it replaced.
model.model.layers[3].self_attn
# _NoOpReplacement(source_class=GptOssAttention)

list(model.model.layers[3].self_attn.parameters())
# []

list(model.model.layers[0].self_attn.parameters())
# [tensor(...), tensor(...), ...]
```

Because the replacements hold no parameters, checkpoints of such models simply do not contain weights for the skipped
members, and [`~PreTrainedModel.save_pretrained`] and [`~PreTrainedModel.from_pretrained`] round trip them out of the
box.

## Configure a custom model

A custom modeling module typically defines a shared `PreTrainedModel` base class:

```py
# my_model/modeling_my_model.py
from transformers import PreTrainedModel

class MyModelPreTrainedModel(PreTrainedModel):
    ...

class MyModel(MyModelPreTrainedModel):
    ...
```

To enable generic patching without changing that file, import the shared base class and set
`_heterogeneous_modeling_spec` on it:

```py
from my_model.modeling_my_model import MyModelPreTrainedModel

MyModelPreTrainedModel._heterogeneous_modeling_spec = spec
```

Nothing else is required: constructing any `MyModel*` class with a heterogeneous configuration applies the spec, and
[`~PreTrainedModel.from_pretrained`] works as usual.

### Validate the spec

Some mistakes in a spec raise no error. For example, when `layer_cls` is not the class that the model builds its
layers from, the skips in the configuration are ignored. To find such mistakes, pass a model to
`validate_heterogeneous_modeling_specs`, for example in a test:

```py
from transformers.integrations.heterogeneity import validate_heterogeneous_modeling_specs

from my_model.configuration_my_model import MyModelConfig
from my_model.modeling_my_model import MyModel

# A small configuration, heterogeneous and without skips, in which every kind of layer and layer member appears
config = MyModelConfig(num_hidden_layers=2, per_layer_config={})
validate_heterogeneous_modeling_specs(MyModel(config))
```

If the function finds problems, it raises a `ValueError` that lists them:

- A layer index for which no layer was built with generic heterogeneous modeling. This happens when `layer_cls` is not
  the class that the model builds its layers from, when `layer_cls.__init__` has no argument named `config`, when the
  model passes a copy of its configuration to `layer_cls.__init__`, or when `layer_idx_resolver` gives two layers the
  same index.
- A spec that no layer was built with. The function can't check such a spec, so build the model from a configuration
  in which a layer of its `layer_cls` appears.
- A member that writes a cache but is missing from `cache_writers`, or a listed member that doesn't write the cache.
- A member that gets the attention mask but is missing from `attention_mask_consumers`, or a listed member that
  doesn't get the mask.
- A `(path, class)` key in `cache_writers` or `attention_mask_consumers` that matches no member in the layers of
  `layer_cls`. The function can't check such a key, so build the model from a configuration in which the member
  appears.

The function looks for the other problems only when it finds no problem of the first kind, and for the last three only
in a spec with `skip_support`. To find a wrong `cache_writers` or `attention_mask_consumers` list, it calls the model
with a short padded prompt and a cache. It doesn't check the skip descriptors themselves. Its docstring describes the
arguments that the model's `forward` must take and the other limits of the check.

## Contribute built-in support

Built-in support lives in `transformers.integrations.heterogeneity.supported_models`. To contribute support for a new
model type, add a spec factory to `MODEL_TYPE_TO_SPEC_FACTORY`.

## Known limitations

- Encoder-decoder models have these limitations:
  - Some styles of defining encoder-decoder models aren't supported:
    - One config for both the encoder and the decoder, as in BART, because a layer index then refers to two layers.
    - A config that the model copies for the encoder and for the decoder, as in T5, because the layers must receive
      the model's own config object.
  - Skipping attention in a layer that also has cross-attention isn't supported with a cache, because the two caches
    of an `EncoderDecoderCache` are built without knowing which is for self-attention and which is for
    cross-attention.
