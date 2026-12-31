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

# Loading kernels

A kernel works as a drop-in replacement for standard PyTorch operations. It swaps the `forward` method with the optimized kernel implementation without breaking model code.

This guide shows how to load kernels to accelerate inference.

The [kernels](https://github.com/huggingface/kernels) package is installed with Transformers, and Hub kernels are
enabled by default. [`~PreTrainedModel.from_pretrained`] loads the kernels available on the Hub for your device and
replaces the supported PyTorch operations with them. You don't need to pass anything.

```py
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", device_map="auto")
```

Set `use_kernels=False` to keep the PyTorch implementations, for example to compare outputs or benchmark against
the reference implementation.

```py
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", use_kernels=False, device_map="auto")
```

The default mapping depends on the model, device, and execution mode. Some kernels only apply in inference mode, and
some devices, like Apple Silicon (MPS), have no default layer mappings. When no kernel is registered for a particular
combination, the operation falls back to standard PyTorch. See `_build_kernel_mapping` in
[hub_kernels.py](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/hub_kernels.py)
for the current default mapping.

> [!NOTE]
> AMD GPUs report their device type as `cuda` in PyTorch. Transformers detects ROCm at runtime and routes supported operations to AMD kernels, including [AITER](https://github.com/ROCm/aiter) builds such as `kernels-community/aiter-rope`. You don't need to set the device type yourself.

Browse available kernels in the [kernels-community](https://huggingface.co/kernels-community) organization.

## Attention kernels

Load attention kernels from the Hub with the `attn_implementation` argument.

```py
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    attn_implementation="kernels-community/flash-attn2",
    device_map="auto"
)
```

Loading a kernel runs code from its repository on your machine. Transformers trusts the `kernels-community`
organization. To load a kernel from any other repository, pass `allow_all_kernels=True`, which works like
`trust_remote_code=True` for models. In [`~PreTrainedModel.from_pretrained`], `allow_all_kernels=True` also applies to
every [`KernelConfig`] entry, even one that sets `trust_remote_code=False`.

```py
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    attn_implementation="random-repo/random-attention",
    allow_all_kernels=True,
    device_map="auto"
)
```

Kernel repositories are versioned by major version, and each version lives on a `v<N>` branch. Without a pin,
Transformers loads the major version it was tested with, such as `v4` for `kernels-community/flash-attn2`, and version
`1` for other repositories. Add `@` followed by a branch, tag, or commit to load a specific revision.

```py
from transformers import AutoModelForCausalLM

# load the latest build of major version 3
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    attn_implementation="kernels-community/flash-attn2@v3",
    device_map="auto"
)
```

Add `:function_name` after the revision to select a specific function in the repository, as in
`"org/repo@v2:my_attention"`.

### FlashAttention fallback

Requesting `attn_implementation="flash_attention_2"`, `"flash_attention_3"`, or `"flash_attention_4"` falls back to a
Hub kernel when the compiled `flash-attn` package isn't available for your setup.

| Requested | Hub kernel | Devices |
|---|---|---|
| `flash_attention_2` | `kernels-community/flash-attn2` (`kernels-community/aiter-flash-attn` on ROCm) | CUDA, XPU, ROCm |
| `flash_attention_3` | `kernels-community/vllm-flash-attn3` (`kernels-community/aiter-flash-attn` on ROCm) | CUDA, ROCm |
| `flash_attention_4` | `kernels-community/flash-attn4` | CUDA |

> [!NOTE]
> FlashAttention-4 support is in beta. APIs and behavior may change.

```py
from transformers import AutoModelForCausalLM

# uses the compiled flash-attn package if present, otherwise the kernels-community/flash-attn2 Hub kernel
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    attn_implementation="flash_attention_2",
    device_map="auto",
)
```

## Mode-awareness

Kernels follow the model's [training](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.train) and [inference](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.eval) modes. [`~PreTrainedModel.from_pretrained`] returns the model in evaluation mode with inference kernels. Calling `model.train()` or `model.eval()` reloads the kernels for the new mode, so operations without a training kernel return to PyTorch.

```py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", device_map="auto")
inputs = tokenizer("Hello, my name is", return_tensors="pt").to(model.device)

# inference kernels
with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=50)

# training kernels with gradient support
model.train()
loss = model(**inputs, labels=inputs["input_ids"]).loss
loss.backward()
```

To choose the mode yourself, pass a [`Mode`](https://huggingface.co/docs/kernels/api/kernels#kernels.Mode) flag to
`kernels_mode` in [`~PreTrainedModel.from_pretrained`] or to [`~PreTrainedModel.set_use_kernels`]. Combine a mode with
`Mode.TORCH_COMPILE` to only load kernels that work with torch.compile.

```py
from kernels import Mode

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    kernels_mode=Mode.TRAINING | Mode.TORCH_COMPILE,
    device_map="auto",
)
```

A later call to `model.train()` or `model.eval()` replaces this mode with plain `Mode.TRAINING` or `Mode.INFERENCE`.

## Enable or disable kernels after loading

[`~PreTrainedModel.set_use_kernels`] turns kernels on or off for a loaded model. Turning them off with
`set_use_kernels(False)` or `model.use_kernels = False` restores the PyTorch implementations.

```py
model.set_use_kernels(False)  # PyTorch implementations
model.set_use_kernels(True)   # Hub kernels for the model's current device and mode
```

If Transformers can't download a kernel because of a Hub error, it logs a warning and uses PyTorch for that model. With
`local_files_only=True` or in [offline mode](../installation#offline-mode), a kernel that isn't in the cache also
falls back to PyTorch instead of raising an error.

## KernelConfig

[`KernelConfig`] customizes which kernels are used in a model.

The `kernel_mapping` keys are names registered by the model. They can refer to a layer, such as `"RMSNorm"`, or a
registered function, such as `"rotary_pos_emb"`. Use `"org/repo:kernel_name"` to select a kernel from a Hub repository.
To choose a version or revision, pass a tuple of that string and a [metadata dictionary](#kernel-metadata).

```py
from transformers import AutoModelForCausalLM, KernelConfig

kernel_config = KernelConfig(
    kernel_mapping={
        "RMSNorm": ("kernels-community/liger-kernels:LigerRMSNorm", {"version": 4}),
    }
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    attn_implementation="kernels-community/flash-attn2",
    use_kernels=True,
    kernel_config=kernel_config,
    device_map="auto",
)
```

A repository string or tuple applies on every accelerator that kernels supports, and the layer uses PyTorch on CPU. To choose a different kernel for each device type, use a dictionary.

```py
from transformers import AutoModelForCausalLM, KernelConfig

kernel_config = KernelConfig(
    kernel_mapping={
        "RMSNorm": {
            "cuda": ("kernels-community/liger-kernels:LigerRMSNorm", {"version": 4}),
            "rocm": ("kernels-community/liger-kernels:LigerRMSNorm", {"version": 4}),
            "xpu": "kernels-community/rmsnorm:RMSNorm",  # defaulting to version 1
        }
    }
)
```

### Move a model to another device

Moving a model with `model.to()` doesn't change its kernels. Call `model.set_use_kernels(True)` after the move to apply the kernels mapped to the new device.

```py
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    use_kernels=True,
    kernel_config=kernel_config,
    device_map="cpu",
)

model.to("cuda")
model.set_use_kernels(True)
```

Transformers picks the kernel for the model's current device and mode when the model loads, when you call `set_use_kernels(True)`, and when `train()` or `eval()` changes the mode. In this example, the CPU model uses PyTorch for RMSNorm, and after the move and `set_use_kernels(True)` call, RMSNorm will use the Liger RMSNorm.

### Kernel metadata

Add a metadata dict to control which kernel build is loaded.

| Option | Description | Default |
|---|---|---|
| `version` | Major version of the kernel repository. `2` loads the latest build on the repository's `v2` branch. | `1` |
| `revision` | Exact tag, branch, or commit to load instead of a version. | --- |
| `trust_remote_code` | Allows a repository outside the trusted `kernels-community` organization. Loading a kernel runs code from that repository on your machine. | `False` |

Older branches of a kernel repository may not have builds for your PyTorch and CUDA versions. If a kernel fails to load, try a newer `version` before concluding your hardware is unsupported.

### Inherited mappings

A `KernelConfig` inherits the default Transformers kernel mapping for Hub kernels, and entries in `kernel_mapping`
override the default for the corresponding layers and functions. Set `inherit_mapping=False` to use only the entries in `kernel_mapping`. Everything you leave out falls back to standard PyTorch. This is useful when benchmarking a
specific kernel or testing a custom implementation without applying the other defaults.

The configuration below maps the `rotary_pos_emb` function to a RoPE kernel and leaves every other operation on
PyTorch. The function name must be registered by the model.

```py
from transformers import AutoModelForCausalLM, KernelConfig

kernel_config = KernelConfig(
    kernel_mapping={
        "rotary_pos_emb": (
            "kernels-community/rotary:apply_rotary_transformers",
            {"version": 2},
        ),
    },
    inherit_mapping=False,
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    use_kernels=True,
    kernel_config=kernel_config,
    device_map="auto",
)
```

## Module fusion

Fuse adjacent modules into a single kernel by passing a tuple of `(class_name, path_pattern)` pairs as the key in [`KernelConfig`]. All patterns must share the same parent module. `*` matches any single path segment.

```python
from transformers import AutoModelForCausalLM, KernelConfig

kernel_config = KernelConfig(
    {
        (
            ("RMSNorm", "model.layers.*.post_attention_layernorm"),
            ("MLP",     "model.layers.*.mlp"),
        ): "owner/fused-rmsnorm-mlp:RMSNormMLP",
    }
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    use_kernels=True,
    kernel_config=kernel_config,
    device_map="auto",
)
```

Fusion requires the kernel repo to provide a companion `KernelNameLayout` class alongside the `KernelName` class. See the [Writing kernels](./writing_kernels) guide for how to implement one.

When a kernel fuses layers or has a `KernelNameLayout` class, load the model directly on the target device. Transformers applies fusions and layouts only while it builds the model, so `set_use_kernels(True)` after loading can replace `forward` but can't fuse layers. With `device_map="auto"`, Transformers estimates the device before building the model, so pass an explicit device if the estimate could be wrong, for example when you set `max_memory`.

## Local kernels

Load kernels from local file paths with `use_local_kernel=True` in [`KernelConfig`]. This loads from a local filesystem path instead of a Hub repository.

Local kernels use `/abs/path:layer_name` instead of the Hub format `org/repo:layer_name`.

```py
from transformers import KernelConfig, AutoModelForCausalLM

kernel_mapping = {
    "RMSNorm": "/path/to/liger-kernels:LigerRMSNorm",
}
kernel_config = KernelConfig(kernel_mapping, use_local_kernel=True)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B",
    device_map="auto",
    use_kernels=True,
    kernel_config=kernel_config
)
```

A local `KernelConfig` doesn't inherit the default Transformers mapping. Operations you leave out of `kernel_mapping`
use PyTorch.

## Disable kernels globally

Set the `USE_HUB_KERNELS` environment variable to disable Hub kernels everywhere without changing your code.

```bash
export USE_HUB_KERNELS=0  # or OFF or NO
```

This takes precedence over `use_kernels=True`. [`~PreTrainedModel.from_pretrained`] logs a warning and loads the
PyTorch implementations instead. It also disables the Hub kernels that some quantization methods and mixture-of-experts
layers load on their own, such as `kernels-community/finegrained-fp8` and `kernels-community/megablocks`. Those
methods then use a locally installed package if one is available.

## Troubleshooting

Kernel integration depends on hardware, drivers, and package versions working together. The following sections cover common failures.

### Installation issues

Because kernels are enabled by default, [`~PreTrainedModel.from_pretrained`] raises a "Kernels are not available"
error when the kernels package is missing or its version falls outside the range Transformers supports. This can
happen when another package pins an older `kernels` version. Reinstall Transformers to get a compatible version.

```bash
pip install -U transformers
```

If you can't change the installed version, pass `use_kernels=False` or set `USE_HUB_KERNELS=0`.

### Kernel loading failures

If specific kernels fail to load, try the following.

- Check your hardware compatibility with the kernel requirements.
- Verify your CUDA/ROCm/Metal drivers are up to date.
- Consult the kernel repository documentation for known issues.

### Device compatibility

Not all kernels support all devices. The library falls back to standard PyTorch operations if a kernel is unavailable for your hardware. Check kernel repository documentation for device-specific support.

## Resources

- [Kernels](https://github.com/huggingface/kernels) repository
- [Enhance Your Models in 5 Minutes with the Hugging Face Kernel Hub](https://huggingface.co/blog/hello-hf-kernels) blog post
- Discover kernels in the [kernels-community](https://huggingface.co/kernels-community) org
