---
name: port-hf-to-lightformer
description: Port a Hugging Face Transformers inference operation or checkpoint-to-layer path to Lightformer's native runtime and verify numerical agreement against original weights.
---

Start at the last verified tensor boundary. Locate the actual forward method under
`src/transformers/models/<family>/` and its configuration. Follow any generated-file
notice to the modular source before changing model code. For each operand record its
checkpoint name, storage dtype, logical shape, reduction axes and layout. Trace
casts, accumulation, scaling and output rounding in execution order.

Follow the [source layout map](../../../native/README.md#layout) to locate the matching native module.
Search [the native API](../../../native/include/lightformer.h) and the model policies
before writing a kernel. Keep file access and row selection in the reusable reader,
weight names and precision choices in a model adapter, and arithmetic in the backend.
The [Llama adapter](../../../native/src/transformers/models/llama/modeling_llama.c) shows the boundary.
Preserve optional GPU tooling when adding a CPU path.

Reproduce the [checkpoint validation](../../../native/README.md#cpu-checkpoint-cli).
Use a deterministic fixture that exposes a plausible mistake. In
[test_checkpoint.py](../../../native/tests/test_checkpoint.py), distinct rows,
non-unit gains and a visible epsilon expose token reordering, omitted scaling and
configuration defaults. Shards with a decoy single file exercise index precedence.
For real weights, pin the revision and verify that the reference kept their stored
precision. Set tolerances for each dtype before comparing every component, shape
and output dtype. See [the reference check](../../../native/tests/check_first_norm.py).
Record the largest error, actual devices tested, build/runtime dependencies and
unsupported variants with the reproducing commands.

## Verified Llama query projection

Use the verified three rows from first-norm as X with shape [3, hidden_size].
Inspect `model.layers.0.self_attn.q_proj.weight` in the pinned SmolLM2 checkpoint.
Its layout is [num_attention_heads * head_dim, hidden_size]. Trace the checkpoint's
attention_bias setting (false here). Compare X times the transposed weight against
`base.layers[0].self_attn.q_proj(X)` before head reshaping, rotary embedding or
attention. Verify the output shape and repeated rows. Choose a nonsymmetric tiny
weight matrix to catch transposition errors. Run the documented `q-proj` reference check. For K and V, derive output width from the KV head count.
