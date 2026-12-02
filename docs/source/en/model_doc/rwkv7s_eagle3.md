<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-02.*

# RWKV-7S EAGLE-3

RWKV-7S EAGLE-3 is a recurrent draft model for speculative decoding with an RWKV-7S target. It combines selected unnormalized target layer states, then conditions its TimeMix and dense ChannelMix blocks on target-token embeddings. The LM head predicts over a subset of the target vocabulary. Use `target_vocab_ids()` to map draft logit indices to target token IDs.

For distillation, pass the draft configuration's `eagle_aux_hidden_state_layer_ids` to the target as `aux_hidden_state_layer_ids`. Pass the resulting auxiliary states and either full teacher logits or teacher top-k logits and indices to `forward_distill`. The loss mask indexes target token positions in the original input. Use CUDA and BF16 weights for the FlashRWKV2 kernels.

Call `bind_target_embeddings(target)` to share the target embedding and its normalization layer. `save_draft_pretrained` omits those shared parameters from the draft checkpoint. Bind the target embeddings after loading such a checkpoint.

## Rwkv7sEagle3Config

[[autodoc]] Rwkv7sEagle3Config

## Eagle3Rwkv7sModel

[[autodoc]] Eagle3Rwkv7sModel

## Eagle3Rwkv7sForCausalLM

[[autodoc]] Eagle3Rwkv7sForCausalLM
    - forward
    - forward_distill
