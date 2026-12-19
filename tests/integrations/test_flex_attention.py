# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

from transformers.testing_utils import (
    is_torch_available,
    require_flex_attention,
    require_torch_gpu,
    torch_device,
)


if is_torch_available():
    import torch
    from torch.nn.attention.flex_attention import create_block_mask

    from transformers.integrations.flex_attention import flex_attention_forward


@require_flex_attention
@require_torch_gpu
class FlexAttentionForwardTest(unittest.TestCase):
    def test_head_dim_512_forward_and_backward(self):
        # Gemma 4 global layers use head_dim 512, where the default flex block sizes fault on Blackwell and need more
        # shared memory than consumer GPUs have
        if torch.version.hip is not None:
            self.skipTest("The 32-row blocks only apply on CUDA, ROCm keeps the default blocks")
        torch.manual_seed(0)
        batch_size, num_heads, num_kv_heads, seq_len, head_dim = 1, 8, 2, 1024, 512
        query = torch.randn(batch_size, num_heads, seq_len, head_dim, device=torch_device, dtype=torch.bfloat16)
        key = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=torch_device, dtype=torch.bfloat16)
        value = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=torch_device, dtype=torch.bfloat16)
        query.requires_grad_()
        block_mask = create_block_mask(lambda b, h, q, kv: q >= kv, None, None, seq_len, seq_len, device=torch_device)

        output, _ = flex_attention_forward(torch.nn.Module(), query, key, value, block_mask)
        output.float().sum().backward()

        reference_query = query.detach().float().requires_grad_()
        reference = torch.nn.functional.scaled_dot_product_attention(
            reference_query, key.float(), value.float(), is_causal=True, enable_gqa=True
        )
        reference.sum().backward()

        torch.testing.assert_close(output.float(), reference.transpose(1, 2), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(query.grad.float(), reference_query.grad, rtol=2e-2, atol=2e-2)

    def test_s_aux_renormalization_keeps_lse_in_float32(self):
        # Casting LSE to bfloat16/float16 before sink renormalization truncates LSE precision
        # in bfloat16 and overflows LSE >= 65520 to inf -> NaN in float16.
        batch_size, num_heads, seq_len, head_dim = 1, 8, 128, 64
        module = torch.nn.Module()
        module.eval()

        # BF16 moderate logits (47.65 rounds to 47.75 in BF16 -> LSE ~ 291.352, sink = 290.0):
        # BF16 LSE rounds 291.352 to 292.0, shifting the output mean from 0.792969 to 1.0.
        q_bf16 = torch.zeros(batch_size, num_heads, seq_len, head_dim, device=torch_device, dtype=torch.bfloat16)
        k_bf16 = torch.zeros_like(q_bf16)
        v_bf16 = torch.ones_like(q_bf16)
        q_bf16[..., 0] = 48.0
        k_bf16[..., 0] = 47.65
        s_bf16 = torch.full((num_heads,), 290.0, device=torch_device, dtype=torch.bfloat16)

        out_bf16, lse_bf16 = flex_attention_forward(module, q_bf16, k_bf16, v_bf16, attention_mask=None, s_aux=s_bf16)
        scores = torch.matmul(q_bf16.float(), k_bf16.float().transpose(-2, -1)) * (head_dim**-0.5)
        ref_probs = torch.softmax(
            torch.cat([scores, s_bf16.float().view(1, -1, 1, 1).expand(batch_size, num_heads, seq_len, 1)], dim=-1),
            dim=-1,
        )[..., :-1]
        ref_bf16 = torch.matmul(ref_probs, v_bf16.float()).transpose(1, 2).to(torch.bfloat16)
        self.assertEqual(lse_bf16.dtype, torch.bfloat16)
        torch.testing.assert_close(out_bf16, ref_bf16, rtol=1e-2, atol=1e-2)

        # FP16 large logits (LSE ~ 66005 >= 65520): previously overflowed LSE to inf and produced NaN.
        q_fp16 = torch.zeros(batch_size, num_heads, seq_len, head_dim, device=torch_device, dtype=torch.float16)
        k_fp16 = torch.zeros_like(q_fp16)
        v_fp16 = torch.ones_like(q_fp16)
        q_fp16[..., 0] = 800.0
        k_fp16[..., 0] = 660.0
        s_fp16 = torch.full((num_heads,), 10.0, device=torch_device, dtype=torch.float16)

        out_fp16, lse_fp16 = flex_attention_forward(module, q_fp16, k_fp16, v_fp16, attention_mask=None, s_aux=s_fp16)
        self.assertEqual(lse_fp16.dtype, torch.float16)
        self.assertFalse(torch.isnan(out_fp16).any())
        torch.testing.assert_close(out_fp16, torch.ones_like(out_fp16), rtol=1e-3, atol=1e-3)
