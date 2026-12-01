# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from transformers import is_torch_available
from transformers.testing_utils import require_torch_gpu, require_triton, torch_device


if is_torch_available():
    import torch

    from transformers import modeling_jetlong
    from transformers.cache_utils import DynamicCache
    from transformers.jetlong_context import commit_jetlong_context, prepare_jetlong_context


@require_torch_gpu
@require_triton()
class JetLongCachedAttentionTest(unittest.TestCase):
    def setUp(self):
        super().setUp()
        if torch.cuda.get_device_capability(torch_device) not in ((9, 0), (10, 0)):
            self.skipTest("Fused Jet-Long attention requires SM90 or SM100.")
        torch.manual_seed(7)
        self.module = SimpleNamespace(config=SimpleNamespace(output_attentions=False), training=False, is_causal=True)
        self.policy = {"type": "jetlong", "native_context_length": 8, "local_window": 3}

    def _assert_fused_matches_reference(self, query, key, value, context, **kwargs):
        from transformers.integrations import jetlong_cached_attention as streaming

        dispatched = []

        def record(*args, **kernel_kwargs):
            output = launch(*args, **kernel_kwargs)
            dispatched.append(output)
            return output

        launch = streaming.jetlong_cached_attention
        run = modeling_jetlong.jetlong_attention_forward
        args = (self.module, query, key, value, None)
        options = {"jetlong_context": context, "scaling": query.shape[-1] ** -0.5, **kwargs}
        with torch.inference_mode(), patch.object(streaming, "jetlong_cached_attention", side_effect=record):
            actual, _ = run(*args, **options)
        context._phase_cache.clear()
        with torch.inference_mode(), patch.object(modeling_jetlong, "_try_fast_attention", return_value=None):
            expected, _ = run(*args, **options)
        self.assertEqual(len(dispatched), 1)
        self.assertIsNotNone(dispatched[0])
        torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.035)
        return actual

    def test_cached_queries_cross_a_group_boundary(self):
        prefix, query_length, channels = 15, 4, 80
        length = prefix + query_length
        query = torch.randn(1, 6, query_length, channels, device=torch_device, dtype=torch.float16)
        key = torch.randn(1, 2, length, channels, device=torch_device, dtype=query.dtype)
        value = torch.randn(1, 2, length, 96, device=torch_device, dtype=query.dtype)
        position = torch.arange(length, device=torch_device)[None]
        frequency = torch.logspace(0, -4, 32, device=torch_device)
        cache = DynamicCache()
        context_args = {"batch_size": 1, "attention_mask": None, "cache": cache, "inv_freq": frequency}
        before = prepare_jetlong_context(self.policy, position[..., :prefix], **context_args)
        cache.update(key[..., :prefix, :], value[..., :prefix, :], layer_idx=0)
        commit_jetlong_context(cache, before)
        context = prepare_jetlong_context(self.policy, position[..., prefix:], **context_args)
        self.assertEqual(context.varying_group_ids, (2, 3))
        self._assert_fused_matches_reference(query, key, value, context)

    def test_wide_prefill_accepts_mask_and_sink(self):
        length = 19
        query = torch.randn(1, 4, length, 512, device=torch_device, dtype=torch.bfloat16)
        key = torch.randn(1, 2, length, 512, device=torch_device, dtype=query.dtype)
        value = torch.randn(1, 2, length, 96, device=torch_device, dtype=query.dtype)
        bias = torch.randn(1, 1, length, length, device=torch_device)
        bias[..., 2, :] = -torch.inf
        context = prepare_jetlong_context(
            self.policy,
            torch.arange(length, device=torch_device)[None],
            batch_size=1,
            attention_mask=bias,
            cache=None,
            inv_freq=torch.logspace(0, -4, 128, device=torch_device),
            rotary_layout="suffix_interleaved",
        )
        sinks = torch.tensor([1.0, -0.75, 0.25, 2.0], device=torch_device)
        result = self._assert_fused_matches_reference(query, key, value, context, softcap=3.0, s_aux=sinks)
        torch.testing.assert_close(result[:, 2], torch.zeros_like(result[:, 2]), atol=0.0, rtol=0.0)

    def test_cached_queries_accept_broadcast_mask_bias_and_sinks(self):
        query_length, key_length, channels = 4, 19, 64
        prefix = key_length - query_length
        dtype = torch.bfloat16
        query = torch.randn(1, 6, query_length, channels, device=torch_device, dtype=dtype)
        key = torch.randn(1, 2, key_length, channels, device=torch_device, dtype=dtype)
        value = torch.randn(1, 2, key_length, 48, device=torch_device, dtype=dtype)
        positions = torch.arange(key_length, device=torch_device)[None]
        cache = DynamicCache()
        context_args = {"batch_size": 1, "cache": cache, "inv_freq": torch.logspace(0, -4, 32, device=torch_device)}
        before = prepare_jetlong_context(self.policy, positions[..., :prefix], attention_mask=None, **context_args)
        cache.update(key[..., :prefix, :], value[..., :prefix, :], layer_idx=0)
        commit_jetlong_context(cache, before)
        mask = torch.tensor([[[[True], [False], [True], [False]]]], device=torch_device)
        strided_bias = torch.randn(6, 1, 2 * key_length, device=torch_device)[..., ::2]
        broadcast_bias = torch.randn(1, 6, 1, 1, device=torch_device)
        sinks = torch.linspace(-1.0, 1.0, 6, device=torch_device)
        for attention_mask, bias in ((None, strided_bias), (mask, broadcast_bias)):
            with self.subTest(custom_mask=attention_mask is not None):
                context = prepare_jetlong_context(
                    self.policy, positions[..., prefix:], attention_mask=attention_mask, **context_args
                )
                actual = self._assert_fused_matches_reference(
                    query, key, value, context, s_aux=sinks, softcap=2.0, position_bias=bias
                )
                if attention_mask is not None:
                    torch.testing.assert_close(actual[:, 1::2], torch.zeros_like(actual[:, 1::2]), atol=0.0, rtol=0.0)

    def test_compiled_static_token_uses_logical_cursor(self):
        capacity = 289
        positions = torch.arange(capacity, device=torch_device)[None]
        query = torch.randn(1, 6, 1, 64, device=torch_device, dtype=torch.bfloat16)
        key = torch.randn(1, 2, capacity, 64, device=torch_device, dtype=query.dtype)
        value = torch.randn(1, 2, capacity, 80, device=torch_device, dtype=query.dtype)
        mask = (positions % 7 != 0)[:, None, None, :]
        bias = torch.rand(1, 6, 1, 1, device=torch_device)
        template = prepare_jetlong_context(
            self.policy,
            positions,
            batch_size=1,
            attention_mask=None,
            cache=None,
            inv_freq=torch.logspace(0, -4, 32, device=torch_device),
        )

        def run(cursor):
            q_position = (cursor - 1).reshape(1, 1)
            groups = q_position // self.policy["native_context_length"] + 1
            context = replace(
                template,
                q_positions=q_position,
                q_relative_positions=q_position,
                q_ordinals=q_position,
                q_valid=torch.ones_like(q_position, dtype=torch.bool),
                q_segments=torch.zeros_like(q_position),
                k_valid=positions < cursor,
                group_size=groups,
                group_per_row=groups,
                static_capacity=capacity,
                static_cursor=cursor,
                mask_override=mask,
            )
            return modeling_jetlong.jetlong_attention_forward(
                self.module, query, key, value, mask, jetlong_context=context, position_bias=bias
            )[0]

        graphs = []

        def capture(graph, inputs):
            graphs.append(graph)
            return graph.forward

        with torch.inference_mode(), patch.object(modeling_jetlong, "_try_fast_attention", return_value=None):
            compiled = torch.compile(run, backend=capture, fullgraph=True)
            for length in (83, 133):
                cursor = torch.tensor(length, device=torch_device)
                torch.testing.assert_close(compiled(cursor), run(cursor), atol=0.004, rtol=0.035)
        self.assertEqual(len(graphs), 1)
        self.assertTrue(
            any(node.target is torch.ops.transformers.jetlong_static_decode.default for node in graphs[0].graph.nodes)
        )
