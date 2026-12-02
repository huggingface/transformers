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

from transformers import is_torch_available
from transformers.testing_utils import require_torch_gpu

from .test_modeling_rwkv7s import tiny_config


if is_torch_available():
    import torch

    from transformers import Rwkv7sForCausalLM

    all_model_classes = (Rwkv7sForCausalLM,)


@require_torch_gpu
class Rwkv7sRosaCacheTest(unittest.TestCase):
    @torch.no_grad()
    def test_gpu_rosa_cache_lifecycle(self):
        from transformers.models.rwkv7s.modeling_rwkv7s import compute_rwkv7s_rosa_ids

        history = torch.tensor([[1, 2, 3], [2, 1, 4]], device="cuda")
        model = Rwkv7sForCausalLM(tiny_config()).cuda().bfloat16().eval()
        cache = model(history, use_cache=True).cache
        clone = cache.clone()
        detached = cache.detach()
        cache.batch_repeat_interleave(2)
        order = torch.tensor([3, 0, 0, 0, 2, 0], device="cuda", dtype=torch.int32)[::2]
        cache.batch_select_indices(order)
        suffix = torch.tensor([[2, 1], [1, 2], [2, 1]], device="cuda")
        expected = compute_rwkv7s_rosa_ids(torch.cat((history[order.long() // 2], suffix), dim=1).cpu())[:, -2:].cuda()
        torch.testing.assert_close(cache.step_rosa(suffix), expected)
        cache.reset(torch.tensor([0], device="cuda"))
        self.assertEqual(cache.step_rosa(suffix[:1].expand(3, -1))[0, 0].item(), -1)
        cache.reset()
        torch.testing.assert_close(cache.step_rosa(suffix), compute_rwkv7s_rosa_ids(suffix))
        long_seq = torch.arange(40, device="cuda").remainder(7).unsqueeze(0).expand(3, -1)
        torch.testing.assert_close(
            cache.step_rosa(long_seq), compute_rwkv7s_rosa_ids(torch.cat((suffix, long_seq), dim=1))[:, 2:]
        )
        for copy in (clone, detached):
            torch.testing.assert_close(copy.step_rosa(suffix[:2].flip(0)), expected[[1, 0]])
