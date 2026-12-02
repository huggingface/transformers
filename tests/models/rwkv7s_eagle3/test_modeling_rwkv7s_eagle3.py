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

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoModelForCausalLM, Rwkv7sEagle3Config, is_torch_available
from transformers.testing_utils import require_torch, require_torch_gpu

from ..rwkv7s.test_modeling_rwkv7s import tiny_config


if is_torch_available():
    import torch
    from safetensors import safe_open

    from transformers import Eagle3Rwkv7sForCausalLM, Eagle3Rwkv7sModel, Rwkv7sForCausalLM

    all_model_classes = (Eagle3Rwkv7sModel, Eagle3Rwkv7sForCausalLM)


def draft_config(**kwargs):
    values = {
        "vocab_size": 128,
        "draft_vocab_size": 16,
        "hidden_size": 64,
        "intermediate_size": 32,
        "context_length": 32,
        "target_num_hidden_layers": 2,
        "eos_token_id": None,
    }
    return Rwkv7sEagle3Config(**(values | kwargs))


@require_torch
class Rwkv7sEagle3CheckpointTest(unittest.TestCase):
    def test_save_load_and_bind_target_embeddings(self):
        target = Rwkv7sForCausalLM(tiny_config())
        draft = Eagle3Rwkv7sForCausalLM(draft_config())
        draft.bind_target_embeddings(target)
        target_ids = torch.arange(draft.config.draft_vocab_size) * 2 + 1
        draft.set_draft_vocab(target_ids)
        with tempfile.TemporaryDirectory() as directory:
            draft.save_draft_pretrained(directory)
            config = json.loads((Path(directory) / "config.json").read_text())
            self.assertEqual(config["architectures"], ["Eagle3Rwkv7sForCausalLM"])
            with safe_open(Path(directory) / "model.safetensors", framework="pt") as weights:
                self.assertNotIn("model.embed_tokens.weight", weights.keys())
                self.assertFalse(any(name.startswith("model.embedding_norm.") for name in weights.keys()))
            loaded, info = AutoModelForCausalLM.from_pretrained(directory, output_loading_info=True)
        self.assertEqual(info["missing_keys"], set())
        loaded.bind_target_embeddings(target)
        self.assertIs(loaded.model.embed_tokens, target.model.embed_tokens)
        self.assertIs(loaded.model.embedding_norm, target.model.embedding_norm)
        self.assertFalse(any(p.requires_grad for p in loaded.model.embedding_norm.parameters()))
        self.assertFalse(loaded.model.embed_tokens.weight.requires_grad)
        torch.testing.assert_close(loaded.target_vocab_ids(), target_ids)
        torch.testing.assert_close(loaded.t2d.nonzero().flatten(), target_ids)
        torch.testing.assert_close(loaded.state_dict(), draft.state_dict())


@require_torch_gpu
class Rwkv7sEagle3DistillationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(132)
        self.draft = Eagle3Rwkv7sForCausalLM(draft_config()).cuda().bfloat16()

    @torch.no_grad()
    def test_unroll_matches_cached_autoregression(self):
        draft = self.draft.eval()
        layer = draft.model.layers[0]
        for weight in (
            draft.model.eh_proj.weight,
            layer.linear_attn.o_proj.weight,
            layer.linear_attn.w1,
            layer.linear_attn.g1,
            layer.mlp.down_proj.weight,
            layer.mlp.s2,
            layer.mlp.rosa_proj.weight,
        ):
            weight.normal_(std=0.06)
        for packed in (False, True):
            with self.subTest(packed=packed):
                lengths = (6, 1, 4) if packed else (6, 6)
                sequences = [torch.tensor([1, 3, 2, 3, 2, 3][:length], device="cuda") for length in lengths]
                ids = torch.cat(sequences)[None] if packed else torch.stack(sequences)
                cu = (
                    torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                    if packed
                    else None
                )
                aux = [torch.randn((*ids.shape, 64), device="cuda", dtype=torch.bfloat16) for _ in range(2)]
                teacher = torch.randn((*ids.shape, 128), device="cuda")
                combined = draft.model.combine_hidden_states(aux).reshape(-1, 64).split(lengths)
                expected_hidden, expected_logits = ([] for _ in range(3)), ([] for _ in range(3))
                expected_hidden, expected_logits = tuple(expected_hidden), tuple(expected_logits)
                for seq, hidden in zip(sequences, combined, strict=True):
                    cache = None
                    for t in range(len(seq) - 2):
                        base = draft(seq[None, t + 1 : t + 2], hidden[None, t : t + 1], cache=cache)
                        cache = base.cache
                        expected_hidden[0].append(base.feedback_hidden_state.flatten(0, 1))
                        expected_logits[0].append(base.logits.flatten(0, 1))
                        branch = cache.clone()
                        out = base
                        for step in range(1, min(3, len(seq) - t - 2)):
                            out = draft(
                                seq[None, t + step + 1 : t + step + 2], out.feedback_hidden_state, cache=branch
                            )
                            expected_hidden[step].append(out.feedback_hidden_state.flatten(0, 1))
                            expected_logits[step].append(out.logits.flatten(0, 1))
                actual_hidden, actual_logits = [], []
                norm_hook = draft.model.norm.register_forward_pre_hook(lambda _, args: actual_hidden.append(args[0]))
                head_hook = draft.lm_head.register_forward_hook(lambda _, args, out: actual_logits.append(out))
                try:
                    out = draft.forward_distill(ids, aux, teacher_logits=teacher, cu_seq_lens_q=cu)
                finally:
                    norm_hook.remove()
                    head_hook.remove()
                self.assertEqual(len(out.step_losses), 3)
                for step in range(3):
                    torch.testing.assert_close(
                        actual_hidden[step].float(), torch.cat(expected_hidden[step]).float(), atol=0.02, rtol=0.02
                    )
                    torch.testing.assert_close(
                        actual_logits[step].float(), torch.cat(expected_logits[step]).float(), atol=0.02, rtol=0.02
                    )

    def test_multistep_optimization_full_and_topk_teacher(self):
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 2, 3, 4]], device="cuda")
        aux = torch.randn((*ids.shape, 128), device="cuda", dtype=torch.bfloat16)
        mask = torch.ones_like(ids, dtype=torch.bool)
        mask[:, 3] = False
        for topk in (False, True):
            with self.subTest(topk=topk):
                draft = Eagle3Rwkv7sForCausalLM(draft_config()).cuda().bfloat16()
                draft.set_draft_vocab(torch.arange(16, device="cuda") * 2)
                teacher = torch.full((*ids.shape, 128), -10.0, device="cuda")
                teacher[:, :, 12] = 10.0
                teacher[:, :, 13] = 9.0
                if topk:
                    probs, indices = teacher.topk(2, dim=-1)
                    kwargs = {"teacher_topk_logits": probs, "teacher_topk_indices": indices}
                else:
                    kwargs = {"teacher_logits": teacher}
                optimizer = torch.optim.SGD(draft.parameters(), lr=0.05)
                for iteration in range(6):
                    out = draft.forward_distill(ids, aux, loss_mask=mask, embedding_noise_std=0.0, **kwargs)
                    if iteration == 0:
                        before = out
                    optimizer.zero_grad(set_to_none=True)
                    out.loss.backward()
                    optimizer.step()
                self.assertEqual(len(out.step_losses), 3)
                for start, end in zip(before.step_losses, out.step_losses, strict=True):
                    self.assertLess(end.item(), start.item())
                self.assertGreater(torch.stack(out.step_accuracies).mean(), torch.stack(before.step_accuracies).mean())
