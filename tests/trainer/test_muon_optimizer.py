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
import pytest
import torch
import torch.nn as nn

from transformers import Trainer, TrainingArguments
from transformers.muon import _HAS_TRITON, Muon, newton_schulz_orthogonalize


def test_muon_cpu_step_and_trainer_registration():
    args = TrainingArguments(output_dir="/tmp/test_muon", optim="muon", learning_rate=0.02)
    opt_cls, opt_kwargs = Trainer.get_optimizer_cls_and_kwargs(args)
    assert opt_cls is Muon
    assert opt_kwargs["lr"] == 0.02

    model = nn.Sequential(nn.Linear(32, 64), nn.LayerNorm(64), nn.Linear(64, 16))
    opt = opt_cls(model.parameters(), **opt_kwargs)
    x = torch.randn(4, 32)
    loss_before = model(x).pow(2).mean()
    loss_before.backward()
    opt.step()
    opt.zero_grad()
    loss_after = model(x).pow(2).mean()
    assert loss_after.item() < loss_before.item()


@pytest.mark.skipif(not torch.cuda.is_available() or not _HAS_TRITON, reason="Requires CUDA + Triton")
def test_muon_triton_matches_pytorch():
    G = torch.randn((512, 1024), device="cuda", dtype=torch.bfloat16)
    ref = newton_schulz_orthogonalize(G, steps=5, use_triton=False)
    tri = newton_schulz_orthogonalize(G, steps=5, use_triton=True)
    assert torch.allclose(tri, ref, atol=5e-2, rtol=5e-2)
