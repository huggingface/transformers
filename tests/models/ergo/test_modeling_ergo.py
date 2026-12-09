# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Ergo model."""

import random
import tempfile
import unittest

from transformers import is_torch_available, set_seed
from transformers.testing_utils import is_fsdp_test, require_torch, require_torch_greater_or_equal, torch_device

from ..._helpers import ids_tensor
from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...distributed_testing_utils import _get_rank_device, run_distributed
from ...test_fsdp_mixin import BF16_GRAD_RTOL
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import ErgoConfig, ErgoForCausalLM, ErgoModel
    from transformers.distributed import DistributedConfig


def _test_fsdp2_mixed_dtype_training(rank, checkpoint_dir, input_ids):
    device = _get_rank_device(rank)
    input_ids = input_ids.to(device)
    reference = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(
        device
    )
    model = ErgoForCausalLM.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        distributed_config=DistributedConfig(fsdp_size=2, fsdp_cpu_offload=False),
    )
    reference.train()
    model.train()
    expected = reference(input_ids, labels=input_ids, use_cache=False)
    actual = model(input_ids, labels=input_ids, use_cache=False)
    torch.testing.assert_close(actual.loss, expected.loss)
    expected.loss.backward()
    actual.loss.backward()
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        expected_parameter = reference_parameters[name]
        assert parameter.dtype == expected_parameter.dtype, name
        # The two BF16 backward passes round differently: compare gradient norms, as the FSDP tester mixin does (an
        # element-wise check with `atol=1e-5` failed ~10% of random initializations)
        torch.testing.assert_close(
            parameter.grad.full_tensor().norm(),
            expected_parameter.grad.norm(),
            rtol=BF16_GRAD_RTOL,
            atol=0.0,
            msg=name,
        )


class ErgoModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = ErgoModel

    small_config_overrides = {
        "hidden_size": 64,
        "num_attention_heads": 4,
        "first_dense_intermediate_size": 48,
        "shared_intermediate_size": 24,
        "moe_intermediate_size": 64,  # DeepGEMM requires a multiple of 64 for the down projection's input.
        # The first layer attends to a window and has a dense MLP, the second one attends to the whole context and has
        # experts
        "global_attention_every_n_layers": 2,
    }


@require_torch
class ErgoModelTest(CausalLMModelTest, UnittestCompatMixin):
    model_tester_class = ErgoModelTester
    model_split_percents = [0.5, 0.85, 0.9]  # it tries to offload everything with the default value

    @unittest.skip("Ergo introduced its forward API with the `cache` argument.")
    def test_bc_cache_name_forward(self):
        pass

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        # Checkpoints have no base model prefix, so the names of the base model alone are not all mapped back
        super().test_reverse_loading_mapping(check_keys_were_modified, skip_base_model=True)

    def test_residual_stream_stays_in_float32(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model = ErgoForCausalLM(config)
            expected_router_weight = model.model.layers[1].mlp.gate.linear.weight.detach().to(torch_device)
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16).to(torch_device).eval()

        torch.testing.assert_close(
            model.model.layers[1].mlp.gate.linear.weight, expected_router_weight, rtol=0, atol=0
        )
        self.assertEqual(model.model.layers[1].mlp.experts.up_proj.dtype, torch.bfloat16)
        with torch.no_grad():
            outputs = model(**inputs_dict, output_hidden_states=True)
        self.assertEqual({hidden_states.dtype for hidden_states in outputs.hidden_states}, {torch.float32})
        self.assertEqual(outputs.logits.dtype, torch.float32)

    @require_torch_greater_or_equal("2.8")
    @is_fsdp_test
    def test_fsdp2_mixed_dtype_training(self):
        self._skip_if_mps()
        self._skip_if_single_process_device()
        self._skip_if_insufficient_devices(2)
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        # Deterministic weights and inputs, so that a failure can be reproduced
        set_seed(0)
        input_ids = ids_tensor(inputs_dict["input_ids"].shape, config.vocab_size, rng=random.Random(0)).cpu()
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            # Isolate FSDP grouping from the original checkpoint format's transposed weights.
            ErgoForCausalLM(config).save_pretrained(checkpoint_dir, save_original_format=False)
            run_distributed(2)(_test_fsdp2_mixed_dtype_training)(checkpoint_dir, input_ids)


@require_torch
class ErgoIntegrationTest(unittest.TestCase):
    def test_sdpa_logits_match_reference_model(self):
        config = ErgoConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            first_dense_intermediate_size=24,
            shared_intermediate_size=16,
            moe_intermediate_size=8,
            num_experts=4,
            num_experts_per_tok=2,
            moe_routed_scaling_factor=2**0.5,
            sliding_window=4,
            global_attention_every_n_layers=2,
            global_attention_scale=1.5,
            initializer_range=0.25,
            pad_token_id=None,
        )
        model = ErgoForCausalLM(config)
        # Recreate the reference checkpoint independently of the model's initialization and module registration order.
        generator = torch.Generator().manual_seed(0)
        for name, tensor in sorted(model.state_dict().items()):
            tensor.normal_(mean=1.0 if "norm" in name else 0.0, std=config.initializer_range, generator=generator)

        with tempfile.TemporaryDirectory() as checkpoint_dir:
            model.save_pretrained(checkpoint_dir)
            model = ErgoForCausalLM.from_pretrained(checkpoint_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to(torch_device)
        input_ids = torch.tensor([[27, 20, 16, 8, 9, 1, 2, 0]], device=torch_device)
        with torch.no_grad():
            logits = model(input_ids).logits[0].cpu()

        # The reference model produced these final-token logits in bf16 with the same weights and input IDs.
        expected_logits = torch.tensor(
            [
                2.37302, 0.77111, -0.70923, 1.24813, -0.11512, 1.59470, -1.37151, 2.76350,
                -0.76743, 1.19207, -2.48953, -2.19324, -0.22080, 0.88164, 1.24095, -0.58366,
                3.19297, -0.00008, -1.52792, 1.51696, 2.59393, -1.66312, -1.51730, 2.53036,
                -0.66511, 0.35579, -1.13868, -0.11314, 0.35275, -0.87769, 0.91574, 2.75441,
            ]
        )  # fmt: skip
        atol = 0.02
        torch.testing.assert_close(logits[-1], expected_logits, rtol=0, atol=atol)
        expected_across_positions = torch.tensor(
            [1.33998, 1.13097, 1.67545, 1.44971, 0.07750, 2.00424, 1.21753, 1.59470]
        )
        torch.testing.assert_close(logits[:, 5], expected_across_positions, rtol=0, atol=atol)
