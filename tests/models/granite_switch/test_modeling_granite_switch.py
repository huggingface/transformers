# Copyright 2026 IBM and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Granite Switch model."""

import tempfile
import unittest

from transformers import is_torch_available
from transformers.testing_utils import (
    Expectations,
    cleanup,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import (
        AutoTokenizer,
        DynamicCache,
        GraniteSwitchConfig,
        GraniteSwitchForCausalLM,
        GraniteSwitchModel,
        LogitsProcessor,
        LogitsProcessorList,
        StaticCache,
    )
    from transformers.models.granite_switch.configuration_granite_switch import SWITCH_LAYER_SLOTS
    from transformers.models.granite_switch.modeling_granite_switch import (
        GraniteSwitchDynamicLayer,
        GraniteSwitchState,
        GraniteSwitchStaticLayer,
        route_control_tokens,
    )

    class _ForceTokens(LogitsProcessor):
        """
        Forces the token generated once the sequence reaches each length in `forced`. A list of `(token_id,
        score)` forces a token per row, cycling over the rows, which is how beams are made to take different
        adapters. Every other token gets a large finite penalty rather than `-inf`, since prompt lookup drops a
        candidate the processor forbids outright, and the tests need it proposed and then rejected.
        """

        def __init__(self, forced):
            self.forced = forced

        def __call__(self, input_ids, scores):
            per_row = self.forced.get(input_ids.shape[1])
            if per_row is None:
                return scores
            per_row = per_row if isinstance(per_row, list) else [(per_row, 0.0)]
            rows = torch.arange(scores.shape[0], device=scores.device)
            token_ids, row_scores = (torch.tensor(column, device=scores.device) for column in zip(*per_row))
            forced = torch.full_like(scores, -1e4)
            forced[rows, token_ids[rows % len(per_row)]] = row_scores[rows % len(per_row)].to(scores.dtype)
            return forced


# Two adapters, whose control tokens sit at the top of the tester's small vocabulary. Picked so the
# routing tests can write a readable prompt.
ADAPTER_TOKEN_IDS = [95, 96]
ADAPTER_SUBSTITUTE_TOKEN_IDS = [10, 11]


class GraniteSwitchModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = GraniteSwitchModel

    def __init__(self, parent, num_adapters=2, dual_stream=False, **kwargs):
        super().__init__(parent=parent, **kwargs)
        self.layer_types = ["full_attention"] * self.num_hidden_layers
        self.num_adapters = num_adapters
        self.dual_stream = dual_stream
        if num_adapters > 0:
            self.adapter_token_ids = ADAPTER_TOKEN_IDS[:num_adapters]
            self.adapter_substitute_token_ids = ADAPTER_SUBSTITUTE_TOKEN_IDS[:num_adapters]
            self.adapter_names = [f"adapter_{index}" for index in range(num_adapters)]
            # `grouped_mm` needs 16-byte strides, so in 16-bit a rank must be a multiple of 8.
            self.max_lora_rank = 8
            self.adapter_ranks = [8] * num_adapters
        if dual_stream:
            self.cross_stream_rank = 8

    def get_config(self):
        # The tester's `num_hidden_layers` is the decoder layer count the common tests check, but the
        # config takes the on-disk count, which includes the switch's layer slots when there are adapters.
        kwargs = {
            key: getattr(self, key)
            for key in self.config_args + self.forced_config_args
            if key != "self" and hasattr(self, key)
        }
        if self.num_adapters > 0:
            kwargs["num_hidden_layers"] = self.num_hidden_layers + SWITCH_LAYER_SLOTS
            kwargs["layer_types"] = ["full_attention"] * SWITCH_LAYER_SLOTS + self.layer_types
        return self.config_class(**kwargs)


@require_torch
class GraniteSwitchModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = GraniteSwitchModelTester
    # Each adapter bank's `down_proj` (the LoRA B) is zero-initialized, which is what makes a fresh
    # adapter the identity. The chain rule then puts a zero on every `up_proj` gradient, so an
    # untrained model legitimately has adapter parameters with no gradient.
    test_all_params_have_gradient = False

    @unittest.skip(
        "The adapter banks are picked by control tokens, not by a learned router, so there are no router logits"
    )
    def test_moe_models_record_router_logits(self):
        pass

    @unittest.skip("The model has no tensor- or expert-parallel plan, so neither shards the adapter banks")
    def test_moe_parallel_plans_shard_experts(self):
        pass

    def test_reverse_loading_mapping(self):
        # The mapping covers both layouts, and only a Shadow Residual checkpoint has `cross_stream`,
        # so the check needs a model that carries every key it names.
        self.model_tester = GraniteSwitchModelTester(self, dual_stream=True)
        super().test_reverse_loading_mapping()

    def _route(self, input_ids):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        switch = GraniteSwitchModel(config).to(torch_device).switch
        return route_control_tokens(input_ids, switch.control_token_ids, switch.substitute_token_ids)

    def test_control_token_routes_latest_wins(self):
        """Every token takes the adapter of the most recent control token, and 0 before the first."""
        first, second = ADAPTER_TOKEN_IDS
        input_ids = torch.tensor([[5, first, 7, 8, second, 9, 9]], device=torch_device)
        adapter_indices, _ = self._route(input_ids)
        expected = torch.tensor([[0, 1, 1, 1, 2, 2, 2]], device=torch_device)
        torch.testing.assert_close(adapter_indices, expected)

    def test_config_counts_the_switch_layer_slots_on_disk(self):
        """With adapters, `config.json` counts the switch's layer slots; the model builds the rest."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        num_decoder_layers = self.model_tester.num_hidden_layers
        self.assertEqual(config.num_hidden_layers, num_decoder_layers)
        self.assertEqual(len(config.layer_types), num_decoder_layers)
        self.assertEqual(len(GraniteSwitchModel(config).layers), num_decoder_layers)

        on_disk = config.to_dict()
        self.assertEqual(on_disk["num_hidden_layers"], num_decoder_layers + SWITCH_LAYER_SLOTS)
        self.assertEqual(len(on_disk["layer_types"]), num_decoder_layers + SWITCH_LAYER_SLOTS)

        with tempfile.TemporaryDirectory() as tmp_dir:
            config.save_pretrained(tmp_dir)
            reloaded = GraniteSwitchConfig.from_pretrained(tmp_dir)
            from_json = GraniteSwitchConfig.from_json_file(f"{tmp_dir}/config.json")
        for loaded in (reloaded, from_json, GraniteSwitchConfig(**on_disk)):
            self.assertEqual(loaded.num_hidden_layers, num_decoder_layers)
            self.assertEqual(loaded.layer_types, config.layer_types)

        # Without adapters there is no switch, so nothing is counted.
        config_dict = {**on_disk, "num_adapters": 0, "num_hidden_layers": num_decoder_layers}
        for key in ("adapter_token_ids", "adapter_substitute_token_ids", "adapter_names", "adapter_ranks"):
            config_dict[key] = None
        config_dict.update(lora_target_modules=None, layer_types=None)
        plain = GraniteSwitchConfig(**config_dict)
        self.assertEqual(plain.num_hidden_layers, num_decoder_layers)
        self.assertEqual(plain.to_dict()["num_hidden_layers"], num_decoder_layers)

    def test_config_rejects_legacy_checkpoints(self):
        """SingleSwitch and unfused Shadow Residual checkpoints raise instead of loading wrong."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        on_disk = config.to_dict()
        with self.assertRaisesRegex(ValueError, "SingleSwitch"):
            GraniteSwitchConfig.from_dict({**on_disk, "switch_type": "single"})
        # A stale `switch_type: "multi"` is accepted and dropped.
        self.assertFalse(hasattr(GraniteSwitchConfig.from_dict({**on_disk, "switch_type": "multi"}), "switch_type"))
        with self.assertRaisesRegex(ValueError, "unfused_qkv"):
            GraniteSwitchConfig.from_dict({**on_disk, "unfused_qkv": True})

    def test_token_exchange_hides_the_control_token(self):
        """The decoder embeds a substitute id, so a control token is never itself embedded."""
        first, second = ADAPTER_TOKEN_IDS
        input_ids = torch.tensor([[5, first, 7, 8, second, 9, 9]], device=torch_device)
        _, modified_input_ids = self._route(input_ids)
        first_substitute, second_substitute = ADAPTER_SUBSTITUTE_TOKEN_IDS
        expected = torch.tensor([[5, first_substitute, 7, 8, second_substitute, 9, 9]], device=torch_device)
        torch.testing.assert_close(modified_input_ids, expected)
        self.assertFalse(any(token in modified_input_ids for token in ADAPTER_TOKEN_IDS))

    def test_routing_a_chunk_agrees_with_routing_it_in_pieces(self):
        """Feeding the state back makes routing a chunk at once the same as routing it in any split."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        switch = GraniteSwitchModel(config).to(torch_device).switch
        first, second = ADAPTER_TOKEN_IDS
        input_ids = torch.tensor(
            [[5, first, 7, 8, second, 9, 9], [first, 5, 6, 7, 8, second, first]], device=torch_device
        )
        whole_indices, whole_ids, whole_state = switch(input_ids)

        for split in ([1] * 7, [3, 4], [1, 5, 1]):
            with self.subTest(split=split):
                layer = GraniteSwitchDynamicLayer()
                indices, ids = [], []
                for chunk in input_ids.split(split, dim=1):
                    chunk_indices, chunk_ids, chunk_state = switch(chunk, layer.get_switch_state())
                    layer.update_switch_state(chunk_state)
                    indices.append(chunk_indices)
                    ids.append(chunk_ids)
                torch.testing.assert_close(torch.cat(indices, 1), whole_indices, rtol=0, atol=0)
                torch.testing.assert_close(torch.cat(ids, 1), whole_ids, rtol=0, atol=0)
                torch.testing.assert_close(layer.get_switch_state().adapter_index, whole_state.adapter_index)

    def test_carry_routes_the_tokens_before_the_first_control_token(self):
        """No carry is the base model, and a carry holds until the chunk's first control token."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        switch = GraniteSwitchModel(config).to(torch_device).switch
        input_ids = torch.tensor([[5, 7, ADAPTER_TOKEN_IDS[0], 8]], device=torch_device)
        control_ids, substitute_ids = switch.control_token_ids, switch.substitute_token_ids

        no_carry, _ = route_control_tokens(input_ids, control_ids, substitute_ids)
        zero_carry, _ = route_control_tokens(input_ids, control_ids, substitute_ids, torch.tensor([0]))
        carried, _ = route_control_tokens(input_ids, control_ids, substitute_ids, torch.tensor([2]))
        torch.testing.assert_close(no_carry, torch.tensor([[0, 0, 1, 1]], device=torch_device))
        torch.testing.assert_close(zero_carry, no_carry)
        torch.testing.assert_close(carried, torch.tensor([[2, 2, 1, 1]], device=torch_device))

    def _live_model(self, dual_stream=False):
        """A model whose adapters (and cross-stream) are not the identity, so routing shows in the logits."""
        tester = GraniteSwitchModelTester(self, dual_stream=dual_stream)
        config, _ = tester.prepare_config_and_inputs_for_common()
        torch.manual_seed(0)
        model = GraniteSwitchForCausalLM(config)
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if ("_adapters." in name or "cross_stream" in name) and name.endswith("down_proj"):
                    parameter.normal_(std=0.5)
        return model.to(torch_device).eval()

    def _assert_adapters_change_the_logits(self, model, input_ids):
        switch = model.model.switch
        _, as_base = route_control_tokens(input_ids, switch.control_token_ids, switch.substitute_token_ids)
        with torch.no_grad():
            routed, unrouted = model(input_ids).logits, model(as_base).logits
        self.assertFalse(torch.allclose(routed, unrouted, atol=1e-3), "the adapters should change the logits")

    def test_cached_decode_matches_the_full_sequence(self):
        """Prefill then decode token by token, with control tokens in the decode, equals one uncached pass."""
        first, second = ADAPTER_TOKEN_IDS
        # A control token in the prefill, a switch and a switch back inside the decode.
        input_ids = torch.tensor([[5, first, 7, 8, 9, 12, second, 13, 14, first, 15, 16]], device=torch_device)
        prefill_length = 4
        caches = {
            "dynamic": lambda config: DynamicCache(config=config),
            "static": lambda config: StaticCache(config=config, max_cache_len=input_ids.shape[1] + 4),
        }
        for dual_stream in (False, True):
            model = self._live_model(dual_stream=dual_stream)
            self._assert_adapters_change_the_logits(model, input_ids)
            with torch.no_grad():
                full = model(input_ids).logits
            for cache_name, make_cache in caches.items():
                with self.subTest(dual_stream=dual_stream, cache=cache_name), torch.no_grad():
                    cache = make_cache(model.config)
                    logits = [model(input_ids[:, :prefill_length], cache=cache).logits]
                    for position in range(prefill_length, input_ids.shape[1]):
                        logits.append(model(input_ids[:, position : position + 1], cache=cache).logits)
                    torch.testing.assert_close(torch.cat(logits, 1), full, rtol=1e-4, atol=1e-4)

    def test_cache_without_the_switch_layer_is_rejected(self):
        """A cache not built from the config has nowhere to keep the switch state, so it raises."""
        model = self._live_model()
        with self.assertRaisesRegex(ValueError, "routing state in the cache"), torch.no_grad():
            model(torch.tensor([[5, 6]], device=torch_device), cache=DynamicCache())

    def test_generate_matches_the_uncached_model(self):
        """Each decoding strategy gives the same tokens with the cache's switch state as without a cache.

        A logits processor forces control tokens mid-generation, so the cached run must also pick up a switch
        it generated itself. Two cases are built so that a cache op on the state matters: the beams are split
        across adapters, so a beam reorder that left the state behind would route a beam on another beam's
        adapter; and prompt lookup is made to propose a control token that verification rejects, so the crop
        has to drop that token's state.
        """
        model = self._live_model()
        first, second = ADAPTER_TOKEN_IDS
        # The prompt ends on the first adapter, and has the second's control token right after "30 31".
        prompt = torch.tensor([[5, first, 30, 31, second, 40, 41, first, 42]], device=torch_device)
        length = prompt.shape[1]
        # A switch at the fourth generated token.
        switch = {length + 3: second}
        # Beam 0 switches and the others do not; the processor sees `batch_size * num_beams` rows. The head
        # start keeps the switched beam's lineage alive next to the others, so later reorders mix adapters.
        split_beams = {length + 3: [(second, 0.0), (20, -1.0), (21, -1.0)]}
        # Generating "30 31" makes prompt lookup propose the second adapter's control token, which is
        # then rejected, leaving its state in the cache for the crop to drop.
        reject_lookup = {length: 30, length + 1: 31, length + 2: 50}

        def generate(forced, **kwargs):
            torch.manual_seed(0)
            processors = LogitsProcessorList([_ForceTokens(forced)])
            return model.generate(prompt, max_new_tokens=10, logits_processor=processors, pad_token_id=0, **kwargs)

        cases = {
            "greedy": (switch, {"do_sample": False}),
            "static_cache": (switch, {"do_sample": False, "cache_implementation": "static"}),
            "sampling": (switch, {"do_sample": True}),
            "beam_search": (split_beams, {"do_sample": False, "num_beams": 3}),
            "prompt_lookup": (reject_lookup, {"do_sample": False, "prompt_lookup_num_tokens": 3}),
        }
        for name, (forced, kwargs) in cases.items():
            with self.subTest(name):
                # Without a cache every step routes the whole sequence from scratch, which is the reference.
                reference_kwargs = {key: value for key, value in kwargs.items() if key != "prompt_lookup_num_tokens"}
                reference_kwargs.pop("cache_implementation", None)
                expected = generate(forced, use_cache=False, **reference_kwargs)
                torch.testing.assert_close(generate(forced, **kwargs), expected, rtol=0, atol=0)

    def test_multi_turn_continues_from_the_cache(self):
        """A second turn on the first turn's cache keeps routing from where the first turn left off."""
        model = self._live_model()
        prompt = torch.tensor([[5, ADAPTER_TOKEN_IDS[0], 7, 8, 9]], device=torch_device)
        options = {"max_new_tokens": 5, "do_sample": False, "pad_token_id": 0}
        # Without a control token the second turn runs on the carried adapter; with one it switches.
        for name, next_turn in (("carry", [20, 21, 22]), ("switch", [20, ADAPTER_TOKEN_IDS[1], 22])):
            with self.subTest(name):
                first_turn = model.generate(prompt, return_dict_in_generate=True, **options)
                next_turn = torch.tensor([next_turn], device=torch_device)
                input_ids = torch.cat([first_turn.sequences, next_turn], 1)
                continued = model.generate(input_ids, cache=first_turn.cache, **options)
                reference = model.generate(input_ids, use_cache=False, **options)
                torch.testing.assert_close(continued, reference, rtol=0, atol=0)

    def test_crop_then_rerun_matches_the_full_sequence(self):
        """Cropping drops the cropped positions' state too, across a control token, so re-running the tail agrees."""
        model = self._live_model()
        first, second = ADAPTER_TOKEN_IDS
        input_ids = torch.tensor([[5, first, 7, 8, second, 9, 12, first, 13, 14]], device=torch_device)
        with torch.no_grad():
            full = model(input_ids).logits
            for tokens_to_remove in (1, 3, 6):
                with self.subTest(tokens_to_remove=tokens_to_remove):
                    cache = DynamicCache(config=model.config)
                    model(input_ids, cache=cache)
                    cache.crop(-tokens_to_remove)
                    kept = input_ids.shape[1] - tokens_to_remove
                    self.assertEqual(cache.layers[0].get_switch_state().adapter_index.shape[1], kept)
                    tail = model(input_ids[:, kept:], cache=cache).logits
                    torch.testing.assert_close(tail, full[:, kept:], rtol=1e-4, atol=1e-4)

    def test_switch_layer_ops_move_the_state_with_the_keys(self):
        """Every cache op that moves the K/V moves the switch state the same way."""
        adapter_index = torch.arange(12, dtype=torch.int16).view(3, 4)
        # Each key carries its position's adapter index, so the two can be compared after every op.
        keys = adapter_index.float()[:, None, :, None].expand(3, 2, 4, 8).contiguous()
        layer = GraniteSwitchDynamicLayer()
        layer.update(keys, keys.clone())
        layer.update_switch_state(GraniteSwitchState(adapter_index=adapter_index))

        def assert_aligned(expected_shape):
            self.assertEqual(tuple(layer.switch_state.adapter_index.shape), expected_shape)
            torch.testing.assert_close(layer.keys[:, 0, :, 0], layer.switch_state.adapter_index.float())

        layer.reorder_cache(torch.tensor([2, 0, 1]))
        assert_aligned((3, 4))
        torch.testing.assert_close(layer.switch_state.adapter_index, adapter_index[[2, 0, 1]])
        layer.batch_repeat_interleave(2)
        assert_aligned((6, 4))
        layer.batch_select_indices(torch.tensor([0, 3, 5]))
        assert_aligned((3, 4))
        layer.crop(-1)
        assert_aligned((3, 3))
        self.assertEqual(layer.get_switch_state().last().tolist(), [10, 2, 6])
        layer.reset()
        self.assertIsNone(layer.get_switch_state())

    def test_static_switch_layer_keeps_a_fixed_shape(self):
        """The static layer hands back only the last position, `[batch_size, 1]`, and zeros once reset."""
        layer = GraniteSwitchStaticLayer(max_cache_len=8)
        layer.update_switch_state(GraniteSwitchState(adapter_index=torch.tensor([[0, 1, 1], [2, 2, 0]]).short()))
        layer.update_switch_state(GraniteSwitchState(adapter_index=torch.tensor([[2], [1]]).short()))
        self.assertEqual(tuple(layer.switch_state.adapter_index.shape), (2, 8))
        state = layer.get_switch_state()
        self.assertEqual(tuple(state.adapter_index.shape), (2, 1))
        self.assertEqual(state.last().tolist(), [2, 1])
        layer.reorder_cache(torch.tensor([1, 0]))
        self.assertEqual(layer.get_switch_state().last().tolist(), [1, 2])
        layer.reset()
        self.assertEqual(layer.get_switch_state().last().tolist(), [0, 0])

    def test_static_cache_decode_compiles_without_graph_breaks_or_recompiles(self):
        """With a static cache the decode step is one graph, reused for every step, including a switch."""
        model = self._live_model()
        first, second = ADAPTER_TOKEN_IDS
        input_ids = torch.tensor([[5, first, 7, 8, 9, second, 12, first, 13]], device=torch_device)
        prefill_length = 4
        torch._dynamo.reset()
        compiled = torch.compile(model, fullgraph=True, backend="eager")
        with torch.no_grad():
            full = model(input_ids).logits
            cache = StaticCache(config=model.config, max_cache_len=input_ids.shape[1] + 4)
            # Prefill runs eager, as in `generate`, which is where the static buffers are allocated.
            logits = [model(input_ids[:, :prefill_length], cache=cache).logits]
            with torch._dynamo.config.patch(error_on_recompile=True):
                for position in range(prefill_length, input_ids.shape[1]):
                    step = compiled(
                        input_ids[:, position : position + 1],
                        position_ids=torch.tensor([[position]], device=torch_device),
                        cache=cache,
                    )
                    logits.append(step.logits)
        torch._dynamo.reset()
        torch.testing.assert_close(torch.cat(logits, 1), full, rtol=1e-4, atol=1e-4)

    def test_inputs_embeds_matches_input_ids(self):
        """Embeddings stand in for ids exactly when there are no control tokens.

        Routing and token exchange both read ids, so a call with only embeddings runs on the base
        model. The two paths therefore agree exactly on a sequence with no control tokens in it,
        which is what this checks, by clearing them first.
        """
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteSwitchModel(config).to(torch_device).eval()

        input_ids = inputs["input_ids"]
        for control_token_id in ADAPTER_TOKEN_IDS:
            input_ids = torch.where(input_ids == control_token_id, torch.ones_like(input_ids), input_ids)

        with torch.no_grad():
            from_ids = model(input_ids=input_ids, attention_mask=inputs.get("attention_mask"))
            from_embeds = model(
                inputs_embeds=model.get_input_embeddings()(input_ids),
                attention_mask=inputs.get("attention_mask"),
            )
        torch.testing.assert_close(from_ids.last_hidden_state, from_embeds.last_hidden_state, rtol=0, atol=0)

    def test_adapters_start_as_the_identity(self):
        """Each bank's `down_proj` is zero-initialized, so a freshly built model is still the base model."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = GraniteSwitchModel(config)
        adapter_parameters = {name: parameter for name, parameter in model.named_parameters() if "_adapters." in name}
        self.assertTrue(adapter_parameters)
        for name, parameter in adapter_parameters.items():
            if name.endswith("down_proj"):
                self.assertTrue(torch.all(parameter == 0.0), f"{name} should be zero-initialized")
            else:
                self.assertTrue(torch.any(parameter != 0.0), f"{name} should not be zero-initialized")

    def test_no_adapters_builds_a_plain_granite_model(self):
        """`num_adapters=0` skips routing entirely and leaves every projection a plain Linear."""
        tester = GraniteSwitchModelTester(self, num_adapters=0)
        config, inputs = tester.prepare_config_and_inputs_for_common()
        model = GraniteSwitchModel(config).to(torch_device).eval()
        self.assertIsNone(model.switch)
        self.assertEqual(len(model.layers), config.num_hidden_layers)
        self.assertFalse(any("_adapters." in name for name, _ in model.named_parameters()))
        with torch.no_grad():
            model(**inputs)

    def test_shadow_residual_starts_equal_to_the_base_model(self):
        """`cross_stream` is the only path between the streams, and it is zero-initialized."""
        tester = GraniteSwitchModelTester(self, dual_stream=True)
        config, inputs = tester.prepare_config_and_inputs_for_common()
        dual_stream_model = GraniteSwitchForCausalLM(config).to(torch_device).eval()
        for layer in dual_stream_model.model.layers:
            self.assertTrue(torch.all(layer.cross_stream.down_proj == 0.0))

        single_stream_config = config.to_dict()
        single_stream_config["dual_stream"] = False
        single_stream_config["cross_stream_rank"] = None
        single_stream_model = GraniteSwitchForCausalLM(type(config)(**single_stream_config))
        single_stream_model.load_state_dict(
            {
                name: parameter
                for name, parameter in dual_stream_model.state_dict().items()
                if "cross_stream" not in name
            }
        )
        single_stream_model = single_stream_model.to(torch_device).eval()

        with torch.no_grad():
            dual_stream_logits = dual_stream_model(**inputs).logits
            single_stream_logits = single_stream_model(**inputs).logits
        torch.testing.assert_close(dual_stream_logits, single_stream_logits, rtol=0, atol=0)


@slow
@require_torch_accelerator
class GraniteSwitchIntegrationTest(unittest.TestCase):
    model_id = "ibm-granite/granite-switch-4.1-3b-preview"
    messages = [{"role": "user", "content": "When was the Eiffel Tower completed?"}]
    documents = [{"doc_id": "1", "text": "The Eiffel Tower was completed in 1889 for the World's Fair."}]

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_id)
        cls.model = GraniteSwitchForCausalLM.from_pretrained(
            cls.model_id, device_map=torch_device, dtype=torch.bfloat16
        )

    @classmethod
    def tearDownClass(cls):
        del cls.model
        cleanup(torch_device, gc_collect=True)

    def _inputs(self, adapter_name=None):
        kwargs = {"adapter_name": adapter_name} if adapter_name else {}
        return self.tokenizer.apply_chat_template(
            self.messages,
            documents=self.documents,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **kwargs,
        ).to(torch_device)

    def test_model_logits_bf16(self):
        """The last positions' logits, with the adapter and without. They agree until the control token."""
        # fmt: off
        EXPECTED_MEANS = {
            "answerability": Expectations({
                ("mps", None): torch.tensor([0.7986, -0.6247, -3.5927, -2.3401, -4.7113]),
                ("cuda", 8): torch.tensor([0.7234, -0.6482, -3.6634, -2.3327, -4.7402]),
            }),
            None: Expectations({
                ("mps", None): torch.tensor([0.7986, -0.6247, 1.1428, 0.6827, -0.9518]),
                ("cuda", 8): torch.tensor([0.7234, -0.6482, 1.1331, 0.7248, -0.9393]),
            }),
        }
        EXPECTED_SLICES = {
            "answerability": Expectations({
                ("mps", None): torch.tensor([-1.3203, 34.5000, 4.5312, 4.3125, 3.1719, 1.1406, 18.3750, 6.5000, 7.0000, 4.4375, 6.0312, 4.6250, 7.0625, -5.7500, 2.1875]),
                ("cuda", 8): torch.tensor([-1.0312, 34.7500, 4.7188, 4.4375, 3.2500, 1.2969, 18.6250, 6.6562, 7.1562, 4.5938, 6.2188, 4.7188, 7.3125, -5.5000, 2.3438]),
            }),
            None: Expectations({
                ("mps", None): torch.tensor([9.0625, 24.0000, 18.0000, 17.7500, 15.6250, 13.3125, 20.0000, 21.3750, 12.8750, 20.8750, 15.6250, 11.8750, 21.7500, 13.8750, 16.7500]),
                ("cuda", 8): torch.tensor([8.9375, 23.8750, 18.0000, 17.7500, 15.6250, 13.3125, 19.7500, 21.2500, 12.7500, 20.8750, 15.5000, 11.8750, 21.5000, 13.8125, 16.6250]),
            }),
        }
        # fmt: on
        for adapter_name in ("answerability", None):
            with self.subTest(adapter_name=adapter_name), torch.no_grad():
                logits = self.model(**self._inputs(adapter_name)).logits.float()
                torch.testing.assert_close(
                    logits[0, -5:].mean(-1),
                    EXPECTED_MEANS[adapter_name].get_expectation().to(torch_device),
                    rtol=1e-2,
                    atol=1e-2,
                )
                torch.testing.assert_close(
                    logits[0, -1, :15],
                    EXPECTED_SLICES[adapter_name].get_expectation().to(torch_device),
                    rtol=1e-2,
                    atol=1e-2,
                )

    def test_model_generation(self):
        """The adapter answers in its own format, and the same prompt without it gets the base model's answer."""
        EXPECTED_TEXTS = {
            "answerability": '"answerable"',
            None: "The Eiffel Tower was completed in 1889.",
        }
        for adapter_name in ("answerability", None):
            with self.subTest(adapter_name=adapter_name):
                inputs = self._inputs(adapter_name)
                output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
                text = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
                self.assertEqual(text, EXPECTED_TEXTS[adapter_name])
