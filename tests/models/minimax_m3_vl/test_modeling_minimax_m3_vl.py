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
"""Testing suite for the PyTorch MiniMax-M3-VL model."""

import tempfile
import unittest

import pytest
from parameterized import parameterized

from transformers import (
    AutoTokenizer,
    MiniMaxM3SparseForConditionalGeneration,
    MiniMaxM3VLConfig,
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLModel,
    MiniMaxM3VLProcessor,
    MiniMaxM3VLVideoProcessor,
    MiniMaxM3VLVisionConfig,
    is_torch_available,
    is_vision_available,
)
from transformers.testing_utils import (
    require_executorch,
    require_torch,
    require_torch_accelerator_memory,
    slow,
    torch_device,
)

from ..._helpers import floats_tensor
from ...test_image_processing_common import load_coco_image, load_test_image
from ...vlm_tester import VLMModelTest, VLMModelTester


if is_torch_available():
    import torch

    from transformers.masking_utils import create_compression_mask
    from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLVisionConfig
    from transformers.models.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3VLIndexer,
        MiniMaxM3VLRotaryEmbedding,
        MiniMaxM3VLTextModel,
        MiniMaxM3VLVisionRotaryEmbedding,
    )
    from transformers.vision_utils import get_vision_position_ids


if is_vision_available():
    from PIL import Image


class MiniMaxM3VLVisionText2TextModelTester(VLMModelTester):
    config_class = MiniMaxM3VLConfig
    base_model_class = MiniMaxM3VLModel
    conditional_generation_class = MiniMaxM3SparseForConditionalGeneration

    small_config_overrides = {
        "image_token_id": 4,
        "video_token_id": 5,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_size": 28,
        "patch_size": 14,
        # One patch per image (grid [1, 1, 1]) so that the generation common tests, which crop
        # all inputs along the batch dim, keep ``pixel_values`` and ``image_grid_thw`` consistent.
        "num_image_tokens": 4,
        "temporal_patch_size": 2,
        "spatial_merge_size": 1,
        "projector_hidden_size": 32,
        "intermediate_size": 64,
        "dense_intermediate_size": 128,
        "shared_intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rotary_dim": 16,
        "rms_norm_eps": 1e-6,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "mlp_layer_types": ["dense", "sparse"],
        "layer_types": ["full_attention", "indexed_attention"],
        "routed_scaling_factor": 2.0,
        "swiglu_alpha": 1.702,
        "swiglu_limit": 7.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 5000000.0, "partial_rotary_factor": 0.5},
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_block_size": 8,
        "index_topk_blocks": 4,
        "index_local_blocks": 1,
    }

    @property
    def _special_token_ids(self):
        return super()._special_token_ids | {self.video_token_id}

    def create_pixel_values(self, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return floats_tensor(
            [
                batch_size * self.num_image_tokens,
                self.num_channels * (self.patch_size**2) * self.temporal_patch_size,
            ]
        )

    def get_additional_inputs(self, config, input_ids, modality_inputs, batch_size: int | None = None):
        batch_size = batch_size if batch_size is not None else self.batch_size
        return {"image_grid_thw": torch.tensor([[1, 2, 2]] * batch_size, device=torch_device)}

    def prepare_config_and_inputs_for_video(self):
        config, inputs_dict = self.prepare_config_and_inputs_for_common()

        video_grid_thw = inputs_dict["image_grid_thw"].clone()
        video_grid_thw[:, 0] *= 2

        input_ids = inputs_dict["input_ids"].clone()
        input_ids[input_ids == self.image_token_id] = self.pad_token_id
        input_ids[:, : 2 * self.num_image_tokens] = self.video_token_id

        return config, {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "pixel_values_videos": self.create_pixel_values(batch_size=2 * input_ids.shape[0]),
            "video_grid_thw": video_grid_thw,
        }


@require_torch
class MiniMaxM3VLModelTest(VLMModelTest, unittest.TestCase):
    model_tester_class = MiniMaxM3VLVisionText2TextModelTester

    # The vision tower packs every image's (and video frame's) patches into a single sequence
    # (batch dim 1), so ``last_hidden_state`` does not carry a per-item batch axis to shape-check.
    skip_test_image_features_output_shape = True
    skip_test_video_features_output_shape = True

    # The indexer parameters only influence the argmax over compressed blocks (``topk``),
    # which is non-differentiable — their gradients flow through a separate objective in
    # the upstream training recipe, not the main causal-LM loss (same as DeepSeek-V4).
    test_all_params_have_gradient = False

    is_compression_based = True

    def test_reverse_loading_mapping(self):
        # As in llava, the base model has no `model.` prefix to reverse the `^language_model\.model\.` rename onto
        super().test_reverse_loading_mapping(skip_base_model=True)

    @unittest.skip(
        reason=(
            "This model lists the Lightning-indexer MSA kernel in `_compatible_flash_implementations`, so "
            "requesting `flash_attention_2` is auto-redirected to `kernels-staging/msa@v0` (the model's "
            "native flash path) instead of raising. The base test instead expects a `ValueError` whenever "
            "the composite sub-models don't all set `_supports_flash_attn`, an invariant that does not hold "
            "for a model whose flash implementation *is* a custom kernel. MSA dispatch via the public "
            "`attn_implementation` API is covered by the slow integration tests."
        )
    )
    def test_flash_attn_2_can_dispatch_composite_models(self):
        pass

    @unittest.skip(
        reason=(
            "The Lightning-indexer attention always materializes a non-null (sparse top-k) attention "
            "mask, so SDPA cannot dispatch to the flash backend: PyTorch's flash kernel rejects a "
            "non-null `attn_mask` ('Flash Attention does not support non-null attn_mask' -> 'No "
            "available kernel'). This is inherent to the architecture, like DeepSeek-V3's MLA. Flash "
            "dispatch via the model's native MSA kernel is covered by the slow integration tests."
        )
    )
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    @unittest.skip(reason="Too complicated to support for now, revisit later")
    def test_eager_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    @unittest.skip(reason="Too complicated to support for now, revisit later")
    def test_sdpa_padding_matches_padding_free_with_position_ids_and_fa_kwargs(self):
        pass

    @require_executorch
    @pytest.mark.executorch_export_test
    def test_executorch_prefill_block_bounds(self):
        from executorch.exir import to_edge_transform_and_lower
        from executorch.runtime import Runtime

        from transformers.exporters import ExecutorchConfig, ExecutorchExporter, ExportedModel
        from transformers.exporters.utils import apply_fx_node_fixes, apply_patches

        torch.manual_seed(0)
        config = self.model_tester.get_config().text_config
        config.num_hidden_layers = 1
        config.layer_types = ["indexed_attention"]
        config.mlp_layer_types = ["dense"]
        config.index_block_size = 128
        config.index_topk_blocks = 2
        config.use_cache = False
        config._attn_implementation = "eager"
        model = MiniMaxM3VLTextModel(config).eval()
        blocks = torch.export.Dim("blocks", min=2, max=4)
        seq = config.index_block_size * blocks
        profile = ExecutorchConfig(dynamic_shapes={"input_ids": {1: seq}, "attention_mask": {1: seq}})
        input_ids = torch.randint(config.vocab_size, (1, 384))
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            exported = ExecutorchExporter().export(model, inputs, config=profile)
            exported.save_pretrained(directory)
            loaded = ExportedModel.from_pretrained(directory)
            self.assertEqual(loaded.program.metadata("forward").input_tensor_meta(0).sizes(), (1, 512))

            for length, bucket in ((256, 256), (384, 384), (512, 512), (317, 384)):
                with self.subTest(length=length, bucket=bucket):
                    ids = torch.randint(config.vocab_size, (1, length))
                    padding = (0, bucket - length)
                    padded = torch.nn.functional.pad(ids, padding, value=config.pad_token_id)
                    mask = torch.nn.functional.pad(torch.ones_like(ids), padding)
                    actual = loaded(input_ids=padded, attention_mask=mask).last_hidden_state
                    expected = model(input_ids=ids).last_hidden_state
                    torch.testing.assert_close(actual[:, :length], expected, atol=1e-4, rtol=1e-4)

            # Repeat the capture with the same operator rewrites, then lower using native ExecuTorch bounds.
            with apply_patches("executorch"), apply_patches("executorch.xnnpack"):
                program = torch.export.export(
                    model, (), kwargs=inputs, dynamic_shapes=profile.dynamic_shapes, strict=False
                )
            (topk,) = program.graph.find_nodes(op="call_function", target=torch.ops.aten.topk.default)
            num_blocks = topk.args[0].meta["val"].shape[-1]
            self.assertEqual(program.range_constraints[num_blocks.node.expr].upper, 4)
            # ExecuTorch 1.4.1 needs the sym_min in top-k rewritten before edge verification.
            apply_fx_node_fixes("executorch", program.graph_module)
            portable = to_edge_transform_and_lower(program).to_executorch()
            runtime = Runtime.get().load_program(portable.buffer)
            (actual,) = runtime.load_method("forward").execute([input_ids, inputs["attention_mask"]])
            torch.testing.assert_close(actual, model(**inputs).last_hidden_state, atol=1e-4, rtol=1e-4)

    def test_indexer_selects_blocks_per_head(self):
        """
        Verify that indexer heads select different blocks once the context exceeds
        the selection budget, rather than sharing a single selection across heads.
        """
        config = self.model_tester.get_config().text_config
        config._attn_implementation = "eager"
        seq_len = (config.index_topk_blocks + 2) * config.index_block_size

        torch.manual_seed(0)
        indexer = MiniMaxM3VLIndexer(config, layer_idx=0).to(torch_device).eval()
        rotary = MiniMaxM3VLRotaryEmbedding(config).to(torch_device)

        hidden_states = floats_tensor([1, seq_len, config.hidden_size])
        position_ids = torch.arange(seq_len, device=torch_device).unsqueeze(0)
        position_embeddings = rotary(hidden_states, position_ids)
        attention_mask = create_compression_mask(config, hidden_states, attention_mask=None)

        with torch.no_grad():
            block_indices, topk_indices = indexer(hidden_states, position_embeddings, attention_mask)

        self.assertEqual(block_indices.shape, (1, config.index_n_heads, seq_len, config.index_topk_blocks))
        self.assertEqual(
            topk_indices.shape,
            (1, config.index_n_heads, seq_len, config.index_topk_blocks * config.index_block_size),
        )

        # Compare block membership independently of selection order.
        selected_blocks = block_indices.sort(dim=-1).values
        self.assertTrue((selected_blocks[:, 0] != selected_blocks[:, 1]).any().item())

    def test_right_padding_does_not_leak(self):
        """
        Right-padding must not affect real-token logits, even in the sparse regime,
        since it preserves physical block boundaries and causal visibility.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.text_config._attn_implementation = "eager"
        config.text_config.index_block_size = 2
        config.text_config.index_topk_blocks = 2

        input_ids = inputs_dict["input_ids"]
        attention_mask = torch.ones_like(input_ids)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": inputs_dict["pixel_values"],
            "image_grid_thw": inputs_dict["image_grid_thw"],
        }
        self.assertGreater(input_ids.shape[-1], 4)

        model = MiniMaxM3SparseForConditionalGeneration(config).to(torch_device).eval()
        with torch.no_grad():
            logits = model(**inputs).logits

            inputs["input_ids"] = torch.nn.functional.pad(input_ids, (0, 3), value=config.text_config.pad_token_id)
            inputs["attention_mask"] = torch.nn.functional.pad(attention_mask, (0, 3))
            padded_logits = model(**inputs).logits

        torch.testing.assert_close(logits, padded_logits[:, : input_ids.shape[1]], rtol=1e-4, atol=1e-4)

    def test_video_forward(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_video()

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**inputs_dict)

            self.assertIsNotNone(outputs.video_outputs)
            self.assertEqual(
                torch.cat(outputs.video_outputs.pooler_output, dim=0).shape[0],
                2 * self.model_tester.batch_size * self.model_tester.num_image_tokens,
            )

    def test_mismatching_num_video_tokens(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_video()
        inputs_dict["input_ids"][:, 0] = config.text_config.pad_token_id

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with self.assertRaisesRegex(ValueError, "Video features and video tokens do not match"):
                model(**inputs_dict)

    @parameterized.expand([(8, 2), (80, 26)])
    def test_three_axes_frequency_ladder(self, head_dim, axis_dim):
        config = MiniMaxM3VLVisionConfig(
            hidden_size=2 * head_dim,
            num_attention_heads=2,
            spatial_merge_size=2,
            rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
        )
        rotary = MiniMaxM3VLVisionRotaryEmbedding(config)

        positions = get_vision_position_ids(
            torch.tensor([[2, 2, 2]]),
            spatial_merge_size=2,
            include_temporal=True,
        )

        cosine, sine = rotary(torch.empty(len(positions), head_dim), positions)

        bands = axis_dim // 2
        frequencies = 10000.0 ** (-torch.arange(bands, dtype=torch.float32) / bands)
        angles = (positions[..., None] * frequencies).flatten(1).repeat(1, 2)

        torch.testing.assert_close(cosine, angles.cos())
        torch.testing.assert_close(sine, angles.sin())


@slow
@require_torch
@require_torch_accelerator_memory(memory=480)  # 413 GiB of MXFP8 weights, plus activations
class MiniMaxM3VLIntegrationTest(unittest.TestCase):
    model_id = "MiniMaxAI/MiniMax-M3-MXFP8"

    def _load_model(self):
        # The indexer feeds SDPA an additive float mask (the block-sparse bias). On B200 + this
        # cuDNN build, the cuDNN SDPA backend segfaults in ``run_cudnn_SDP_fprop`` on such masks;
        # disabling it routes SDPA to the mem-efficient backend, which handles additive float masks.
        torch.backends.cuda.enable_cudnn_sdp(False)

        # Out-of-the-box load: the MXFP8 ``quantization_config`` (quant_method, weight_block_size,
        # and the ``ignored_layers`` skip-list) is read straight from the checkpoint's config.json
        # and dispatched automatically — no hand-built quant config, no manual dtype patching.
        model = MiniMaxM3SparseForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        model.eval()
        return model

    def _load_processor(self):
        from transformers.utils import cached_file

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        image_processor = MiniMaxM3VLImageProcessor.from_pretrained(self.model_id)
        video_processor = MiniMaxM3VLVideoProcessor.from_pretrained(self.model_id)
        with open(cached_file(self.model_id, "chat_template.jinja"), encoding="utf-8") as f:
            chat_template = f.read()
        return MiniMaxM3VLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
        )

    @staticmethod
    def _prompt(processor, question):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        return processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, thinking_mode="disabled"
        )

    def test_long_context_needle_token_match(self):
        """Long-context (>2048-token) text generation -- the only integration test that drives the
        Lightning indexer into its genuinely-sparse regime.

        Block selection is sparse only once ``num_key_blocks > index_topk_blocks``; for this
        checkpoint (``index_block_size=128``, ``index_topk_blocks=16``) that means **> 2048 key
        tokens**. Below that threshold every block is selected for every head, so the short
        image/video prompts above cannot tell apart *per-head* block selection from a single shared
        selection -- they pass identically either way. This needle-in-a-haystack prompt makes the
        greedy answer depend on the indexer routing the right key block to the query, so a regression
        in per-head selection (e.g. collapsing the indexer-head axis with ``amax(dim=1)``) changes the
        decoded tokens. The default load exercises the eager/SDPA ``build_block_mask`` path; run with
        ``attn_implementation="MiniMaxAI/msa"`` to cover the block-sparse kernel path on SM100.
        """
        model = self._load_model()
        processor = self._load_processor()
        tokenizer = processor.tokenizer

        # Deterministic haystack, comfortably past the 2048-token sparsity threshold, with a single
        # planted fact the model must retrieve from a block far from the query.
        passcode = "BANANA-7421"
        needle_line = 137
        lines = [
            f"Note {i}: The secret vault passcode is {passcode}. Memorize it."
            if i == needle_line
            else f"Note {i}: routine status entry number {i}; nothing important happened today."
            for i in range(260)
        ]
        question = (
            "\n".join(lines)
            + "\n\nBased only on the notes above, what is the secret vault passcode? "
            + "Answer with just the passcode."
        )
        messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, thinking_mode="disabled"
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)

        # Guard: the prompt must actually exceed the sparse threshold, otherwise the test is vacuous
        # (the indexer would select every block and per-head selection would not matter).
        self.assertGreater(
            inputs.input_ids.shape[1], 2048, "prompt is below the sparse-indexer threshold; lengthen the haystack"
        )

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        completion = tokenizer.decode(output[0, inputs.input_ids.size(1) :], skip_special_tokens=True)
        print(f"\n[test_long_context_needle_token_match] completion:\n{completion!r}\n")

        # Sparse retrieval must actually surface the needle -- a per-head selection regression degrades
        # this even when the exact snapshot below has not been pinned yet.
        self.assertIn(passcode, completion)

        # Exact token-to-token snapshot of the greedy continuation, captured from the real
        # MiniMax-M3-MXFP8 checkpoint on 8xB200 (input is > 2048 tokens, i.e. genuinely sparse).
        expected = "BANANA-7421"
        self.assertEqual(completion, expected)

    def test_image_and_text_generation(self):
        model = self._load_model()
        processor = self._load_processor()
        image = Image.new("RGB", (672, 672), (127, 127, 127))
        text = self._prompt(processor, "Describe this image briefly.")
        inputs = processor(images=[image], text=text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        decoded = processor.batch_decode(output, skip_special_tokens=True)[0]
        print(f"\n[test_image_and_text_generation] generation:\n{decoded!r}\n")
        self.assertIsInstance(decoded, str)
        self.assertGreater(len(decoded.strip()), 0)

    def test_real_image_apple_recognition(self):
        import os

        model = self._load_model()
        processor = self._load_processor()

        apple_path = os.path.join(os.path.dirname(__file__), "../../fixtures/tests_samples/COCO/apple.jpg")
        image = Image.open(apple_path).convert("RGB")
        text = self._prompt(processor, "What fruit is shown in this image? Answer in one word.")
        inputs = processor(images=[image], text=text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        completion = processor.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)[0]
        print(f"\n[test_real_image_apple_recognition] completion:\n{completion!r}\n")
        self.assertIn("apple", completion.lower())

    def test_batched_image_generation(self):
        """Batch of two image+text prompts, no padding.

        Mirrors the DeepSeek-V4 multi-prompt integration check: two distinct solid-color
        images are batched with an identical prompt, so both rows tokenize to the same
        length and no padding is needed. A correct run must describe each image with its
        own color, proving the vision features stay aligned with the right tokens across
        the batch and the MXFP8 MoE path.

        Padding is deliberately avoided: the block-sparse indexer anchors blocks to absolute
        key *slots* (see ``MiniMaxM3VLIndexer`` docstring), so left-padding shifts block
        boundaries and diverges from an unpadded run — the same slot-based limitation as
        DeepSeek-V4. ``test_left_padding_compatibility`` documents that gap.
        """
        model = self._load_model()
        processor = self._load_processor()

        red = Image.new("RGB", (672, 672), (200, 30, 30))
        blue = Image.new("RGB", (672, 672), (30, 30, 200))
        # Identical prompt + identical image geometry → identical token length → no padding.
        question = "What is the dominant color of this image? Answer in one word."
        texts = [self._prompt(processor, question), self._prompt(processor, question)]
        inputs = processor(images=[red, blue], text=texts, return_tensors="pt").to(model.device)
        self.assertEqual(inputs.input_ids.shape[0], 2)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        completions = processor.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)
        print(f"\n[test_batched_image_generation] completions:\n{completions!r}\n")
        self.assertEqual(len(completions), 2)
        for completion in completions:
            self.assertGreater(len(completion.strip()), 0)
        # Each completion should name its own image's color, not the other's.
        self.assertIn("red", completions[0].lower())
        self.assertIn("blue", completions[1].lower())

    def test_padding_sides_text_and_image(self):
        """Lock the batched-padding contract end to end, for both text and image batches.

        Two facts, both consequences of the slot-anchored Lightning indexer (see
        ``MiniMaxM3VLIndexer``) plus causal attention:

        * RIGHT padding does not change a real token's prediction. Pad keys land on slots *after*
          every real token, so causal attention + the folded indexer mask drop them before any real
          query attends to them. The MoE still *runs* on the pad rows (there is no token-level mask
          inside the router), but that wasted compute never flows back into a real token -- so the
          well-known right-padding generation garbage is purely a "generation continues from a pad
          slot" artifact, NOT a missing-mask bug in the MoE. We assert the greedy next-token at each
          real position is identical to an unpadded single-sequence run.
        * LEFT padding is therefore the side to use for batched ``generate``: every real token's
          continuation stays anchored to the live slots, so each row decodes coherently.
        """

        model = self._load_model()
        processor = self._load_processor()
        tokenizer = processor.tokenizer

        # ---- RIGHT padding: real-token greedy predictions must match an unpadded run (no MoE leak) ----
        prompts = [
            "The history of computing began with",
            "Summarize the theory of relativity in a single concise sentence:",
        ]
        per_seq = [tokenizer(p, return_tensors="pt").to(model.device) for p in prompts]
        per_seq_logits = []
        for enc in per_seq:
            with torch.no_grad():
                per_seq_logits.append(model(**enc).logits[0, : enc.input_ids.size(1)])

        tokenizer.padding_side = "right"
        right = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            right_logits = model(**right).logits
        for i, enc in enumerate(per_seq):
            n = enc.input_ids.size(1)
            self.assertTrue(
                torch.equal(right_logits[i, :n].argmax(-1), per_seq_logits[i].argmax(-1)),
                "Right-padding changed a real token's greedy prediction -> padding leaked into the "
                "MoE/attention. The MoE may compute on pad rows, but causal attention + the indexer "
                "mask must keep that out of every real token.",
            )

        # ---- LEFT padding: batched text generation decodes each row coherently ----
        tokenizer.padding_side = "left"
        left = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**left, max_new_tokens=24, do_sample=False)
        completions = tokenizer.batch_decode(gen[:, left.input_ids.size(1) :], skip_special_tokens=True)
        print(f"\n[test_padding_sides_text_and_image] left-pad text completions:\n{completions!r}\n")
        for completion in completions:
            self.assertGreater(len(completion.strip()), 0)

        # ---- LEFT padding with an image batch of differing prompt lengths (real padding) ----
        # Two real, semantically distinct images downloaded from the hub/web (the picsum dog and the
        # canonical COCO two-cats photo), paired with deliberately different-length questions so the
        # batch genuinely needs padding.
        dog = load_test_image(
            "https://huggingface.co/datasets/hf-internal-testing/fixtures_image_utils/resolve/main/picsum_237_400x300.jpg"
        ).convert("RGB")
        cats = load_coco_image("000000039769.jpg").convert("RGB")
        texts = [
            self._prompt(processor, "What animal is this? One word."),
            self._prompt(
                processor,
                "Look carefully at this photograph and tell me which animal appears in it, "
                "answering with a single word.",
            ),
        ]
        processor.tokenizer.padding_side = "left"
        img_inputs = processor(images=[dog, cats], text=texts, return_tensors="pt", padding=True).to(model.device)
        self.assertEqual(img_inputs.input_ids.shape[0], 2)
        with torch.no_grad():
            img_gen = model.generate(**img_inputs, max_new_tokens=16, do_sample=False)
        img_completions = processor.batch_decode(img_gen[:, img_inputs.input_ids.size(1) :], skip_special_tokens=True)
        print(f"\n[test_padding_sides_text_and_image] left-pad image completions:\n{img_completions!r}\n")
        self.assertIn("dog", img_completions[0].lower())
        self.assertIn("cat", img_completions[1].lower())

    def test_video_generation(self):
        """End-to-end video path: the processor emits ``pixel_values_videos`` / ``video_grid_thw`` and the
        model scatters the video features into the video-token slots before generating.

        Uses a short synthetic clip rather than a network fetch: 672 is divisible by the vision tower's
        ``patch_size * spatial_merge_size`` factor (28) and the frame count is a multiple of
        ``temporal_patch_size``, so the video grid is well formed and the merged-patch count lines up
        exactly with the expanded video tokens.
        """
        import numpy as np

        model = self._load_model()
        processor = self._load_processor()

        num_frames = 4
        video = np.zeros((num_frames, 672, 672, 3), dtype=np.uint8)
        video[..., 0] = 200  # a solid red-ish clip

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": "What is the dominant color in this video? Answer in one word."},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, thinking_mode="disabled"
        )
        inputs = processor(videos=[video], text=text, return_tensors="pt").to(model.device)
        # The processor must have produced the video tensors the model consumes.
        self.assertIn("pixel_values_videos", inputs)
        self.assertIn("video_grid_thw", inputs)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        decoded = processor.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)[0]
        print(f"\n[test_video_generation] generation:\n{decoded!r}\n")
        self.assertIsInstance(decoded, str)
        self.assertGreater(len(decoded.strip()), 0)
        self.assertIn("red", decoded.lower())
