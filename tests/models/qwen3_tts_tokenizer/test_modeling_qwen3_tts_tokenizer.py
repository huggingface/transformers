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
import copy
import inspect
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from huggingface_hub.errors import StrictDataclassClassValidationError, StrictDataclassFieldValidationError

from transformers import (
    AutoModel,
    Qwen3TTSTokenizerConfig,
    Qwen3TTSTokenizerModel,
    Qwen3TTSTokenizerQuantizerConfig,
    is_torch_available,
)
from transformers.testing_utils import (
    require_torch,
    slow,
    torch_device,
)
from transformers.trainer_utils import set_seed

from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor


class Qwen3TTSTokenizerModelTester:
    """
    Builds a tiny Qwen3TTSTokenizer config and synthetic inputs for unit testing.
    """

    def __init__(
        self,
        parent,
        batch_size=2,
        num_quantizers=4,
        audio_samples=960,
        is_training=False,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.num_quantizers = num_quantizers
        self.audio_samples = audio_samples
        self.is_training = is_training

        self.config_kwargs = {
            "encoder_config": {
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 32,
                "num_filters": 8,
                "kernel_size": 7,
                "residual_kernel_size": 3,
                "last_kernel_size": 3,
                "num_residual_layers": 1,
                "upsampling_ratios": [8, 6],
            },
            "decoder_config": {
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "intermediate_size": 32,
                "codebook_dim": 16,
                "latent_dim": 16,
                "decoder_dim": 32,
                # decoder hop 2 * 6 * 2 * 4 = 96 samples per frame, the encoder's frame size (8 * 6 * downsampling 2)
                "upsample_rates": [2, 6],
                "upsampling_ratios": [2, 4],
            },
            "quantizer_config": {
                "codebook_size": 8,
                "codebook_dim": 8,
                "vector_quantization_hidden_dimension": 8,
                "hidden_size": 16,
                "num_quantizers": num_quantizers,
                "num_semantic_quantizers": 1,
            },
        }
        # read by the common hidden-states/attentions tests, which check the encoder transformer's outputs: it runs
        # at the SEANet rate, before the encoder's downsampling to the codes' frame rate
        encoder_config = self.config_kwargs["encoder_config"]
        self.hidden_size = encoder_config["hidden_size"]
        self.num_hidden_layers = encoder_config["num_hidden_layers"]
        self.num_attention_heads = encoder_config["num_attention_heads"]
        self.seq_length = audio_samples // math.prod(encoder_config["upsampling_ratios"])

    def get_config(self, **overrides):
        config_kwargs = copy.deepcopy(self.config_kwargs)
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(config_kwargs.get(key), dict):
                config_kwargs[key].update(value)
            else:
                config_kwargs[key] = value
        return Qwen3TTSTokenizerConfig(**config_kwargs)

    def prepare_config_and_inputs(self):
        input_values = torch.randn([self.batch_size, 1, self.audio_samples], device=torch_device)
        padding_mask = torch.ones([self.batch_size, self.audio_samples], dtype=torch.bool, device=torch_device)
        config = self.get_config()
        return config, {"input_values": input_values, "padding_mask": padding_mask}

    def prepare_config_and_inputs_for_common(self):
        return self.prepare_config_and_inputs()

    def create_and_check_model_forward(self, config, inputs_dict):
        model = Qwen3TTSTokenizerModel(config=config).to(torch_device).eval()
        result = model(**inputs_dict)
        self.parent.assertEqual(result.audio_values.shape, inputs_dict["padding_mask"].shape)
        # the decoder restores exactly the encoded length, without relying on `forward`'s truncation
        decoded = model.decode(result.audio_codes).audio_values
        self.parent.assertEqual(decoded.shape, inputs_dict["padding_mask"].shape)


@require_torch
class Qwen3TTSTokenizerModelTest(ModelTesterMixin, unittest.TestCase):
    all_model_classes = (Qwen3TTSTokenizerModel,) if is_torch_available() else ()
    _is_composite = True
    test_resize_embeddings = False
    test_torch_exportable = False  # data-dependent guard in codec attention padding

    def setUp(self):
        self.model_tester = Qwen3TTSTokenizerModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Qwen3TTSTokenizerConfig, has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_quantizer_config_rejects_invalid_codebook_counts(self):
        invalid_counts = (
            ({"num_quantizers": 0}, StrictDataclassFieldValidationError),
            ({"num_semantic_quantizers": 0}, StrictDataclassFieldValidationError),
            ({"num_quantizers": 2, "num_semantic_quantizers": 3}, StrictDataclassClassValidationError),
        )
        for kwargs, error in invalid_counts:
            with self.subTest(**kwargs), self.assertRaises(error):
                Qwen3TTSTokenizerQuantizerConfig(**kwargs)

    def test_config_reads_quantizer_from_original_layout(self):
        # The original checkpoint has no `quantizer_config`: its settings sit in `decoder_config`.
        config_dict = self.model_tester.get_config().to_dict()
        del config_dict["quantizer_config"]
        config_dict["encoder_valid_num_quantizers"] = 3
        config_dict["encoder_config"].update(num_quantizers=6, codebook_size=8, codebook_dim=8)
        config_dict["decoder_config"].update(
            num_quantizers=3,
            num_semantic_quantizers=1,
            codebook_size=8,
            semantic_codebook_size=16,
            vector_quantization_hidden_dimension=16,
        )
        config = Qwen3TTSTokenizerConfig.from_dict(config_dict)
        quantizer_config = config.quantizer_config
        self.assertEqual(quantizer_config.num_quantizers, 3)
        self.assertEqual(quantizer_config.num_semantic_quantizers, 1)
        self.assertEqual(quantizer_config.codebook_size, 8)
        # the quantizer maps to the decoder's input width (`codebook_dim`), with codebooks of half that width
        self.assertEqual(quantizer_config.hidden_size, 16)
        self.assertEqual(quantizer_config.codebook_dim, 8)
        self.assertEqual(quantizer_config.vector_quantization_hidden_dimension, 8)

        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            with open(Path(directory) / "config.json", encoding="utf-8") as config_file:
                saved_config = json.load(config_file)
            restored = Qwen3TTSTokenizerConfig.from_pretrained(directory)
        # each setting is saved once, in `quantizer_config`
        self.assertNotIn("encoder_valid_num_quantizers", saved_config)
        self.assertNotIn("num_quantizers", saved_config["encoder_config"])
        self.assertNotIn("num_quantizers", saved_config["decoder_config"])
        self.assertEqual(saved_config["quantizer_config"]["num_quantizers"], 3)
        self.assertEqual(restored.to_dict(), config.to_dict())

        config_dict["encoder_valid_num_quantizers"] = 2
        with self.assertRaises(ValueError):
            Qwen3TTSTokenizerConfig.from_dict(config_dict)

    def test_model_forward(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model_forward(*config_and_inputs)

    def test_component_save_load_preserves_outputs(self):
        _, inputs = self.model_tester.prepare_config_and_inputs()
        config = self.model_tester.get_config(
            encoder_config={
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "intermediate_size": 24,
            },
            decoder_config={"hidden_size": 24, "num_attention_heads": 3, "num_key_value_heads": 1},
        )
        model = Qwen3TTSTokenizerModel(config).to(torch_device).eval()
        with torch.no_grad():
            for module in model.quantizer.modules():
                if hasattr(module, "embed_sum"):
                    module.embed_sum.normal_()
            expected_outputs = model(**inputs)
            embeddings = model.encoder(inputs["input_values"]).latents
            codes = model.quantizer.encode(embeddings)
            quantized = model.quantizer.decode(codes.transpose(0, 1))
        components = ((model.encoder, inputs["input_values"]), (model.decoder, quantized))

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            projected_configs = [type(component.config).from_pretrained(directory) for component, _ in components]
            restored, loading_info = AutoModel.from_pretrained(directory, output_loading_info=True)
            restored = restored.to(torch_device).eval()
            self.assertFalse(loading_info["missing_keys"])
            self.assertFalse(loading_info["unexpected_keys"])
            self.assertFalse(loading_info["mismatched_keys"])
            with torch.no_grad():
                actual_outputs = restored(**inputs)
            torch.testing.assert_close(actual_outputs.audio_codes, expected_outputs.audio_codes)
            torch.testing.assert_close(actual_outputs.audio_values, expected_outputs.audio_values)
            torch.testing.assert_close(actual_outputs.audio_codes_mask, expected_outputs.audio_codes_mask)
            # each half also loads on its own from the full checkpoint
            for component, _ in components:
                _, loading_info = type(component).from_pretrained(directory, output_loading_info=True)
                self.assertFalse(any(loading_info.values()), loading_info)

        for (component, component_input), projected_config in zip(components, projected_configs):
            with self.subTest(component=type(component).__name__), tempfile.TemporaryDirectory() as directory:
                component.save_pretrained(directory)
                restored, loading_info = AutoModel.from_pretrained(directory, output_loading_info=True)
                restored = restored.to(torch_device).eval()
                self.assertFalse(loading_info["missing_keys"])
                self.assertFalse(loading_info["unexpected_keys"])
                self.assertFalse(loading_info["mismatched_keys"])
                projected = AutoModel.from_config(projected_config).to(torch_device).eval()
                projected.load_state_dict(component.state_dict())
                with torch.no_grad():
                    expected = component(component_input)
                    actual = restored(component_input)
                    projected_output = projected(component_input)
                field = "latents" if component is model.encoder else "audio_values"
                expected, actual = getattr(expected, field), getattr(actual, field)
                projected_output = getattr(projected_output, field)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(projected_output, expected)

    def test_chunked_decode_matches_unchunked_decoder(self):
        config = self.model_tester.get_config(decoder_config={"decoder_chunk_size": 4, "decoder_left_context_size": 2})
        model = Qwen3TTSTokenizerModel(config).to(torch_device).eval()
        num_frames = 10
        quantizer_config = config.quantizer_config
        audio_codes = ids_tensor([2, num_frames, quantizer_config.num_quantizers], quantizer_config.codebook_size)
        with torch.no_grad():
            chunked = model.decode(audio_codes).audio_values
            unchunked = model.decoder(model.quantizer.decode(audio_codes.transpose(1, 2))).audio_values
        hop_length = model.decoder.total_upsample
        self.assertEqual(chunked.shape, (2, num_frames * hop_length))
        # The decoder is causal: the first chunk sees exactly the frames of the unchunked pass.
        torch.testing.assert_close(chunked[:, : 4 * hop_length], unchunked[:, : 4 * hop_length])

    def test_semantic_quantizer_save_load_preserves_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            config, inputs = self.model_tester.prepare_config_and_inputs()
            config_dict = config.to_dict()
            config_dict["quantizer_config"]["num_semantic_quantizers"] = 2
            model = Qwen3TTSTokenizerModel(Qwen3TTSTokenizerConfig.from_dict(config_dict))
            model = model.to(torch_device).eval()
            with torch.no_grad():
                for module in model.quantizer.modules():
                    if hasattr(module, "embed_sum"):
                        module.embed_sum.normal_()
                expected = model(**inputs)
            model.save_pretrained(directory)
            with open(Path(directory) / "config.json", encoding="utf-8") as config_file:
                saved_config = json.load(config_file)
            self.assertEqual(saved_config["quantizer_config"]["num_semantic_quantizers"], 2)
            restored, loading_info = AutoModel.from_pretrained(directory, output_loading_info=True)
            self.assertFalse(loading_info["missing_keys"])
            self.assertFalse(loading_info["unexpected_keys"])
            self.assertFalse(loading_info["mismatched_keys"])
            restored = restored.to(torch_device).eval()
            with torch.no_grad():
                actual = restored(**inputs)
            torch.testing.assert_close(actual.audio_codes, expected.audio_codes)
            torch.testing.assert_close(actual.audio_values, expected.audio_values)

    def test_forward_returns_encode_codes_and_truncates_audio(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs()
        inputs_dict["padding_mask"][0, self.model_tester.audio_samples // 2 :] = False
        model = Qwen3TTSTokenizerModel(config).to(torch_device).eval()

        with torch.no_grad():
            outputs = model(**inputs_dict)
            encoded = model.encode(**inputs_dict)

        torch.testing.assert_close(outputs.audio_codes, encoded.audio_codes)
        torch.testing.assert_close(outputs.audio_codes_mask, encoded.audio_codes_mask)
        self.assertLess(outputs.audio_codes_mask[0].sum(), outputs.audio_codes_mask[1].sum())
        self.assertEqual(outputs.audio_values.shape, inputs_dict["padding_mask"].shape)

    def test_decode_latents_matches_codes_and_preserves_code_precedence(self):
        config, inputs = self.model_tester.prepare_config_and_inputs()
        model = Qwen3TTSTokenizerModel(config).to(torch_device).eval()
        with torch.no_grad():
            for module in model.quantizer.modules():
                if hasattr(module, "embed_sum"):
                    module.embed_sum.normal_()
            codes = model.encode(**inputs).audio_codes
            latents = model.quantizer.decode(codes.transpose(1, 2))
            expected = model.decode(codes).audio_values
            actual = model.decode(latents=latents).audio_values
            tuple_output = model.decode(latents=latents, return_dict=False)
            codes_with_latents = model.decode(codes, latents=torch.full_like(latents, float("nan"))).audio_values

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(tuple_output[0], expected)
        torch.testing.assert_close(codes_with_latents, expected)

    def test_decode_requires_codes_or_latents(self):
        model = Qwen3TTSTokenizerModel(self.model_tester.get_config()).to(torch_device).eval()
        with self.assertRaises(ValueError):
            model.decode()

    def test_model_outputs_equivalence(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                tuple_outputs = model(**inputs_dict, return_dict=False)
                dict_outputs = model(**inputs_dict, return_dict=True).to_tuple()

            self.assertEqual(len(tuple_outputs), len(dict_outputs))
            for tuple_output, dict_output in zip(tuple_outputs, dict_outputs):
                torch.testing.assert_close(tuple_output, dict_output)

    def test_batching_equivalence(self):
        super().test_batching_equivalence(atol=5e-4, rtol=1e-3)

    def test_forward_signature(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()

        for model_class in self.all_model_classes:
            signature = inspect.signature(model_class(config).forward)
            arg_names = [*signature.parameters.keys()]
            self.assertListEqual(arg_names[:2], ["input_values", "padding_mask"])

    @unittest.skip(
        reason="`audio_values` is decoded from the discrete codes (nearest-centroid search), so no gradient reaches "
        "the encoder hidden states and attentions"
    )
    def test_retain_grad_hidden_states_attentions(self):
        pass

    @unittest.skip(reason="Qwen3TTSTokenizerModel does not have `inputs_embeds` logic")
    def test_inputs_embeds(self):
        pass

    @unittest.skip(reason="codec model has no token embeddings, so `get_input_embeddings` is not implemented")
    def test_model_get_set_embeddings(self):
        pass


@require_torch
class Qwen3TTSTokenizerIntegrationTest(unittest.TestCase):
    """
    Slow integration tests against the original checkpoint.
    """

    TARGET_SAMPLE_RATE = 24000
    # On CPU (fp32) the pinned slices of the original's audio differ by at most 1.1e-8 from ours.
    FIXTURE_ATOL = 1e-6
    # The fixture slices are the first 2048 samples, nearly silent (|value| <= 3e-3), so the check also looks at the
    # 16 samples around each utterance's peak (|value| up to 0.54).
    # Values from the original implementation decoding the pinned codes (CPU, fp32); ours match them exactly on CPU.
    # The tolerance covers fp32 GPU-vs-CPU convolution differences (order 1e-5 to 1e-4) on the slow GPU CI.
    SIGNAL_ATOL = 1e-4
    EXPECTED_SIGNAL_SLICES = (
        (
            22840,
            [
                -2.02721983e-01, -2.29254067e-01, -2.39507377e-01, -2.46735185e-01, -2.69120455e-01, -2.81310290e-01,
                -2.81871051e-01, -2.96145767e-01, -3.08019698e-01, -2.96562880e-01, -2.83596694e-01, -2.79663831e-01,
                -2.67182767e-01, -2.51574695e-01, -2.39131659e-01, -2.20629632e-01,
            ],
        ),
        (
            17168,
            [
                4.00000960e-02, 1.04245722e-01, 1.68136016e-01, 2.29636028e-01, 2.90903240e-01, 3.48860592e-01,
                4.02620524e-01, 4.52692896e-01, 4.94719863e-01, 5.23209155e-01, 5.35145283e-01, 5.35670757e-01,
                5.32491386e-01, 5.16284287e-01, 4.76919442e-01, 4.28530842e-01,
            ],
        ),
    )  # fmt: skip

    def _check_audio(self, audio_values, expected_slice, sample_index):
        expected_slice = torch.tensor(expected_slice, dtype=torch.float32)
        torch.testing.assert_close(
            audio_values[: expected_slice.shape[-1]], expected_slice, atol=self.FIXTURE_ATOL, rtol=0
        )
        start, signal_slice = self.EXPECTED_SIGNAL_SLICES[sample_index]
        signal_slice = torch.tensor(signal_slice, dtype=torch.float32)
        torch.testing.assert_close(
            audio_values[start : start + signal_slice.shape[-1]], signal_slice, atol=self.SIGNAL_ATOL, rtol=0
        )

    @classmethod
    def setUpClass(cls):
        from transformers.testing_utils import cleanup

        cleanup(torch_device, gc_collect=True)
        cls.checkpoint = "Qwen/Qwen3-TTS-Tokenizer-12Hz"

    def tearDown(self):
        from transformers.testing_utils import cleanup

        cleanup(torch_device, gc_collect=True)

    def _load_fixture(self, name):
        path = Path(__file__).parent.parent.parent / f"fixtures/qwen3_tts_tokenizer/{name}"
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_datasamples(self, num_samples):
        """Decode with soundfile and resample with torchaudio.

        The reproducer loads the same samples the same way, so both sides see bit-identical
        audio: resampling differences between backends would change the codes.
        """
        import io

        import numpy as np
        import soundfile as sf
        import torchaudio
        from datasets import load_dataset

        ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation").sort("id")
        samples = []
        for raw in ds.data.column("audio").to_pylist()[:num_samples]:
            audio_bytes = raw.get("bytes")
            array, sr = (
                sf.read(io.BytesIO(audio_bytes), dtype="float32")
                if audio_bytes
                else sf.read(raw["path"], dtype="float32")
            )
            if array.ndim > 1:
                array = array.mean(axis=1)
            if sr != self.TARGET_SAMPLE_RATE:
                array = torchaudio.functional.resample(torch.from_numpy(array), sr, self.TARGET_SAMPLE_RATE).numpy()
            samples.append(np.array(array, dtype=np.float32))
        return samples

    @slow
    def test_single(self):
        """
        Ground truth generated from the original Qwen3-TTS tokenizer.

        reproducer: https://gist.github.com/ShahVandit/cab13f3b7232c52b4ff93cce592950c4#file-reproducer_qwen3_tts_multicodebook_tokenizer-py
        """
        set_seed(42)
        expected = self._load_fixture("expected_results_single.json")

        model = Qwen3TTSTokenizerModel.from_pretrained(
            self.checkpoint, dtype=torch.float32, device_map=torch_device
        ).eval()

        samples = self._load_datasamples(1)
        input_values = torch.tensor(samples[0])[None, None].to(model.device)
        padding_mask = torch.ones(1, input_values.shape[-1], dtype=torch.bool, device=model.device)

        with torch.no_grad():
            encoded = model.encode(input_values, padding_mask=padding_mask)
            codes = encoded.audio_codes[0]  # [time, num_quantizers]

        torch.testing.assert_close(
            codes.cpu().long(),
            torch.tensor(expected["audio_codes"][0], dtype=torch.long),
        )

        with torch.no_grad():
            decoded = model.decode(codes.unsqueeze(0))

        self._check_audio(decoded.audio_values[0].cpu().float(), expected["audio_values_slice"][0], 0)

    @slow
    def test_batch(self):
        """
        Ground truth generated from the original Qwen3-TTS tokenizer.

        reproducer: https://gist.github.com/ShahVandit/cab13f3b7232c52b4ff93cce592950c4#file-reproducer_qwen3_tts_multicodebook_tokenizer-py
        """
        import numpy as np

        set_seed(42)
        expected = self._load_fixture("expected_results_batch.json")

        model = Qwen3TTSTokenizerModel.from_pretrained(
            self.checkpoint, dtype=torch.float32, device_map=torch_device
        ).eval()

        samples = self._load_datasamples(2)
        max_len = max(len(sample) for sample in samples)
        input_values = (
            torch.stack([torch.tensor(np.pad(sample, (0, max_len - len(sample)))) for sample in samples])
            .unsqueeze(1)
            .to(model.device)
        )
        padding_mask = torch.stack(
            [
                torch.tensor(np.concatenate([np.ones(len(sample)), np.zeros(max_len - len(sample))]).astype(bool))
                for sample in samples
            ]
        ).to(model.device)

        with torch.no_grad():
            encoded = model.encode(input_values, padding_mask=padding_mask)
        codes_list = [codes[mask.bool()] for codes, mask in zip(encoded.audio_codes, encoded.audio_codes_mask)]

        for i, exp_codes in enumerate(expected["audio_codes"]):
            torch.testing.assert_close(
                codes_list[i].cpu().long(),
                torch.tensor(exp_codes, dtype=torch.long),
            )

        for i, (codes, exp_slice) in enumerate(zip(codes_list, expected["audio_values_slice"])):
            with torch.no_grad():
                decoded = model.decode(codes.unsqueeze(0))
            self._check_audio(decoded.audio_values[0].cpu().float(), exp_slice, i)
