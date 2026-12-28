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

import json
import math
import tempfile
import unittest
from pathlib import Path

from huggingface_hub.errors import StrictDataclassClassValidationError

from transformers import AutoFeatureExtractor, ZacConfig, ZacDecoderConfig, ZacEncoderConfig
from transformers.testing_utils import require_torch, require_torch_accelerator, require_torchaudio, slow, torch_device
from transformers.utils import is_datasets_available, is_torch_available, is_torchaudio_available

from ..._helpers import floats_tensor, ids_tensor
from ...test_configuration_common import ConfigTester
from ...test_memory_cleanup_mixin import MemoryCleanupMixin
from ...test_modeling_common import ModelTesterMixin
from ...unittest_compat import UnittestCompatMixin


if is_torch_available():
    import torch

    from transformers import AutoModel, ZacModel

if is_torchaudio_available():
    import torchaudio

if is_datasets_available():
    from datasets import Audio, load_dataset


FIXTURES_PATH = Path(__file__).parent.parent.parent / "fixtures/zac/expected_results.json"


class ZacModelTester:
    def __init__(self, parent, batch_size=2, num_frames=8, chunk_length=4, chunk_stride=2, is_training=False):
        self.parent = parent
        self.batch_size = batch_size
        self.is_training = is_training
        # 60 Hz frames of 368 samples; the model runs at twice the sampling rate: small resampler kernels
        self.sampling_rate = 22080
        self.frame_rate = 60
        self.num_frames = num_frames
        self.chunk_length = chunk_length
        self.chunk_stride = chunk_stride
        self.num_chunks = 1 + (num_frames - chunk_length) // chunk_stride
        # teacher features of one chunk: 4 * 368 samples -> 1067 at 16 kHz -> 5 fbank frames -> 3 stacked frames
        self.num_feature_frames = 3

    def get_config(self):
        return ZacConfig(
            sampling_rate=self.sampling_rate,
            frame_rate=self.frame_rate,
            latent_size=32,
            semantic_hidden_size=16,
            semantic_head_intermediate_size=32,
            semantic_head_num_layers=1,
            codebook_size=16,
            encoder_config={
                "subsampling_conv_channels": 4,
                "downsampling_ratios": [2, 4],
                "patch_sizes": [23, 4],
                "hidden_sizes": [32, 32],
                "depths": [1, 1],
                "sliding_windows": [8, 8],
                "latent_size": 32,
                "head_dim": 16,
                "mlp_ratio": 2,
                "semantic_hidden_size": 16,
                "semantic_adapter_intermediate_size": 32,
                "semantic_adapter_num_layers": 1,
                "chunk_length": self.chunk_length,
                "chunk_stride": self.chunk_stride,
                "semantic_chunk_length": self.num_feature_frames,
                "sampling_rate": self.sampling_rate,
                "frame_rate": self.frame_rate,
                "semantic_model_config": {
                    "model_type": "wav2vec2-bert",
                    "hidden_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "intermediate_size": 64,
                    "feature_projection_input_dim": 160,
                    # train-mode SpecAugment needs more frames than the tiny clip has (mask_length 10)
                    "mask_time_prob": 0.0,
                },
            },
            decoder_config={
                "latent_size": 32,
                "upsampling_ratios": [2],
                "hidden_sizes": [32, 32],
                "depths": [1, 1],
                "sliding_windows": [8, 8],
                "head_dim": 16,
                "mlp_ratio": 2,
                "head_num_layers": 1,
                "head_intermediate_size": 64,
                "istft_hop_length": 368,
                "istft_n_ffts": [736, 1104],
                "sampling_rate": self.sampling_rate,
                "frame_rate": self.frame_rate,
            },
        )

    def prepare_config_and_inputs(self):
        config = self.get_config()
        input_values = floats_tensor([self.batch_size, self.num_frames * config.hop_length], scale=0.5)
        input_features = floats_tensor([self.batch_size, self.num_chunks * self.num_feature_frames, 160], scale=1.0)
        return config, {"input_values": input_values, "input_features": input_features}

    def prepare_config_and_inputs_for_common(self):
        return self.prepare_config_and_inputs()

    def create_and_check_model_forward(self, config, inputs_dict):
        model = ZacModel(config=config).to(torch_device).eval()

        result = model(**inputs_dict)

        self.parent.assertEqual(result.audio_values.shape, inputs_dict["input_values"].shape)
        self.parent.assertEqual(result.audio_codes.shape, (self.batch_size, config.num_codebooks, self.num_frames))
        self.parent.assertTrue(bool((result.audio_codes < config.codebook_size).all()))


@require_torch
class ZacModelTest(ModelTesterMixin, UnittestCompatMixin):
    all_model_classes = (ZacModel,) if is_torch_available() else ()
    test_resize_embeddings = False
    additional_model_inputs = ["input_features"]

    def setUp(self):
        self.model_tester = ZacModelTester(self)
        self.config_tester = ConfigTester(self, config_class=ZacConfig, common_properties=[], has_text_modality=False)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model_forward(self):
        self.model_tester.create_and_check_model_forward(*self.model_tester.prepare_config_and_inputs())

    @staticmethod
    def _prepare_config_headdim(config, requested_dim):
        # The common helper reads `hidden_size` / `num_attention_heads` on the global config, where the per-layer
        # configs of the stages keep them off. The tiny config's heads are already wide enough.
        if min(config.encoder_config.head_dim, config.decoder_config.head_dim) < requested_dim:
            raise ValueError(f"Set `head_dim` to at least {requested_dim} in `ZacModelTester.get_config`.")
        return config

    @unittest.skip(reason="no token embeddings")
    def test_model_get_set_embeddings(self):
        pass

    @unittest.skip(reason="discrete codes: no gradient from `audio_values` to encoder states")
    def test_retain_grad_hidden_states_attentions(self):
        pass

    @unittest.skip(reason="Wav2Vec2-BERT teacher: dense relative position bias, no flash")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_attention_outputs(self):
        """
        Encoder: one attention per layer, per chunk. Decoder: one per layer, at each stage's frame rate.
        Common test reads `num_attention_heads` / `seq_length`: per-stage heads, chunked encoder.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        encoder_config, decoder_config = config.encoder_config, config.decoder_config
        model = ZacModel._from_config(config, attn_implementation="eager").to(torch_device).eval()
        batch_size, num_frames = self.model_tester.batch_size, self.model_tester.num_frames
        audio_codes = ids_tensor([batch_size, config.num_codebooks, num_frames], config.codebook_size)

        with torch.no_grad():
            encoder_attentions = model(**inputs_dict, output_attentions=True).attentions
            decoder_attentions = model.decode(audio_codes, output_attentions=True).attentions

        num_rows = batch_size * self.model_tester.num_chunks
        chunk_frames = self.model_tester.chunk_length * math.prod(encoder_config.patch_sizes[1:])
        num_heads = encoder_config.hidden_sizes[0] // encoder_config.head_dim
        self.assertEqual(len(encoder_attentions), sum(encoder_config.depths))
        self.assertListEqual(list(encoder_attentions[0].shape), [num_rows, num_heads, chunk_frames, chunk_frames])
        self.assertEqual(len(decoder_attentions), sum(decoder_config.depths))
        num_heads = decoder_config.hidden_sizes[0] // decoder_config.head_dim
        self.assertListEqual(list(decoder_attentions[0].shape), [batch_size, num_heads, num_frames, num_frames])
        num_frames *= math.prod(decoder_config.upsampling_ratios)
        num_heads = decoder_config.hidden_sizes[-1] // decoder_config.head_dim
        self.assertListEqual(list(decoder_attentions[-1].shape), [batch_size, num_heads, num_frames, num_frames])

    def test_hidden_states_output(self):
        """
        Encoder and decoder stages record each layer's output plus the first input.
        Common test reads `num_hidden_layers` / `hidden_size`: per-stage configs.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        encoder_config, decoder_config = config.encoder_config, config.decoder_config
        model = ZacModel(config).to(torch_device).eval()
        batch_size, num_frames = self.model_tester.batch_size, self.model_tester.num_frames
        audio_codes = ids_tensor([batch_size, config.num_codebooks, num_frames], config.codebook_size)

        with torch.no_grad():
            encoder_hidden_states = model(**inputs_dict, output_hidden_states=True).hidden_states
            decoder_hidden_states = model.decode(audio_codes, output_hidden_states=True).hidden_states

        self.assertEqual(len(encoder_hidden_states), sum(encoder_config.depths) + 1)
        self.assertEqual(encoder_hidden_states[-1].shape[-1], encoder_config.hidden_sizes[-1])
        self.assertEqual(len(decoder_hidden_states), sum(decoder_config.depths) + 1)
        self.assertListEqual(
            list(decoder_hidden_states[0].shape), [batch_size, num_frames, decoder_config.hidden_sizes[0]]
        )
        num_frames *= math.prod(decoder_config.upsampling_ratios)
        self.assertListEqual(
            list(decoder_hidden_states[-1].shape), [batch_size, num_frames, decoder_config.hidden_sizes[-1]]
        )

    def test_chunks_match_single_pass(self):
        """
        Codes of the first chunk == codes of a one-chunk clip.
        Common tests never check the chunk stitching (first chunk has no left context).
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs()
        model = ZacModel(config=config).to(torch_device).eval()
        input_values, input_features = inputs_dict["input_values"][:1], inputs_dict["input_features"][:1]
        chunk_length = self.model_tester.chunk_length

        with torch.no_grad():
            codes = model.encode(input_values, input_features).audio_codes
            short_codes = model.encode(
                input_values[:, : chunk_length * config.hop_length],
                input_features[:, : self.model_tester.num_feature_frames],
            ).audio_codes

        self.assertEqual(codes.shape[-1], self.model_tester.num_frames)
        torch.testing.assert_close(codes[..., :chunk_length], short_codes)

    def test_encode_with_padding_mask(self):
        """
        `padding_mask` -> `audio_codes_mask`, codes zero past each clip's last frame; partial chunk raises.
        Common tests never pass `padding_mask`.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ZacModel(config).to(torch_device).eval()
        lengths = torch.tensor([6 * config.hop_length - 100, 3 * config.hop_length], device=torch_device)
        padding_mask = (
            torch.arange(inputs_dict["input_values"].shape[-1], device=torch_device) < lengths[:, None]
        ).long()

        with torch.no_grad():
            outputs = model.encode(**inputs_dict, padding_mask=padding_mask)
            expected = model.encode(**inputs_dict).audio_codes

        self.assertEqual(outputs.audio_codes_mask.tolist(), [[1] * 6 + [0] * 2, [1] * 3 + [0] * 5])
        self.assertEqual(outputs.audio_codes.tolist(), (expected * outputs.audio_codes_mask[:, None]).tolist())
        with self.assertRaisesRegex(ValueError, "whole chunks"):
            model.encode(inputs_dict["input_values"][:, :-1], inputs_dict["input_features"])

    def test_decode_with_audio_codes_mask(self):
        """
        Padded row decoded with `audio_codes_mask` == same row decoded alone; zeros past it.
        Common tests never pad; the iSTFT, mixer and resampler must not see padded frames.
        """
        config = self.model_tester.get_config()
        model = ZacModel(config).to(torch_device).eval()
        codes = ids_tensor([2, config.num_codebooks, 8], config.codebook_size)
        audio_codes_mask = torch.tensor([[1] * 8, [1] * 4 + [0] * 4], device=torch_device)
        valid = 4 * config.hop_length

        with torch.no_grad():
            outputs = model.decode(codes, audio_codes_mask=audio_codes_mask)
            short = model.decode(codes[1:, :, :4]).audio_values

        self.assertEqual(outputs.audio_values_mask.sum(-1).tolist(), [8 * config.hop_length, valid])
        torch.testing.assert_close(outputs.audio_values[1:, :valid], short)
        self.assertEqual(outputs.audio_values[1, valid:].abs().max().item(), 0)

    @require_torchaudio
    def test_resamplers_match_torchaudio(self):
        """
        Both resamplers == `torchaudio.transforms.Resample` (kernel and output), bit-exact.
        `ZacResampler.forward` is reimplemented (integer output length); common tests have no reference.
        """
        config = self.model_tester.get_config()
        model = ZacModel(config)
        waveform = torch.randn(2, 5 * config.hop_length)

        for resampler, orig_freq, new_freq in [
            (model.encoder.resampler, config.sampling_rate, config.encoder_config.internal_sampling_rate),
            (model.decoder.resampler, config.decoder_config.internal_sampling_rate, config.sampling_rate),
        ]:
            reference = torchaudio.transforms.Resample(orig_freq, new_freq, lowpass_filter_width=16, rolloff=0.99)
            torch.testing.assert_close(resampler.kernel, reference.kernel, rtol=0, atol=0)
            torch.testing.assert_close(resampler(waveform), reference(waveform), rtol=0, atol=0)

    def test_fp32_regions_survive_half_precision_loading(self):
        """
        bf16 load: frame weights, resampler kernels, iSTFT windows stay float32 (rebuilt when absent); audio float32.
        Common `test_keep_in_fp32_modules` covers saved weights only, not these buffers nor the output dtype.
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ZacModel(config)
        state_dict = {k: v for k, v in model.state_dict().items() if not k.endswith("window")}

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, state_dict=state_dict)
            model, loading_info = ZacModel.from_pretrained(tmpdir, dtype=torch.bfloat16, output_loading_info=True)

        self.assertEqual(loading_info["missing_keys"], set())
        for tensor in [
            model.encoder.semantic_adapter.frame_weights,
            model.encoder.resampler.kernel,
            model.decoder.resampler.kernel,
        ]:
            self.assertEqual(tensor.dtype, torch.float32)
        for branch in model.decoder.head.branches:
            torch.testing.assert_close(branch.window, torch.hann_window(branch.n_fft, periodic=True), rtol=0, atol=0)
        self.assertEqual(model.encoder.acoustic_encoder.subsampler.conv_in.conv.weight.dtype, torch.bfloat16)

        model.to(torch_device).eval()
        inputs = {k: v.to(torch.bfloat16) for k, v in inputs_dict.items()}
        with torch.no_grad():
            audio_values = model(**inputs).audio_values

        self.assertEqual(audio_values.dtype, torch.float32)

    def test_config_without_encoder_or_decoder(self):
        """
        `encoder_config=None` round-trips; no half at all, or halves of the wrong latent width, raise.
        Common config tests never drop a sub-config.
        """
        config = self.model_tester.get_config()
        config.encoder_config = None
        with tempfile.TemporaryDirectory() as tmp_dir:
            config.save_pretrained(tmp_dir)
            config = ZacConfig.from_pretrained(tmp_dir)

        self.assertIsNone(config.encoder_config)
        self.assertIsInstance(config.decoder_config, ZacDecoderConfig)
        self.assertIsInstance(ZacConfig().encoder_config, ZacEncoderConfig)
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "at least one"):
            ZacConfig(encoder_config=None, decoder_config=None)
        with self.assertRaisesRegex(StrictDataclassClassValidationError, "latent_size=1024"):
            ZacConfig(decoder_config={"latent_size": 512})

    def test_model_without_encoder_or_decoder(self):
        """
        Full checkpoint loads with a half dropped, no missing/unexpected keys, same codes and audio.
        Common tests never drop a half (`_keys_to_ignore_on_load_unexpected`).
        """
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = ZacModel(config).to(torch_device).eval()
        with torch.no_grad():
            expected = model(**inputs_dict)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            encoder_only, encoder_info = ZacModel.from_pretrained(
                tmp_dir, decoder_config=None, output_loading_info=True
            )
            decoder_only, decoder_info = ZacModel.from_pretrained(
                tmp_dir, encoder_config=None, output_loading_info=True
            )
        self.assertFalse(any(encoder_info.values()))
        self.assertFalse(any(decoder_info.values()))

        encoder_only.to(torch_device).eval()
        decoder_only.to(torch_device).eval()
        with torch.no_grad():
            audio_codes = encoder_only.encode(**inputs_dict).audio_codes
            audio_values = decoder_only.decode(audio_codes).audio_values

        self.assertEqual(audio_codes.tolist(), expected.audio_codes.tolist())
        torch.testing.assert_close(audio_values, expected.audio_values)
        with self.assertRaisesRegex(ValueError, "without a decoder"):
            encoder_only.decode(audio_codes)
        with self.assertRaisesRegex(ValueError, "without an encoder"):
            decoder_only.encode(**inputs_dict)


@require_torch
@require_torchaudio
class ZacIntegrationTest(MemoryCleanupMixin, unittest.TestCase):
    """
    goldens (`tests/fixtures/zac/expected_results.json`): the `zac` package of github.com/Zyphra/ZAC-1@1e3f95a, CPU,
    float32; codes, and 100 decoded samples per clip at seeded positions
        reproducers: https://huggingface.co/datasets/eustlb/transformers-reproducers/tree/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32
    `autocast_*` goldens: the same package on its default GPU path (bfloat16 teacher and autocast), for the calls
    wrapped in `torch.autocast`; codes and audio close to the original's there, not equal
        reproducers: https://huggingface.co/datasets/eustlb/transformers-reproducers/tree/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/autocast
    All goldens made on the CI A10G (HF Jobs, transformers CI image).
    """

    # Decoded samples vs goldens: up to 4.9e-7 single clip, 6.0e-7 padded batch on the CI A10G (7.8e-7 on an A100).
    RTOL = 0
    ATOL = 2e-6
    # Under bfloat16 autocast, fraction of frames whose code equals the original's: (codebook 0, each of codebooks
    # 1-9). Worst on an A100: single clip (0.987, 0.84), padded batch (0.92, 0.44); the CI A10G passes these bounds.
    AUTOCAST_MIN_CODE_MATCH = {"autocast_encode": (0.98, 0.83), "autocast_batch": (0.91, 0.43)}
    # Under bfloat16 autocast, decoded samples vs the original's: up to 1.25e-3 single clip, 8.9e-3 batch on the CI
    # A10G (1.1e-3, 5.0e-3 on an A100).
    AUTOCAST_ATOL = 5e-3
    AUTOCAST_BATCH_ATOL = 2e-2

    # TODO: at release, "Zyphra/ZAC-1" without a revision
    checkpoint = "Zyphra/ZAC-1"
    revision = "refs/pr/1"

    @classmethod
    def setUpClass(cls):
        with open(FIXTURES_PATH, encoding="utf-8") as f:
            cls.expected = json.load(f)
        cls._dataset = None

    @classmethod
    def _load_datasamples(cls, row=0, seconds=5.0):
        """
        `hf-internal-testing/librispeech_asr_dummy` validation row at 16 kHz, `torchaudio` resampled to 44.1 kHz,
        cut to `seconds`, as in the reproducers.
        """
        if cls._dataset is None:
            cls._dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
            cls._dataset = cls._dataset.cast_column("audio", Audio(sampling_rate=16000))
        audio = torch.from_numpy(cls._dataset[row]["audio"]["array"])
        audio = torchaudio.functional.resample(audio[None], 16000, 44100)[0]
        return audio[: int(seconds * 44100)]

    def _load_model(self, **kwargs):
        return AutoModel.from_pretrained(self.checkpoint, revision=self.revision, device_map=torch_device, **kwargs)

    def _load_feature_extractor(self):
        return AutoFeatureExtractor.from_pretrained(self.checkpoint, revision=self.revision)

    def _check_decode(self, model, case):
        expected = self.expected[case]
        audio_codes = torch.tensor(expected["audio_codes"], device=torch_device)[None]

        with torch.no_grad():
            audio_values = model.decode(audio_codes).audio_values

        self.assertEqual(audio_values.shape[-1], expected["num_samples"])
        torch.testing.assert_close(
            audio_values[0, expected["sample_indices"]].cpu(),
            torch.tensor(expected["audio_values"]),
            atol=self.ATOL,
            rtol=self.RTOL,
        )

    def _check_encode(self, model, case, **clip):
        expected = self.expected[case]
        feature_extractor = self._load_feature_extractor()
        audio = self._load_datasamples(**clip)

        inputs = feature_extractor(audio.numpy(), sampling_rate=44100, return_tensors="pt").to(torch_device)
        with torch.no_grad():
            outputs = model.encode(**inputs)

        # codes keep the padded length: `audio_codes_mask` marks the clip's frames
        audio_codes = outputs.audio_codes[0, :, outputs.audio_codes_mask[0].bool()]
        self.assertEqual(audio_codes.shape[-1] * model.config.hop_length, expected["input_values_len"])
        self.assertEqual(audio_codes.tolist(), expected["audio_codes"])
        return inputs

    @slow
    def test_decode(self):
        """
        45 frames of a released voice's codes, `zac.load_decoder("keep2_plain")`.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_decode.py
        """
        self._check_decode(self._load_model(), "decode")

    @slow
    def test_encode(self):
        """
        5 s clip, one chunk (300 frames of 2940 samples).

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_encode.py
        """
        inputs = self._check_encode(self._load_model(), "encode")

        self.assertEqual(inputs["input_values"].shape[-1], 300 * 2940)

    @slow
    def test_encode_long(self):
        """
        29.4 s clip, two chunks 150 frames apart (450 frames): the second re-reads 150 frames of context.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_encode_long.py
        """
        inputs = self._check_encode(self._load_model(), "encode_long", row=4, seconds=30.0)

        self.assertEqual(inputs["input_values"].shape[-1], 450 * 2940)

    @slow
    def test_encoder_or_decoder_only(self):
        """
        Checkpoint loaded with a half dropped: codes of `test_encode`, audio of `test_decode`.

        reproducers: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_encode.py
        and https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_decode.py
        """
        decoder_only = self._load_model(encoder_config=None)
        self.assertIsNone(decoder_only.encoder)
        self._check_decode(decoder_only, "decode")
        del decoder_only

        encoder_only = self._load_model(decoder_config=None)
        self.assertIsNone(encoder_only.decoder)
        self._check_encode(encoder_only, "encode")

    @slow
    def test_batch_integration(self):
        """
        Three clips of different lengths, one padded batch, decoded with `audio_codes_mask`: each row == its clip alone.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/float32/reproducer_batch.py
        """
        expected = self.expected["batch"]["items"]
        feature_extractor = self._load_feature_extractor()
        model = self._load_model()
        clips = [self._load_datasamples(item["row"], item["seconds"]).numpy() for item in expected]

        inputs = feature_extractor(clips, sampling_rate=44100, return_tensors="pt").to(torch_device)
        with torch.no_grad():
            encoder_outputs = model.encode(**inputs)
            decoder_outputs = model.decode(encoder_outputs.audio_codes, encoder_outputs.audio_codes_mask)
        audio_values = decoder_outputs.audio_values

        for i, item in enumerate(expected):
            num_frames = len(item["audio_codes"][0])
            self.assertEqual(encoder_outputs.audio_codes_mask[i].sum().item(), num_frames)
            self.assertEqual(encoder_outputs.audio_codes[i, :, :num_frames].tolist(), item["audio_codes"])
            self.assertEqual(num_frames * model.config.hop_length, item["num_samples"])
            torch.testing.assert_close(
                audio_values[i, item["sample_indices"]].cpu(),
                torch.tensor(item["audio_values"]),
                atol=self.ATOL,
                rtol=self.RTOL,
            )
            self.assertEqual(decoder_outputs.audio_values_mask[i].sum().item(), item["num_samples"])
            self.assertTrue((audio_values[i, item["num_samples"] :] == 0).all())

    def _check_codes_match(self, audio_codes, expected_codes, case):
        """Per codebook, the fraction of frames equal to the original's is at least `AUTOCAST_MIN_CODE_MATCH[case]`."""
        expected_codes = torch.tensor(expected_codes)
        self.assertEqual(audio_codes.shape, expected_codes.shape)
        match = (audio_codes.cpu() == expected_codes).float().mean(-1)
        min_semantic, min_acoustic = self.AUTOCAST_MIN_CODE_MATCH[case]
        self.assertGreaterEqual(match[0].item(), min_semantic, f"match rates per codebook: {match.tolist()}")
        self.assertGreaterEqual(match[1:].min().item(), min_acoustic, f"match rates per codebook: {match.tolist()}")

    @slow
    @require_torch_accelerator
    def test_encode_autocast(self):
        """
        `test_encode` under bfloat16 autocast, as the original runs on GPU: `zac.load_encoder("cuda").encode`.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/autocast/reproducer_encode.py
        """
        expected = self.expected["autocast_encode"]
        model, feature_extractor = self._load_model(), self._load_feature_extractor()
        inputs = feature_extractor(self._load_datasamples().numpy(), sampling_rate=44100, return_tensors="pt")

        with torch.no_grad(), torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            outputs = model.encode(**inputs.to(torch_device))

        audio_codes = outputs.audio_codes[0, :, outputs.audio_codes_mask[0].bool()]
        self.assertEqual(audio_codes.shape[-1] * model.config.hop_length, expected["input_values_len"])
        self._check_codes_match(audio_codes, expected["audio_codes"], "autocast_encode")

    @slow
    @require_torch_accelerator
    def test_decode_autocast(self):
        """
        `test_decode` under bfloat16 autocast, as the original runs on GPU: `zac.load_decoder("keep2_plain", "cuda")`.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/autocast/reproducer_decode.py
        """
        expected = self.expected["autocast_decode"]
        model = self._load_model()
        audio_codes = torch.tensor(expected["audio_codes"], device=torch_device)[None]

        with torch.no_grad(), torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            audio_values = model.decode(audio_codes).audio_values

        self.assertEqual(audio_values.dtype, torch.float32)
        torch.testing.assert_close(
            audio_values[0, expected["sample_indices"]].cpu(),
            torch.tensor(expected["audio_values"]),
            atol=self.AUTOCAST_ATOL,
            rtol=self.RTOL,
        )

    @slow
    @require_torch_accelerator
    def test_batch_autocast(self):
        """
        `test_batch_integration` under bfloat16 autocast: codes close to the original's on each clip alone (they can
        differ between a clip alone and in a padded batch), and the original's codes decoded as one padded batch.

        reproducer: https://huggingface.co/datasets/eustlb/transformers-reproducers/blob/c94adf483ef89bbea30d6921f429b42dbc5d55e8/zac/autocast/reproducer_batch.py
        """
        expected = self.expected["autocast_batch"]["items"]
        model, feature_extractor = self._load_model(), self._load_feature_extractor()
        clips = [self._load_datasamples(item["row"], item["seconds"]).numpy() for item in expected]
        inputs = feature_extractor(clips, sampling_rate=44100, return_tensors="pt").to(torch_device)

        with torch.no_grad(), torch.autocast(device_type=torch_device, dtype=torch.bfloat16):
            encoder_outputs = model.encode(**inputs)
            expected_codes = torch.zeros_like(encoder_outputs.audio_codes)
            for i, item in enumerate(expected):
                num_frames = len(item["audio_codes"][0])
                self._check_codes_match(
                    encoder_outputs.audio_codes[i, :, :num_frames], item["audio_codes"], "autocast_batch"
                )
                expected_codes[i, :, :num_frames] = torch.tensor(item["audio_codes"])
            audio_values = model.decode(expected_codes, encoder_outputs.audio_codes_mask).audio_values

        for i, item in enumerate(expected):
            torch.testing.assert_close(
                audio_values[i, item["sample_indices"]].cpu(),
                torch.tensor(item["audio_values"]),
                atol=self.AUTOCAST_BATCH_ATOL,
                rtol=self.RTOL,
            )
