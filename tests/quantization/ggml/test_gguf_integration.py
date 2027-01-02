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
"""Integration tests for loading GGUF checkpoints through `from_pretrained`."""

import math
import tempfile
import unittest
import unittest.mock

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Gemma2Config,
    Gemma2ForCausalLM,
    GenerationConfig,
    GgufConfig,
    Lfm2ForCausalLM,
    Qwen2ForCausalLM,
    Qwen3_5ForCausalLM,
    Qwen3_5MoeForCausalLM,
    Qwen3_5TextConfig,
    Qwen3ForCausalLM,
)
from transformers.testing_utils import (
    require_gguf,
    require_kernels,
    require_torch,
    require_torch_accelerator,
    require_torch_mps,
    slow,
    torch_device,
)
from transformers.utils import is_gguf_available, is_torch_available


if is_torch_available():
    import torch


@slow
@require_torch
@require_gguf
def test_sharded_checkpoint_loads():
    model, info = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",
        quantization_config=GgufConfig(dequantize=True),
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not model.config.tie_word_embeddings


class GgufDequantizeTest(unittest.TestCase):
    """Each block type unpacks to exactly what ggml's own reference produces."""

    @require_gguf
    def test_every_type_matches_the_reference(self):
        import numpy as np
        from gguf.constants import GGMLQuantizationType
        from gguf.quants import dequantize as reference

        from transformers.integrations.gguf.dequant import GGML_BLOCK, GGML_MXFP4, GGML_NAME, dequantize

        # Random bytes rather than a real file: they cover the whole space a block can hold, scales
        # included, so a layout that is only wrong for some inputs still shows up.
        generator = torch.Generator().manual_seed(0)
        for ggml_type, (_, block_bytes) in sorted(GGML_BLOCK.items()):
            if ggml_type == GGML_MXFP4 and not is_gguf_available("0.18.0"):
                continue
            with self.subTest(type=GGML_NAME[ggml_type]):
                blocks = torch.randint(0, 256, (128, block_bytes), dtype=torch.uint8, generator=generator)
                ours = dequantize(blocks.reshape(-1), ggml_type, torch.float32).numpy()
                theirs = reference(blocks.numpy().reshape(-1).copy(), GGMLQuantizationType(ggml_type))
                # `equal_nan`: a random scale can be a NaN, and both sides must produce the same one
                self.assertTrue(np.array_equal(ours, theirs.reshape(-1)[: ours.size], equal_nan=True))

    @unittest.skipUnless(is_gguf_available("0.18.0"), "MXFP4 requires gguf >= 0.18.0 for reference values")
    def test_mxfp4_half_precision_matches_the_reference(self):
        """Every scale byte: the scale alone can overflow float16 where the scaled value is still 0."""
        import numpy as np
        from gguf import GGMLQuantizationType
        from gguf.quants import dequantize as reference

        from transformers.integrations.gguf.dequant import dequantize

        blocks = np.zeros((256, 17), dtype=np.uint8)
        blocks[:, 0] = np.arange(256)
        blocks[:, 1:] = np.arange(16) * 0x11  # all 16 levels
        expected = torch.from_numpy(reference(blocks, GGMLQuantizationType.MXFP4).copy()).reshape(-1)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                ours = dequantize(torch.from_numpy(blocks).reshape(-1), GGMLQuantizationType.MXFP4, dtype)
                torch.testing.assert_close(ours, expected.to(dtype), rtol=0, atol=0, equal_nan=True)

    @unittest.skipUnless(is_gguf_available("0.18.0"), "MXFP4 requires gguf >= 0.18.0 for reference values")
    def test_reads_mxfp4_experts(self):
        """Read an MXFP4 expert tensor (ggml type 39) from an MXFP4_MOE file."""
        import numpy as np
        from gguf import GGMLQuantizationType, GGUFWriter
        from gguf.quants import dequantize as reference
        from gguf.quants import quantize

        from transformers.integrations.gguf.dequant import dequantize
        from transformers.integrations.gguf.reader import GgufHeader, load_gguf_state_dict

        name = "blk.0.ffn_down_exps.weight"
        weight = torch.randn(2, 8, 64, generator=torch.Generator().manual_seed(0)).numpy() * 0.02
        packed = quantize(weight, GGMLQuantizationType.MXFP4)
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/experts.gguf"
            writer = GGUFWriter(path, "qwen35moe")
            writer.add_tensor(name, packed, raw_dtype=GGMLQuantizationType.MXFP4)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

            header = GgufHeader.from_file(path)
            self.assertEqual(header.ggml_types, {name: GGMLQuantizationType.MXFP4})
            self.assertTrue(header.has_quantized_weights)
            state_dict = load_gguf_state_dict(header)
            blocks = state_dict[name][...]
            del state_dict  # the file stays mapped while a view of it is alive
        self.assertEqual(tuple(blocks.shape), (2, 8, 34))
        ours = dequantize(blocks.reshape(-1), GGMLQuantizationType.MXFP4, torch.float32).reshape(weight.shape)
        self.assertTrue(np.array_equal(ours.numpy(), reference(packed, GGMLQuantizationType.MXFP4)))


@require_torch
@require_kernels
class GgufKernelizeLayersTest(unittest.TestCase):
    """GGUF kernels are loaded only for the model's device."""

    def test_skips_mps_kernels_on_cpu(self):
        from kernels import use_kernel_mapping

        from transformers.integrations.gguf.kernels import kernelize_ggml_layers

        config = Qwen3_5TextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["full_attention"],
        )
        model = Qwen3_5ForCausalLM(config).cpu()
        original_forward = model.model.norm.forward

        with (
            use_kernel_mapping({}, inherit_mapping=False),
            unittest.mock.patch("kernels.LayerRepository.load", side_effect=RuntimeError("unexpected load")) as load,
        ):
            kernelize_ggml_layers(model)

        load.assert_not_called()
        self.assertEqual(model.model.norm.forward, original_forward)


class GgufTokenizerTesterMixin:
    """A tokenizer built from a GGUF file's metadata is the one the reference repo ships.

    Needs no model, so it also covers architectures the loading path does not support yet.
    """

    tokenizer_texts = (
        "The capital of France is Paris.",
        "def f(x):\n    return x ** 2\n",
        "  leading and trailing  ",
        "a\tb\n\nc  d",
        "I don't think it's 3.14159 or -42,000",
        "\u65e5\u672c\u8a9e \U0001f680 \u00fcn\u00efc\u00f4de",
        "\u0391\u0392\u0393 \u0411\u0413\u0414 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u05e2\u05d1\u05e8\u05d9\u05ea",
        "https://example.com/a_b?c=1&d=2#e",
        "<|im_start|>user\nhi<|im_end|>",
        "<think>\nreasoning\n</think>\n\nanswer <tool_call>x</tool_call>",
    )

    chat = (
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    )

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.gguf_repo, gguf_file=cls.quantized_gguf_file)
        cls.reference_tokenizer = AutoTokenizer.from_pretrained(cls.reference_repo)

    def test_tokenizer_matches_transformers(self):
        from_gguf, reference = self.tokenizer, self.reference_tokenizer

        for text in self.tokenizer_texts:
            with self.subTest(text=text):
                self.assertEqual(
                    from_gguf(text, add_special_tokens=False).input_ids,
                    reference(text, add_special_tokens=False).input_ids,
                )

    def test_tokenizer_matches_transformers_with_special_tokens(self):
        """BOS and EOS come from the file's `add_bos_token` / `add_eos_token`, so they are added like the reference."""
        from_gguf, reference = self.tokenizer, self.reference_tokenizer
        for text in self.tokenizer_texts:
            with self.subTest(text=text):
                self.assertEqual(from_gguf(text).input_ids, reference(text).input_ids)

    def test_decodes_like_transformers(self):
        """The decoder comes from the tokenizer class, and nothing else here exercises it."""
        from_gguf, reference = self.tokenizer, self.reference_tokenizer
        for text in self.tokenizer_texts:
            with self.subTest(text=text):
                ids = reference(text, add_special_tokens=False).input_ids
                self.assertEqual(from_gguf.decode(ids), reference.decode(ids))

    def test_the_models_own_special_tokens_survive(self):
        """A model's own markers must come back as single ids rather than be split into characters."""
        from_gguf, reference = self.tokenizer, self.reference_tokenizer
        markers = [token.content for token in reference.added_tokens_decoder.values() if token.special]
        if not markers:
            self.skipTest("the reference declares no special tokens")
        for marker in markers[:6]:
            with self.subTest(marker=marker):
                text = f"{marker}hello{marker}"
                self.assertEqual(
                    from_gguf(text, add_special_tokens=False).input_ids,
                    reference(text, add_special_tokens=False).input_ids,
                )

    def test_special_tokens_match_transformers(self):
        """Stated by id in the file, so only the vocabulary turns them back into strings."""
        from_gguf, reference = self.tokenizer, self.reference_tokenizer

        accepted = {reference.eos_token}
        try:
            eos_ids = GenerationConfig.from_pretrained(self.reference_repo).eos_token_id
        except OSError:
            eos_ids = None
        if eos_ids is not None:
            eos_ids = [eos_ids] if isinstance(eos_ids, int) else eos_ids
            accepted.update(reference.convert_ids_to_tokens(token_id) for token_id in eos_ids)
        self.assertIn(from_gguf.eos_token, accepted)
        # `bos` only where the reference has one: llama.cpp writes an id even for a tokenizer
        # declaring none, and the encodings above prove it is never actually emitted.
        if reference.bos_token is not None:
            self.assertEqual(from_gguf.bos_token, reference.bos_token)

    def test_chat_template_matches_transformers(self):
        """The template rides along in the metadata, and formats a conversation the same way."""
        if self.reference_tokenizer.chat_template is None:
            self.skipTest("the reference repo ships no chat template")
        self.assertEqual(
            self.tokenizer.apply_chat_template(self.chat, tokenize=False),
            self.reference_tokenizer.apply_chat_template(self.chat, tokenize=False),
        )


class GgufModelIntegrationTesterMixin(GgufTokenizerTesterMixin):
    """Tests every integrated architecture must pass."""

    # Per-parameter relative tolerances, for an architecture whose conversion cannot be exact.
    inexact_params: dict[str, float] = {}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model, cls.loading_info = cls.load_gguf_model(cls.gguf_file, output_loading_info=True)

    @classmethod
    def tearDownClass(cls):
        del cls.model
        if is_torch_available() and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @classmethod
    def load_gguf_model(cls, gguf_file, dtype=None, **kwargs):
        """Load one of `gguf_repo`'s files, config included: the file's metadata carries it."""
        kwargs.setdefault("device_map", torch_device)
        return cls.model_class.from_pretrained(cls.gguf_repo, gguf_file=gguf_file, dtype=dtype, **kwargs)

    @staticmethod
    def map_reference_key(key):
        """The reference model's name for a parameter -> the GGUF-loaded model's, or `None` to skip it."""
        return key

    def reference_state_dict(self):
        """Parameters of the reference model, keyed to match the GGUF-loaded one."""
        reference = AutoModelForCausalLM.from_pretrained(self.reference_repo, dtype=torch.bfloat16)
        state_dict = {}
        for name, tensor in reference.state_dict().items():
            mapped = self.map_reference_key(name)
            if mapped is not None:
                state_dict[mapped] = tensor
        return state_dict

    def completion(self, model):
        """What the model greedily continues `self.prompt` with."""
        inputs = self.reference_tokenizer(self.prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        return self.reference_tokenizer.decode(output[0, inputs.input_ids.shape[1] :])

    def test_vocabulary_fits_the_embedding(self):
        """A tokenizer handed no special tokens invents a sentencepiece pair and appends it, which
        agrees with the reference on every text but puts two ids past the end of the embedding."""
        self.assertLessEqual(len(self.tokenizer), self.model.get_input_embeddings().weight.shape[0])

    def test_state_dict_matches_transformers(self):
        """The headline test: same values as the safetensors checkpoint, tensor by tensor."""
        reference = self.reference_state_dict()
        loaded = {k: v for k, v in self.model.state_dict().items() if k in reference}

        mismatched = []
        for name in sorted(reference):
            expected, actual = reference[name].float(), loaded[name].float().cpu()
            self.assertEqual(expected.shape, actual.shape, f"{name}: shape differs")
            rtol = next((tol for pat, tol in self.inexact_params.items() if pat in name), 0.0)
            error = (expected - actual).abs().max().item()
            scale = expected.abs().max().item() or 1.0
            if error > rtol * scale:
                mismatched.append(f"{name}: max abs {error:.3e} (rel {error / scale:.2e}, tol {rtol:.0e})")
        self.assertEqual(mismatched, [], f"{len(mismatched)} parameters differ:\n" + "\n".join(mismatched[:10]))

    def test_load_accounts_for_every_key(self):
        """Nothing missing, nothing unexpected: the conversion covers the file and fills the model."""
        self.assertEqual(self.loading_info["missing_keys"], set())
        self.assertEqual(self.loading_info["unexpected_keys"], set())
        self.assertEqual(self.loading_info["mismatched_keys"], set())

    def test_config_matches_transformers(self):
        """The config is rebuilt from the file's metadata alone, so it has to say the same as the repo's."""
        # Records where a checkpoint came from, not what it is
        provenance = {"architectures", "dtype", "torch_dtype", "transformers_version", "_name_or_path"}
        # llama.cpp writes the *tokenizer's* special-token ids into the file, and those need not match
        # what the repo's `config.json` says: for this checkpoint the file and the tokenizer agree on
        # `eos=<|im_end|>`, while the config still names `<|endoftext|>`. The file is the better source —
        # it is what makes a chat model stop where its tokenizer says — so this compares the rest.
        token_ids = {"bos_token_id", "eos_token_id", "pad_token_id", "sep_token_id", "unk_token_id"}
        reference = AutoConfig.from_pretrained(self.reference_repo).get_text_config().to_dict()
        actual = self.model.config.to_dict()

        differing = []
        for field in sorted(set(reference) & set(actual) - provenance - token_ids):
            expected, got = reference[field], actual[field]
            # A float field is stored f32 in the file, so it comes back as the nearest f32 to what the
            # repo says: `rms_norm_eps=1e-6` reads back as 9.99999997e-07.
            if isinstance(expected, float) and isinstance(got, float):
                if math.isclose(expected, got, rel_tol=1e-6):
                    continue
            if expected != got:
                differing.append(f"{field}: {expected!r} != {got!r}")
        self.assertEqual(differing, [], f"{len(differing)} config fields differ:\n" + "\n".join(differing))

    def assert_completes(self, model):
        """The model greedily continues `self.prompt` with `self.expected_completion`."""
        completion = self.completion(model)
        self.assertTrue(
            completion.startswith(self.expected_completion),
            f"expected completion to start with {self.expected_completion!r}, got {completion!r}",
        )

    def test_generates_expected_text(self):
        """End-to-end: those weights wired into a working forward pass."""
        self.assert_completes(self.model)

    @require_torch_mps
    @require_kernels
    def test_generates_expected_text_from_packed_file(self):
        """A quantized file with its blocks left packed: a kernel reads them correctly."""
        model = self.load_gguf_model(self.quantized_gguf_file)
        packed = [name for name, p in model.named_parameters() if p.dtype == torch.uint8]
        self.assertTrue(packed, "no weight stayed in GGUF blocks, so this is not testing a packed load")
        self.assert_completes(model)
        del model

    def test_generates_expected_text_from_dequantized_file(self):
        """The same file unpacked at load, which is how every other device reads it."""
        model = self.load_gguf_model(
            self.quantized_gguf_file,
            dtype=torch.bfloat16,  # a quantized file has no float type of its own, so this would be f32
            quantization_config=GgufConfig(gguf_file=self.quantized_gguf_file, dequantize=True),
        )
        self.assertEqual(
            [name for name, p in model.named_parameters() if p.dtype == torch.uint8],
            [],
            "a weight kept its blocks despite dequantize=True",
        )
        self.assert_completes(model)
        del model


@slow
class GgufIntegrationTest(unittest.TestCase):
    """How a quantized file behaves under each way of loading it, on one model."""

    gguf_repo = "bartowski/Qwen_Qwen3.5-4B-GGUF"
    gguf_file = "Qwen_Qwen3.5-4B-Q4_K_M.gguf"
    # only for the tokenizer: building one from GGUF metadata is not implemented for this architecture
    reference_repo = "Qwen/Qwen3.5-4B"
    model_class = Qwen3_5ForCausalLM
    prompt = "The capital of France is Paris. The capital of Germany is"

    def load(self, **kwargs):
        return self.model_class.from_pretrained(self.gguf_repo, gguf_file=self.gguf_file, **kwargs)

    @staticmethod
    def packed_modules(model):
        from transformers.integrations.gguf.utils import GgufEmbedding, GgufLinear

        return [module for module in model.modules() if isinstance(module, (GgufLinear, GgufEmbedding))]

    def generates(self, model):
        tokenizer = AutoTokenizer.from_pretrained(self.reference_repo)
        inputs = tokenizer(self.prompt, return_tensors="pt").to(next(model.parameters()).device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        return tokenizer.decode(output[0, inputs.input_ids.shape[1] :])

    @require_torch_mps
    @require_kernels
    def test_kernel_keeps_the_weights_packed(self):
        """With a matmul kernel, the blocks are what the modules hold and compute on."""
        model = self.load(device_map=torch_device)

        packed = self.packed_modules(model)
        self.assertTrue(packed, "a kernel is available but no module kept its blocks")
        self.assertIn("Berlin", self.generates(model))

    def test_runs_without_a_kernel(self):
        """No kernel: nothing can compute on blocks, so the whole model is unpacked at load."""
        with unittest.mock.patch("transformers.quantizers.quantizer_gguf.get_gguf_kernel", return_value=False):
            model = self.load(device_map=torch_device)

        self.assertEqual(self.packed_modules(model), [], "blocks were kept with nothing able to read them")
        self.assertIn("Berlin", self.generates(model))
        # Nothing is packed, so ggml's attention is not assumed either.
        self.assertNotEqual(model.config._attn_implementation, "ggml-org/ggml-attn")

    @require_torch_mps
    @require_kernels
    def test_defaults_to_ggml_attention(self):
        """Packed weights already run on ggml's kernels, so its attention is the default too."""
        model = self.load()

        self.assertEqual(model.config._attn_implementation, "ggml-org/ggml-attn")
        self.assertIn("Berlin", self.generates(model))

    @require_torch_mps
    @require_kernels
    def test_explicit_attention_is_kept(self):
        """Asking for an attention implementation overrides the default."""
        model = self.load(attn_implementation="sdpa")

        self.assertEqual(model.config._attn_implementation, "sdpa")

    @require_torch_mps
    @require_kernels
    def test_falls_back_when_the_attention_kernel_cannot_be_fetched(self):
        """An unreachable kernel is a warning and the usual default, not a failed load."""
        with unittest.mock.patch(
            "transformers.modeling_utils.lazy_import_flash_attention", side_effect=OSError("offline")
        ):
            model = self.load()

        self.assertEqual(model.config._attn_implementation, "sdpa")
        self.assertTrue(self.packed_modules(model), "the fallback must not unpack the weights")
        self.assertIn("Berlin", self.generates(model))

    def test_load_accounts_for_every_key(self):
        """Nothing missing, nothing unexpected -- on the one file here that carries an MTP block."""
        _, loading_info = self.load(device_map=torch_device, output_loading_info=True)

        self.assertEqual(loading_info["missing_keys"], set())
        self.assertEqual(loading_info["unexpected_keys"], set())

    def test_dequantize_gives_a_dense_model(self):
        """`dequantize=True` asks for the weights unpacked once, at load."""
        from transformers import GgufConfig

        model = self.load(
            device_map=torch_device,
            quantization_config=GgufConfig(gguf_file=self.gguf_file, dequantize=True),
        )

        self.assertEqual(self.packed_modules(model), [], "a module kept its blocks despite dequantize=True")
        # No `dtype` was passed and a quantized file has no float type of its own, so it lands in f32
        self.assertEqual({p.dtype for p in model.parameters()}, {torch.float32})
        # nothing quantized is left, so nothing should claim otherwise
        self.assertFalse(getattr(model, "is_quantized", False))
        self.assertFalse(hasattr(model.config, "quantization_config"))
        self.assertIn("Berlin", self.generates(model))

    @require_torch_mps
    @require_kernels
    def test_a_packed_model_cannot_be_saved(self):
        """GGUF blocks are not a format transformers writes, so keeping a packed model is refused."""
        model = self.load(device_map=torch_device)
        self.assertTrue(self.packed_modules(model), "a kernel is available but no module kept its blocks")

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not serializable"):
                model.save_pretrained(directory)

    def test_a_dequantized_model_can_be_saved(self):
        """A dequantized model is an ordinary dense one, so it saves and reloads as one."""
        model = self.load(
            device_map="cpu",  # this saves 8 GB to disk and reads it back; a device copy buys nothing
            dtype=torch.bfloat16,
            quantization_config=GgufConfig(gguf_file=self.gguf_file, dequantize=True),
        )

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            reloaded = AutoModelForCausalLM.from_pretrained(directory, dtype=torch.bfloat16)

        expected = dict(model.named_parameters())
        actual = dict(reloaded.named_parameters())
        self.assertEqual(sorted(actual), sorted(expected), "the saved model is not the one that was loaded")
        differing = [name for name, tensor in expected.items() if not torch.equal(tensor, actual[name])]
        self.assertEqual(differing, [], f"{len(differing)} parameters changed across a save and reload")

    def test_dtype_of_a_dequantized_model(self):
        """A dequantized model is an ordinary one, so `dtype` decides what it is loaded in."""
        from transformers import GgufConfig

        # On the host, and never in f32: this reads `p.dtype` and nothing else, so a device copy buys
        # nothing, and f32 is both what `test_dequantize_gives_a_dense_model` already covers and 15.7 GB
        # for a 4B model -- which is what made this the slowest test in the file by an order of magnitude.
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = self.load(
                    dtype=dtype,
                    device_map="cpu",
                    quantization_config=GgufConfig(gguf_file=self.gguf_file, dequantize=True),
                )
                self.assertEqual({p.dtype for p in model.parameters()}, {dtype})
                del model

    @require_torch_mps
    @require_kernels
    def test_dtype_of_what_a_packed_model_unpacks(self):
        """A packed model still has dense parameters — the ones no module could hold — in `dtype`."""
        model = self.load(dtype=torch.bfloat16, device_map=torch_device)

        dtypes = {p.dtype for p in model.parameters()}
        self.assertIn(torch.uint8, dtypes, "no parameter kept its blocks")
        self.assertEqual(dtypes - {torch.uint8}, {torch.bfloat16}, "an unpacked parameter is not in `dtype`")


@require_torch_accelerator
@slow
class Qwen35GgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/Qwen3.5-4B-GGUF"
    gguf_file = "Qwen3.5-4B-BF16.gguf"
    quantized_gguf_file = "Qwen3.5-4B-Q4_K_M.gguf"
    reference_repo = "Qwen/Qwen3.5-4B"
    model_class = Qwen3_5ForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"
    # A floor in the checkpoint, not in this path. llama.cpp writes a zero-centred norm as `w + 1` in
    # f32, whose step at 1.0 is 1.2e-07, so a weight smaller than that is not in the file at all: one
    # here is 5.178e-07 in the reference and comes back as 4.768e-07, the nearest `1 + w` can encode.
    # Nothing on load recovers it. Every other parameter matches bit for bit.
    inexact_params = {"norm.weight": 1e-6}


@require_torch_accelerator
@slow
class Qwen35MoeLargeGgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/Qwen3.5-35B-A3B-GGUF"
    gguf_file = "Qwen3.5-35B-A3B-Q4_K_M.gguf"
    quantized_gguf_file = "Qwen3.5-35B-A3B-Q4_K_M.gguf"
    reference_repo = "Qwen/Qwen3.5-35B-A3B"
    model_class = Qwen3_5MoeForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"

    @unittest.skip("the bf16 checkpoint is ~70GB and split across shards the reader cannot open")
    def test_state_dict_matches_transformers(self):
        pass


@require_torch_accelerator
@slow
class Lfm2GgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "LiquidAI/LFM2.5-230M-GGUF"
    gguf_file = "LFM2.5-230M-BF16.gguf"
    quantized_gguf_file = "LFM2.5-230M-Q4_K_M.gguf"
    reference_repo = "LiquidAI/LFM2.5-230M"
    model_class = Lfm2ForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"


@require_torch_accelerator
@slow
class Qwen2GgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
    gguf_file = "Qwen2.5-0.5B-Instruct-f16.gguf"
    quantized_gguf_file = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    reference_repo = "Qwen/Qwen2.5-0.5B-Instruct"
    model_class = Qwen2ForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"
    # bartowski's unquantized GGUF is stored in float16 while the reference checkpoint is bfloat16, so
    # tiny weights and biases near float16's subnormal floor differ by up to 2^-25 (~2.98e-8 abs, ~3.61e-7 rel).
    inexact_params = {"weight": 1e-6, "bias": 1e-6}

    def test_config_matches_transformers(self):
        # Qwen2.5-0.5B-Instruct's config.json sets max_window_layers=21 even though
        # use_sliding_window=False; GGUF does not record that unused field.
        self.assertFalse(self.model.config.use_sliding_window)
        self.assertIsNone(self.model.config.sliding_window)
        ref_max_window = AutoConfig.from_pretrained(self.reference_repo).max_window_layers
        with unittest.mock.patch.object(self.model.config, "max_window_layers", ref_max_window):
            super().test_config_matches_transformers()


@require_torch_accelerator
@slow
class Qwen3GgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/Qwen3-0.6B-GGUF"
    gguf_file = "Qwen3-0.6B-BF16.gguf"
    quantized_gguf_file = "Qwen3-0.6B-Q4_K_M.gguf"
    reference_repo = "Qwen/Qwen3-0.6B"
    model_class = Qwen3ForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"


@require_torch_accelerator
@slow
class Gemma2GgufModelTest(GgufModelIntegrationTesterMixin, unittest.TestCase):
    gguf_repo = "bartowski/gemma-2-2b-it-GGUF"
    gguf_file = "gemma-2-2b-it-f32.gguf"
    quantized_gguf_file = "gemma-2-2b-it-Q8_0.gguf"
    reference_repo = "google/gemma-2-2b-it"
    model_class = Gemma2ForCausalLM

    prompt = "The capital of France is Paris. The capital of Germany is"
    expected_completion = " Berlin"


@require_torch
class Gemma2GgufTest(unittest.TestCase):
    """Fast CPU tests for Gemma 2 GGUF config reconstruction, norm un-offsetting, and packed tied embeddings."""

    base_metadata = {
        "general.architecture": "gemma2",
        "gemma2.context_length": 8192,
        "gemma2.embedding_length": 2304,
        "gemma2.block_count": 26,
        "gemma2.feed_forward_length": 9216,
        "gemma2.attention.head_count": 8,
        "gemma2.attention.head_count_kv": 4,
        "gemma2.attention.key_length": 256,
        "gemma2.attention.layer_norm_rms_epsilon": 1e-6,
        "gemma2.attention.sliding_window": 4096,
        "gemma2.attn_logit_softcapping": 50.0,
        "gemma2.final_logit_softcapping": 30.0,
        "gemma2.rope.freq_base": 10000.0,
        "tokenizer.ggml.tokens": 256000,
    }

    def test_config_2b_and_27b(self):
        from transformers.integrations.gguf import get_gguf_config

        cfg_2b = Gemma2Config(**get_gguf_config(self.base_metadata, ("token_embd.weight",)))
        self.assertEqual(cfg_2b.query_pre_attn_scalar, 256)
        self.assertEqual(cfg_2b.head_dim, 256)
        self.assertEqual(cfg_2b.sliding_window, 4096)
        self.assertEqual(cfg_2b.attn_logit_softcapping, 50.0)
        self.assertEqual(cfg_2b.final_logit_softcapping, 30.0)
        self.assertTrue(cfg_2b.tie_word_embeddings)
        self.assertEqual((cfg_2b.bos_token_id, cfg_2b.eos_token_id, cfg_2b.pad_token_id), (2, 1, 0))

        meta_27b = self.base_metadata | {
            "gemma2.embedding_length": 4608,
            "gemma2.block_count": 46,
            "gemma2.feed_forward_length": 36864,
            "gemma2.attention.head_count": 32,
            "gemma2.attention.head_count_kv": 16,
            "gemma2.attention.key_length": 128,
        }
        cfg_27b = Gemma2Config(**get_gguf_config(meta_27b, ("token_embd.weight",)))
        self.assertEqual(cfg_27b.head_dim, 128)
        self.assertEqual(cfg_27b.query_pre_attn_scalar, 144)

    @require_gguf
    def test_f32_and_packed_q8_0_round_trip(self):
        import gguf
        import numpy as np
        from torch import nn

        from transformers.integrations.gguf.dequant import GGML_Q8_0, dequantize
        from transformers.integrations.gguf.utils import GgufLinear

        torch.manual_seed(0)
        config = Gemma2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            query_pre_attn_scalar=8,
            sliding_window=16,
            rms_norm_eps=1e-6,
            attn_logit_softcapping=50.0,
            final_logit_softcapping=30.0,
            max_position_embeddings=128,
        )
        ref_model = Gemma2ForCausalLM(config).eval()
        with torch.no_grad():
            for name, param in ref_model.named_parameters():
                if "norm.weight" in name:
                    param.normal_(0.0, 0.2)

        def write_gguf(filepath: str, quantize_q8: bool) -> None:
            writer = gguf.GGUFWriter(filepath, "gemma2")
            writer.add_context_length(config.max_position_embeddings)
            writer.add_embedding_length(config.hidden_size)
            writer.add_block_count(config.num_hidden_layers)
            writer.add_feed_forward_length(config.intermediate_size)
            writer.add_head_count(config.num_attention_heads)
            writer.add_head_count_kv(config.num_key_value_heads)
            writer.add_key_length(config.head_dim)
            writer.add_value_length(config.head_dim)
            writer.add_layer_norm_rms_eps(config.rms_norm_eps)
            writer.add_rope_freq_base(config.rope_parameters["rope_theta"])
            writer.add_sliding_window(config.sliding_window)
            writer.add_attn_logit_softcapping(config.attn_logit_softcapping)
            writer.add_final_logit_softcapping(config.final_logit_softcapping)
            writer.add_token_list([f"t{i}" for i in range(config.vocab_size)])
            writer.add_bos_token_id(config.bos_token_id)
            writer.add_eos_token_id(config.eos_token_id)
            writer.add_pad_token_id(config.pad_token_id)

            hf_to_gguf = {
                "model.embed_tokens.weight": "token_embd.weight",
                "model.norm.weight": "output_norm.weight",
            }
            for i in range(config.num_hidden_layers):
                hf_to_gguf.update(
                    {
                        f"model.layers.{i}.input_layernorm.weight": f"blk.{i}.attn_norm.weight",
                        f"model.layers.{i}.post_attention_layernorm.weight": f"blk.{i}.post_attention_norm.weight",
                        f"model.layers.{i}.pre_feedforward_layernorm.weight": f"blk.{i}.ffn_norm.weight",
                        f"model.layers.{i}.post_feedforward_layernorm.weight": f"blk.{i}.post_ffw_norm.weight",
                        f"model.layers.{i}.self_attn.q_proj.weight": f"blk.{i}.attn_q.weight",
                        f"model.layers.{i}.self_attn.k_proj.weight": f"blk.{i}.attn_k.weight",
                        f"model.layers.{i}.self_attn.v_proj.weight": f"blk.{i}.attn_v.weight",
                        f"model.layers.{i}.self_attn.o_proj.weight": f"blk.{i}.attn_output.weight",
                        f"model.layers.{i}.mlp.gate_proj.weight": f"blk.{i}.ffn_gate.weight",
                        f"model.layers.{i}.mlp.up_proj.weight": f"blk.{i}.ffn_up.weight",
                        f"model.layers.{i}.mlp.down_proj.weight": f"blk.{i}.ffn_down.weight",
                    }
                )

            for hf_name, tensor in ref_model.state_dict().items():
                if hf_name == "lm_head.weight":
                    continue
                arr = tensor.detach().cpu().float().numpy()
                if hf_name.endswith("norm.weight"):
                    arr = arr + 1.0
                gguf_name = hf_to_gguf[hf_name]
                if quantize_q8 and arr.ndim == 2:
                    q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
                    writer.add_tensor(gguf_name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
                else:
                    writer.add_tensor(gguf_name, arr.astype(np.float32))

            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()

        class CpuStandInKernel:
            def supports(self, ggml_type):
                return ggml_type == GGML_Q8_0

            def mul_mat_vec(self, weight, x, ggml_type, out_features):
                w = dequantize(weight, ggml_type, torch.float32).reshape(out_features, -1)
                return x.float() @ w.t()

        with tempfile.TemporaryDirectory() as tmpdir:
            write_gguf(f"{tmpdir}/tiny-f32.gguf", quantize_q8=False)
            write_gguf(f"{tmpdir}/tiny-q8_0.gguf", quantize_q8=True)

            loaded_f32, info = Gemma2ForCausalLM.from_pretrained(
                tmpdir, gguf_file="tiny-f32.gguf", output_loading_info=True
            )
            self.assertEqual(info["missing_keys"], set())
            self.assertEqual(info["unexpected_keys"], set())
            self.assertEqual(info["mismatched_keys"], set())
            for name, expected in ref_model.state_dict().items():
                tol = 1e-6 if name.endswith("norm.weight") else 0.0
                torch.testing.assert_close(loaded_f32.state_dict()[name], expected, atol=tol, rtol=tol)

            input_ids = torch.tensor([[1, 5, 12, 3, 27, 8]])
            with torch.inference_mode():
                torch.testing.assert_close(
                    loaded_f32(input_ids).logits, ref_model(input_ids).logits, atol=1e-5, rtol=1e-5
                )

            with unittest.mock.patch("transformers.integrations.gguf.kernels.get_gguf_kernel", return_value=False):
                dequant_q8 = Gemma2ForCausalLM.from_pretrained(
                    tmpdir,
                    gguf_file="tiny-q8_0.gguf",
                    quantization_config=GgufConfig(dequantize=True),
                    attn_implementation="eager",
                ).eval()

            standin = CpuStandInKernel()
            with (
                unittest.mock.patch("transformers.quantizers.quantizer_gguf.get_gguf_kernel", return_value=standin),
                unittest.mock.patch("transformers.integrations.gguf.kernels.get_gguf_kernel", return_value=standin),
                unittest.mock.patch("transformers.integrations.gguf.kernels._gguf_kernel", standin),
            ):
                packed_q8 = Gemma2ForCausalLM.from_pretrained(
                    tmpdir, gguf_file="tiny-q8_0.gguf", attn_implementation="eager"
                ).eval()
                packed_linears = [m for m in packed_q8.modules() if isinstance(m, GgufLinear)]
                self.assertEqual(len(packed_linears), 7 * config.num_hidden_layers)
                self.assertIs(type(packed_q8.lm_head), nn.Linear)
                self.assertIs(packed_q8.lm_head.weight, packed_q8.model.embed_tokens.weight)
                with torch.inference_mode():
                    for ids in (input_ids, input_ids[:, :1]):
                        torch.testing.assert_close(packed_q8(ids).logits, dequant_q8(ids).logits, atol=1e-5, rtol=1e-5)


@slow
class Lfm2GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "LiquidAI/LFM2.5-230M-GGUF"
    quantized_gguf_file = "LFM2.5-230M-Q4_K_M.gguf"
    reference_repo = "LiquidAI/LFM2.5-230M"


@slow
class Qwen3GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/Qwen3-0.6B-GGUF"
    quantized_gguf_file = "Qwen3-0.6B-Q8_0.gguf"
    reference_repo = "Qwen/Qwen3-0.6B"


@slow
class LlamaGgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/Llama-3.1-8B-Instruct-GGUF"
    quantized_gguf_file = "Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    reference_repo = "meta-llama/Llama-3.1-8B-Instruct"


@slow
class Qwen25GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "Qwen/Qwen2.5-7B-Instruct-GGUF"
    quantized_gguf_file = "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
    reference_repo = "Qwen/Qwen2.5-7B-Instruct"


@slow
class MistralGgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    """Tekken: byte-level, and written as `llama` like the sentencepiece Mistrals before it."""

    gguf_repo = "bartowski/Ministral-8B-Instruct-2410-GGUF"
    quantized_gguf_file = "Ministral-8B-Instruct-2410-Q4_K_M.gguf"
    reference_repo = "mistralai/Ministral-8B-Instruct-2410"


@slow
class TinyLlamaGgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    """The sentencepiece side of `llama`, which the Mistral case covered until it went byte-level."""

    gguf_repo = "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF"
    quantized_gguf_file = "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    reference_repo = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


@slow
class Phi3GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "bartowski/Phi-3.5-mini-instruct-GGUF"
    quantized_gguf_file = "Phi-3.5-mini-instruct-Q4_K_M.gguf"
    reference_repo = "microsoft/Phi-3.5-mini-instruct"


@slow
class T5GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "Felladrin/gguf-LaMini-Flan-T5-248M"
    quantized_gguf_file = "LaMini-Flan-T5-248M.Q8_0.gguf"
    reference_repo = "MBZUAI/LaMini-Flan-T5-248M"


@slow
class Gemma4GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    """`tokenizer.ggml.model = "gemma4"`: a tokenizer type of its own, and a BPE carrying its own merges."""

    gguf_repo = "unsloth/gemma-4-E4B-it-GGUF"
    quantized_gguf_file = "gemma-4-E4B-it-Q4_K_M.gguf"
    reference_repo = "google/gemma-4-E4B-it"


@slow
class FlanT5GgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    """A second T5, to keep the `[PAD...]` -> `<extra_id_...>` renaming honest."""

    gguf_repo = "Felladrin/gguf-flan-t5-small"
    quantized_gguf_file = "flan-t5-small.Q8_0.gguf"
    reference_repo = "google/flan-t5-small"


@slow
class GemmaGgufTokenizerTest(GgufTokenizerTesterMixin, unittest.TestCase):
    gguf_repo = "unsloth/gemma-3-1b-it-GGUF"
    quantized_gguf_file = "gemma-3-1b-it-Q4_K_M.gguf"
    reference_repo = "google/gemma-3-1b-it"
