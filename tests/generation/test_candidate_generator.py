import gc
import unittest
import weakref
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import torch
from parameterized import parameterized

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LlamaConfig,
    LlamaForCausalLM,
    pipeline,
)
from transformers.generation.candidate_generator import (
    AssistantToTargetTranslator,
    AssistantVocabTranslatorCache,
    DFlashTokenCandidateGenerator,
    PromptLookupCandidateGenerator,
    UniversalSpeculativeDecodingGenerator,
)
from transformers.generation.logits_process import (
    LogitNormalization,
    LogitsProcessor,
    LogitsProcessorList,
    NoRepeatNGramLogitsProcessor,
    SuppressTokensLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)
from transformers.modeling_layers import MtpModel
from transformers.models.muse_glimmer_assistant import (
    MuseGlimmerAssistantConfig,
    MuseGlimmerAssistantModel,
)
from transformers.testing_utils import require_torch, torch_device


@require_torch
class TestAssistantToTargetTranslator(unittest.TestCase):
    def setUp(self):
        # Create mock tokenizers with predefined vocabularies
        self.target_tokenizer = MagicMock()
        self.assistant_tokenizer = MagicMock()
        self.assistant_model = MagicMock(device=torch_device)

        # Define mock vocabularies for the tokenizers
        self.target_vocab = {"hello": 0, "world": 1, "foo": 2, "bar": 3}
        self.assistant_vocab = {"hello": 0, "world": 1, "foo": 2, "baz": 4}

        self.target_tokenizer.get_vocab.return_value = self.target_vocab
        self.assistant_tokenizer.get_vocab.return_value = self.assistant_vocab
        self.target_vocab_size = 6

        # Instantiate the class under test
        self.translator = AssistantToTargetTranslator(
            target_tokenizer=self.target_tokenizer,
            assistant_tokenizer=self.assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )

    def test_get_assistant_to_target_input_ids(self):
        """Test the mapping from assistant tokens to target tokens."""
        expected_mapping = [0, 1, 2, self.translator.SUPPRESS_TOKEN_ID, self.translator.SUPPRESS_TOKEN_ID]
        actual_mapping = self.translator._assistant_to_target_input_ids.tolist()
        self.assertEqual(actual_mapping, expected_mapping)

    def test_get_suppress_input_ids(self):
        """Test the suppression of assistant input IDs not present in the target vocabulary."""
        expected_suppress_ids = [3, 4]
        actual_suppress_ids = self.translator._get_suppress_input_ids().tolist()
        self.assertEqual(actual_suppress_ids, expected_suppress_ids)

    def test_get_target_ids(self):
        """Test the translation of assistant candidate IDs to target candidate IDs."""
        assistant_input_ids = torch.LongTensor([[0, 1, 2]]).to(
            self.assistant_model.device
        )  # 'hello world foo' in assistant tokenizer
        target_input_ids = torch.LongTensor([[0, 1, 2]]).to(
            self.assistant_model.device
        )  # 'hello world foo' in target tokenizer
        assistant_candidate_ids = torch.LongTensor([[0, 1, 2, 4]]).to(
            self.assistant_model.device
        )  # 'hello world foo baz' in assistant tokenizer

        expected_target_ids = torch.LongTensor(
            [[0, 1, 2, self.translator.SUPPRESS_TOKEN_ID]]
        ).to(
            self.assistant_model.device
        )  # 'hello world foo baz' in target tokenizer (baz is mapped to self.translator.suppress_tokens_id since it does not exist in target vocab)

        actual_target_ids = self.translator.get_target_ids(
            assistant_input_ids, target_input_ids, assistant_candidate_ids
        )
        self.assertTrue(torch.equal(actual_target_ids, expected_target_ids))

    def test_get_target_logits(self):
        """Test the conversion of assistant logits to target logits."""
        # Assistant logits for IDs 0, 1, 2
        assistant_logits = torch.FloatTensor([[[0.1, 0.2, 0.3, 0.4, self.translator.FILTER_VALUE]]]).to(
            self.assistant_model.device
        )  # Shape (1, 1, 5)

        # Expected target logits (target_vocab_size = 4)
        expected_target_logits = torch.full((1, 1, self.target_vocab_size), self.translator.FILTER_VALUE).to(
            self.assistant_model.device
        )
        expected_target_logits[0, 0, 0] = 0.1  # 'hello'
        expected_target_logits[0, 0, 1] = 0.2  # 'world'
        expected_target_logits[0, 0, 2] = 0.3  # 'foo'
        # The 'bar' token in target vocab remains at -inf

        actual_target_logits = self.translator.get_target_logits(assistant_logits)
        self.assertTrue(torch.equal(actual_target_logits, expected_target_logits))


class MockTokenizer:
    """A simple mock tokenizer class that supports weak references."""

    def __init__(self, vocab=None):
        self._vocab = vocab or {}

    def get_vocab(self):
        return self._vocab

    def __call__(self, text, add_special_tokens=True):
        # Mock implementation of the __call__ method
        tokens = text.split()
        input_ids = [self._vocab.get(token, 0) for token in tokens]
        return {"input_ids": input_ids}


@require_torch
class TestAssistantVocabTranslatorCache(unittest.TestCase):
    def setUp(self):
        # Clear the cache before each test
        AssistantVocabTranslatorCache._cache.clear()
        # Create mock tokenizers with different vocabularies
        self.target_tokenizer = MockTokenizer({"hello": 0, "world": 1})
        self.assistant_tokenizer = MockTokenizer({"hello": 0, "world": 1, "foo": 2})
        self.other_target_tokenizer = MockTokenizer({"foo": 2, "bar": 3})
        self.other_assistant_tokenizer = MockTokenizer({"baz": 4, "qux": 5})
        self.assistant_model = MagicMock(device=torch_device)

        self.target_vocab_size = 6

    def test_same_instance_for_same_tokenizers(self):
        """Test that the same translator is returned for the same tokenizers."""
        translator1 = AssistantVocabTranslatorCache.get_translator(
            self.target_tokenizer,
            self.assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )
        translator2 = AssistantVocabTranslatorCache.get_translator(
            self.target_tokenizer,
            self.assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )
        self.assertIs(translator1, translator2, "Translators should be cached and identical")

    def test_different_instances_for_different_tokenizers(self):
        """Test that different tokenizers produce different translators."""
        translator1 = AssistantVocabTranslatorCache.get_translator(
            self.target_tokenizer,
            self.assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )
        translator2 = AssistantVocabTranslatorCache.get_translator(
            self.other_target_tokenizer,
            self.other_assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )
        self.assertIsNot(translator1, translator2, "Translators should differ for different tokenizers")

    def test_cache_with_weakref_key(self):
        """Ensure that the cache uses weak references as keys."""
        initial_cache_size = len(AssistantVocabTranslatorCache._cache)
        target_tokenizer = MockTokenizer({"hello": 0})
        assistant_tokenizer = MockTokenizer({"hello": 0})

        # Store translator in a local variable to avoid it being kept alive
        translator = AssistantVocabTranslatorCache.get_translator(
            target_tokenizer,
            assistant_tokenizer,
            target_vocab_size=self.target_vocab_size,
            assistant_model=self.assistant_model,
            assistant_prune_lm_head=False,
        )
        self.assertEqual(len(AssistantVocabTranslatorCache._cache), initial_cache_size + 1)

        # Delete all strong references
        del target_tokenizer
        del assistant_tokenizer
        del translator

        # Force garbage collection
        gc.collect()

        # Call cleanup to remove dead entries
        AssistantVocabTranslatorCache.cleanup()

        # The cache size remains increased due to strong references
        self.assertEqual(len(AssistantVocabTranslatorCache._cache), initial_cache_size + 1)

    def test_weakref_cache_cleanup(self):
        """Test that the cache cleans up translators when tokenizers are garbage collected."""

        def create_translator():
            target_tokenizer = MockTokenizer({"hello": 0})
            assistant_tokenizer = MockTokenizer({"hello": 0})
            translator = AssistantVocabTranslatorCache.get_translator(
                target_tokenizer,
                assistant_tokenizer,
                target_vocab_size=self.target_vocab_size,
                assistant_model=self.assistant_model,
                assistant_prune_lm_head=False,
            )
            # Create weak references before returning
            refs = (weakref.ref(translator), weakref.ref(target_tokenizer), weakref.ref(assistant_tokenizer))
            # Remove strong references inside the function
            del target_tokenizer
            del assistant_tokenizer
            del translator
            return refs

        translator_ref, target_ref, assistant_ref = create_translator()

        # Force garbage collection
        gc.collect()

        # Call cleanup to remove dead entries
        AssistantVocabTranslatorCache.cleanup()

        # The tokenizers and translator are not garbage collected due to strong references
        self.assertIsNotNone(target_ref(), "Target tokenizer should still be alive due to strong references")
        self.assertIsNotNone(assistant_ref(), "Assistant tokenizer should still be alive due to strong references")
        self.assertIsNotNone(translator_ref(), "Translator should still be alive due to strong references")


@require_torch
class TestUniversalSpeculativeDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target_name = "hf-internal-testing/tiny-random-LlamaForCausalLM"
        cls.assistant_name = "hf-internal-testing/tiny-random-PhiForCausalLM"

    def setUp(self):
        self.target_tokenizer = AutoTokenizer.from_pretrained(self.target_name)
        self.target_config = AutoConfig.from_pretrained(self.target_name)
        self.assistant_model = AutoModelForCausalLM.from_pretrained(self.assistant_name).to(torch_device)
        self.assistant_tokenizer = AutoTokenizer.from_pretrained(self.assistant_name)
        self.generation_config = GenerationConfig(max_length=20, min_length=0)

        # Ensure required tokens exist
        if self.target_tokenizer.pad_token_id is None:
            self.target_tokenizer.pad_token_id = self.target_tokenizer.eos_token_id
        if self.target_tokenizer.bos_token_id is None:
            self.target_tokenizer.bos_token_id = self.target_tokenizer.eos_token_id
        if self.assistant_tokenizer.pad_token_id is None:
            self.assistant_tokenizer.pad_token_id = self.assistant_tokenizer.eos_token_id
        if self.assistant_tokenizer.bos_token_id is None:
            self.assistant_tokenizer.bos_token_id = self.assistant_tokenizer.eos_token_id

        self.input_ids = torch.tensor([[1, 2, 3]]).to(torch_device)
        self.model_kwargs = {
            "attention_mask": torch.ones_like(self.input_ids).to(torch_device),
        }
        atm_translator = AssistantVocabTranslatorCache.get_translator(
            target_tokenizer=self.target_tokenizer,
            assistant_tokenizer=self.assistant_tokenizer,
            assistant_model=self.assistant_model,
            target_vocab_size=self.target_config.vocab_size,
        )
        self.generator = UniversalSpeculativeDecodingGenerator(
            input_ids=self.input_ids,
            assistant_model=self.assistant_model,
            target_tokenizer=self.target_tokenizer,
            assistant_tokenizer=self.assistant_tokenizer,
            generation_config=self.generation_config,
            model_kwargs=self.model_kwargs,
            atm_translator=atm_translator,
        )

    def test_basic_generation(self):
        """Test basic speculative decoding works"""
        input_text = "The quick brown fox"
        input_ids = self.target_tokenizer.encode(input_text, return_tensors="pt")
        self.generator.input_ids = input_ids
        candidates, scores = self.generator.get_candidates(input_ids)

        self.assertIsNotNone(candidates)
        self.assertIsNotNone(scores)
        self.assertTrue(torch.is_tensor(candidates))
        self.assertTrue(torch.is_tensor(scores))

    def test_mismatched_vocabularies(self):
        """Test handling of mismatched vocabularies between models"""
        # Create input with tokens present in main but not assistant vocab
        # Find a token that is not in the assistant tokenizer but in
        # the main tokenizer.
        missing_token = next(
            token
            for token in self.target_tokenizer.get_vocab()
            if token not in self.assistant_tokenizer.get_vocab()
            and token not in self.target_tokenizer.all_special_tokens
            and "reserved_" not in token
        )
        input_ids = torch.tensor([[self.target_tokenizer.convert_tokens_to_ids(missing_token)]])
        self.generator.input_ids = input_ids
        candidates, _ = self.generator.get_candidates(input_ids)
        self.assertIsNotNone(candidates)

    def test_speculation_depth(self):
        """Test different speculation depths"""
        input_ids = self.target_tokenizer.encode("Test text", return_tensors="pt")
        self.generator.input_ids = input_ids

        for depth in [1, 8, 17]:
            self.generator.num_assistant_tokens = depth
            candidates, _ = self.generator.get_candidates(input_ids)
            self.assertLessEqual(candidates.shape[1] - input_ids.shape[1], depth)

    def test_device_consistency(self):
        """Test handling of inputs on different devices"""
        input_ids = torch.tensor([[1, 2, 3]]).to(torch_device)
        self.generator.input_ids = input_ids
        candidates, _ = self.generator.get_candidates(input_ids)
        self.assertEqual(candidates.device, input_ids.device)

    def test_usd_vs_vanilla_sampling(cls):
        """Test that USD matches vanilla sampling with temperature set to nearly 0"""
        prompt = "Test text"

        pipe_vanilla = pipeline(
            "text-generation",
            model=cls.target_name,
        )
        pipe_vanilla_output = pipe_vanilla(prompt, max_new_tokens=5, do_sample=False)
        vanilla_text = pipe_vanilla_output[0]["generated_text"]

        pipe_usd = pipeline(
            "text-generation",
            model=cls.target_name,
            assistant_model=cls.assistant_name,
        )
        pipe_usd_output = pipe_usd(prompt, max_new_tokens=5, do_sample=True, temperature=1e-9)  # Nearly 0 temperature
        usd_text = pipe_usd_output[0]["generated_text"]

        # Assert that the outputs match
        cls.assertEqual(usd_text, vanilla_text)

    @parameterized.expand([False, True])
    def test_assistant_cache_rollback_with_different_tokenizers(self, do_sample: bool):
        """
        With different tokenizers (UAD with greedy decoding, USD with sampling), the assistant cache keeps at most the
        common prefix of the previous draft and the new assistant input, counted in assistant tokens, and the output
        matches greedy decoding.
        """
        model = AutoModelForCausalLM.from_pretrained(self.target_name).to(torch_device)
        inputs = self.target_tokenizer("Hugging Face is an open-source company", return_tensors="pt").to(torch_device)
        expected = model.generate(**inputs, max_new_tokens=30, do_sample=False)

        generation_kwargs = {"do_sample": do_sample}
        if do_sample:
            generation_kwargs["top_k"] = 1

        # USD prunes the assistant's LM head in place, and keeps its translator per pair of tokenizers
        assistant_model = AutoModelForCausalLM.from_pretrained(self.assistant_name).to(torch_device)
        assistant_tokenizer = AutoTokenizer.from_pretrained(self.assistant_name)

        assistant_generate = assistant_model.generate
        drafts = []

        def new_generate(*args, **kwargs):
            cache, input_ids = kwargs.get("cache"), kwargs["input_ids"]
            if cache is not None:
                # The cache holds all the ids of the previous draft but the last one
                cached_ids = drafts[-1][0, :-1]
                length = min(cached_ids.shape[-1], input_ids.shape[-1] - 1)
                num_common = int((cached_ids[:length] == input_ids[0, :length]).long().cumprod(-1).sum())
                self.assertLessEqual(cache.get_seq_length(), num_common)
            output = assistant_generate(*args, **kwargs)
            drafts.append(output.sequences)
            return output

        assistant_model.generate = new_generate
        output = model.generate(
            **inputs,
            max_new_tokens=30,
            assistant_model=assistant_model,
            tokenizer=self.target_tokenizer,
            assistant_tokenizer=assistant_tokenizer,
            **generation_kwargs,
        )
        self.assertGreater(len(drafts), 1)
        self.assertTrue(torch.equal(output, expected))


@require_torch
class TestCandidateGeneratorStaticCacheMaxLength(unittest.TestCase):
    @staticmethod
    def _build_tiny_llama(num_mtp_layers: int | None = None) -> LlamaForCausalLM:
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            eos_token_id=None,
            pad_token_id=0,
        )
        if num_mtp_layers is not None:
            config.num_mtp_layers = num_mtp_layers
        return LlamaForCausalLM(config).to(torch_device).eval()

    def test_mtp_static_cache_near_max_length(self):
        """Regression test: MTPCandidateGenerator must not exceed max_length - 1 with StaticCache."""
        model = self._build_tiny_llama(num_mtp_layers=3)
        mtp_model = MtpModel(model, num_mtp_layers=3).to(torch_device).eval()
        # Prompt length 8 with max_new_tokens in (4, 5) forces multiple capped drafting rounds
        # (0 < max_new_tokens < num_mtp_layers=3) and exercises cache rollback on n_matches == 0.
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=int, device=torch_device)

        for max_new_tokens in (4, 5):
            with self.subTest(max_new_tokens=max_new_tokens):
                greedy = model.generate(input_ids, do_sample=False, max_new_tokens=max_new_tokens)
                with patch.object(MtpModel, "from_pretrained", return_value=mtp_model):
                    out_dynamic = model.generate(
                        input_ids,
                        use_mtp=True,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        cache_implementation="dynamic",
                    )
                    out_static = model.generate(
                        input_ids,
                        use_mtp=True,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        cache_implementation="static",
                    )

                self.assertEqual(out_static.shape, (1, input_ids.shape[1] + max_new_tokens))
                self.assertTrue(torch.equal(out_static, out_dynamic))
                self.assertTrue(torch.equal(out_static, greedy))

        # Also verify sampling + logits_processor (speculative sampling requires matching candidate_logits length).
        with patch.object(MtpModel, "from_pretrained", return_value=mtp_model):
            out_sample_static = model.generate(
                input_ids,
                use_mtp=True,
                do_sample=True,
                repetition_penalty=1.2,
                max_new_tokens=4,
                cache_implementation="static",
            )
        self.assertEqual(out_sample_static.shape, (1, input_ids.shape[1] + 4))

    def test_dflash_static_cache_near_max_length(self):
        """Regression test: DFlashTokenCandidateGenerator must not exceed max_length - 1 with StaticCache."""
        model = self._build_tiny_llama()
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=int, device=torch_device)

        for block_size in (2, 4, 8):
            with self.subTest(block_size=block_size):
                torch.manual_seed(2)
                assistant_config = MuseGlimmerAssistantConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    head_dim=8,
                    block_size=block_size,
                    mask_token_id=0,
                    target_layer_ids=[0, 1],
                )
                assistant = MuseGlimmerAssistantModel(assistant_config).to(torch_device).eval()

                greedy = model.generate(input_ids, do_sample=False, max_new_tokens=5)
                out_dynamic = model.generate(
                    input_ids,
                    assistant_model=assistant,
                    speculation_type="dflash",
                    do_sample=False,
                    max_new_tokens=5,
                    cache_implementation="dynamic",
                )
                out_static = model.generate(
                    input_ids,
                    assistant_model=assistant,
                    speculation_type="dflash",
                    do_sample=False,
                    max_new_tokens=5,
                    cache_implementation="static",
                )

                self.assertEqual(out_static.shape, (1, input_ids.shape[1] + 5))
                self.assertTrue(torch.equal(out_static, out_dynamic))
                self.assertTrue(torch.equal(out_static, greedy))

                out_sample_static = model.generate(
                    input_ids,
                    assistant_model=assistant,
                    speculation_type="dflash",
                    do_sample=True,
                    repetition_penalty=1.2,
                    max_new_tokens=5,
                    cache_implementation="static",
                )
                self.assertEqual(out_sample_static.shape, (1, input_ids.shape[1] + 5))

    def test_prompt_lookup_drafts_within_max_length(self):
        """Regression test: PromptLookupCandidateGenerator must not draft past max_length - 1."""
        # The trailing [1, 2] matches at the start, so the continuation [3, 1, 2, 3, 1] is available
        input_ids = torch.tensor([[1, 2, 3, 1, 2, 3, 1, 2]], device=torch_device)
        for max_length, expected_drafted in ((9, 0), (10, 1), (12, 3), (20, 5)):
            with self.subTest(max_length=max_length):
                generator = PromptLookupCandidateGenerator(num_output_tokens=5, max_length=max_length)
                candidate_ids, _ = generator.get_candidates(input_ids)
                self.assertEqual(candidate_ids.shape[1] - input_ids.shape[1], expected_drafted)


@require_torch
class TestAssistedCandidateGeneratorLogitsProcessors(unittest.TestCase):
    def test_assistant_applies_processors_once(self):
        """With `do_sample=True`, the assistant's `generate` call rebuilds the sampling-specific logits processors,
        but will have them already in `self.logits_processors`, so they must not be applied twice."""
        config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=32, num_hidden_layers=1)
        model = LlamaForCausalLM(config).to(torch_device).eval()
        assistant = LlamaForCausalLM(config).to(torch_device).eval()
        input_ids = torch.randint(1, 32, (1, 5), device=torch_device)

        counter = []
        original_call = LogitsProcessorList.__call__

        def patched_call(self, input_ids, scores, **kwargs):
            counter.append([type(processor) for processor in self])
            return original_call(self, input_ids, scores, **kwargs)

        with patch.object(LogitsProcessorList, "__call__", patched_call):
            model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                assistant_model=assistant,
                do_sample=True,
                temperature=0.5,
                top_k=10,
                top_p=0.9,
                renormalize_logits=True,
                max_new_tokens=6,
            )
        # They must have called only once for each `generate` call of the assistant
        for processor_cls in (TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper, LogitNormalization):
            self.assertTrue(all(called_processors.count(processor_cls) == 1 for called_processors in counter))


@require_torch
class TestBatchedLogitsProcessorsAssistedDecoding(unittest.TestCase):
    @staticmethod
    def _build_tiny_llama() -> LlamaForCausalLM:
        return TestCandidateGeneratorStaticCacheMaxLength._build_tiny_llama()

    @staticmethod
    def _build_tiny_dflash_assistant(block_size: int = 4) -> MuseGlimmerAssistantModel:
        assistant_config = MuseGlimmerAssistantConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            block_size=block_size,
            mask_token_id=0,
            target_layer_ids=[0, 1],
        )
        return MuseGlimmerAssistantModel(assistant_config).to(torch_device).eval()

    @staticmethod
    @contextmanager
    def _record_logits_processor_ndims():
        recorded_ndims = []
        original_call = LogitsProcessorList.__call__

        def spy_call(self_list, ids, scores, **kwargs):
            recorded_ndims.append(scores.ndim)
            return original_call(self_list, ids, scores, **kwargs)

        with patch.object(LogitsProcessorList, "__call__", spy_call):
            yield recorded_ndims

    def test_dflash_batched_logits_processor_equivalence(self):
        torch.manual_seed(0)
        model = self._build_tiny_llama()
        assistant = self._build_tiny_dflash_assistant(block_size=4)
        input_ids = torch.tensor([[1, 2, 3, 4]], device=torch_device)
        model_kwargs = {
            "attention_mask": torch.ones_like(input_ids),
            "position_ids": torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0),
        }
        with torch.no_grad():
            outputs = model.model(input_ids=input_ids, output_hidden_states=True)

        processors = LogitsProcessorList([TemperatureLogitsWarper(0.7), TopKLogitsWarper(10), TopPLogitsWarper(0.9)])
        gen_config = GenerationConfig(max_length=12, do_sample=False)

        # Batched fast path
        batched_gen = DFlashTokenCandidateGenerator(
            assistant_model=assistant,
            main_model_input_embeddings=model.get_input_embeddings(),
            main_model_output_embeddings=model.get_output_embeddings(),
            generation_config=gen_config,
            logits_processor=processors,
        )
        with torch.no_grad(), self._record_logits_processor_ndims() as recorded_ndims:
            batched_ids, batched_logits = batched_gen.get_candidates(
                input_ids,
                model_kwargs=model_kwargs,
                model_outputs=outputs,
                is_first_iteration=False,
                n_last_matches=0,
            )

        self.assertEqual(recorded_ndims, [3])

        # Force sequential fallback via a non-batched wrapper for reference comparison
        seq_gen = DFlashTokenCandidateGenerator(
            assistant_model=assistant,
            main_model_input_embeddings=model.get_input_embeddings(),
            main_model_output_embeddings=model.get_output_embeddings(),
            generation_config=gen_config,
            logits_processor=processors,
        )
        with (
            torch.no_grad(),
            patch.object(LogitsProcessorList, "supports_batched_scores", property(lambda _self: False)),
        ):
            seq_ids, seq_logits = seq_gen.get_candidates(
                input_ids,
                model_kwargs=model_kwargs,
                model_outputs=outputs,
                is_first_iteration=False,
                n_last_matches=0,
            )

        self.assertTrue(torch.equal(batched_ids, seq_ids))
        torch.testing.assert_close(batched_logits, seq_logits, equal_nan=True)

        # Also verify end-to-end sampling path runs cleanly
        sampled_out = model.generate(
            input_ids,
            assistant_model=assistant,
            speculation_type="dflash",
            do_sample=True,
            temperature=0.7,
            top_k=10,
            top_p=0.9,
            max_new_tokens=6,
        )
        self.assertEqual(sampled_out.shape, (1, input_ids.shape[1] + 6))

    def test_dflash_fallback_for_prefix_dependent_and_custom(self):
        class CustomProcessor(LogitsProcessor):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
                return scores

        torch.manual_seed(0)
        model = self._build_tiny_llama()
        assistant = self._build_tiny_dflash_assistant(block_size=4)
        input_ids = torch.tensor([[1, 2, 3, 4]], device=torch_device)

        for processor in (NoRepeatNGramLogitsProcessor(2), CustomProcessor()):
            with self.subTest(processor=type(processor).__name__):
                with self._record_logits_processor_ndims() as recorded_ndims:
                    out_dflash = model.generate(
                        input_ids,
                        assistant_model=assistant,
                        speculation_type="dflash",
                        do_sample=False,
                        logits_processor=LogitsProcessorList([processor]),
                        max_new_tokens=6,
                    )
                out_ref = model.generate(
                    input_ids,
                    do_sample=False,
                    logits_processor=LogitsProcessorList([processor]),
                    max_new_tokens=6,
                )
                self.assertTrue(len(recorded_ndims) > 0)
                self.assertTrue(all(ndim == 2 for ndim in recorded_ndims))
                self.assertTrue(torch.equal(out_dflash, out_ref))

    def test_prompt_lookup_batched_fast_path_and_fallback(self):
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 1, 2]], device=torch_device)

        # Fast path: SuppressTokensLogitsProcessor crops at token 4 with a single call
        pld_batched = PromptLookupCandidateGenerator(
            num_output_tokens=3,
            max_length=20,
            logits_processor=LogitsProcessorList([SuppressTokensLogitsProcessor([4], device=torch_device)]),
            vocab_size=64,
        )
        with self._record_logits_processor_ndims() as suppress_calls:
            cand_batched, _ = pld_batched.get_candidates(input_ids)
        self.assertEqual(suppress_calls, [2])
        self.assertTrue(torch.equal(cand_batched, torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3]], device=torch_device)))

        # Fast path hoisting: skip forbidden match 1 (token 4) and accept match 2 (tokens 3, 5, 1) with 1 total call
        multi_match_ids = torch.tensor([[1, 2, 4, 1, 2, 3, 5, 1, 2]], device=torch_device)
        with self._record_logits_processor_ndims() as hoisted_calls:
            cand_hoisted, _ = pld_batched.get_candidates(multi_match_ids)
        self.assertEqual(hoisted_calls, [2])
        self.assertTrue(
            torch.equal(cand_hoisted, torch.tensor([[1, 2, 4, 1, 2, 3, 5, 1, 2, 3, 5, 1]], device=torch_device))
        )

        # Fallback: NoRepeatNGramLogitsProcessor evaluates per match/candidate token
        pld_seq = PromptLookupCandidateGenerator(
            num_output_tokens=3,
            max_length=20,
            logits_processor=LogitsProcessorList([NoRepeatNGramLogitsProcessor(2)]),
            vocab_size=64,
        )
        with self._record_logits_processor_ndims() as ngram_calls:
            cand_seq, _ = pld_seq.get_candidates(input_ids)
        # Token 3 repeats bigram (2, 3), so both ngram_size=2 and ngram_size=1 reject it on the first step
        self.assertEqual(ngram_calls, [2, 2])
        self.assertTrue(torch.equal(cand_seq, input_ids))

        # Fallback: custom non-batched processor accepting all tokens is called once per candidate token
        class CustomProcessor(LogitsProcessor):
            def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
                return scores

        pld_custom = PromptLookupCandidateGenerator(
            num_output_tokens=3,
            max_length=20,
            logits_processor=LogitsProcessorList([CustomProcessor()]),
            vocab_size=64,
        )
        with self._record_logits_processor_ndims() as custom_calls:
            cand_custom, _ = pld_custom.get_candidates(input_ids)
        self.assertEqual(custom_calls, [2, 2, 2])
        self.assertTrue(torch.equal(cand_custom, torch.tensor([[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]], device=torch_device)))

    def test_assisted_decoding_verification_batched_and_fallback(self):
        torch.manual_seed(0)
        model = self._build_tiny_llama()
        assistant = self._build_tiny_llama()
        input_ids = torch.tensor([[1, 2, 3, 4]], device=torch_device)

        # Batched greedy verification with suppress_tokens
        with self._record_logits_processor_ndims() as batched_ndims:
            out_assisted = model.generate(
                input_ids,
                assistant_model=assistant,
                do_sample=False,
                suppress_tokens=[5, 6],
                max_new_tokens=6,
            )
        out_ref = model.generate(input_ids, do_sample=False, suppress_tokens=[5, 6], max_new_tokens=6)
        self.assertIn(3, batched_ndims)
        self.assertTrue(torch.equal(out_assisted, out_ref))

        # Batched sampled verification with temperature + top_k + top_p
        with self._record_logits_processor_ndims() as sample_ndims:
            out_sampled = model.generate(
                input_ids,
                assistant_model=assistant,
                do_sample=True,
                temperature=0.7,
                top_k=10,
                top_p=0.9,
                max_new_tokens=6,
            )
        self.assertIn(3, sample_ndims)
        self.assertEqual(out_sampled.shape, (1, input_ids.shape[1] + 6))

        # Fallback when a prefix-dependent processor (no_repeat_ngram_size) is present
        with self._record_logits_processor_ndims() as fallback_ndims:
            out_assisted_fb = model.generate(
                input_ids,
                assistant_model=assistant,
                do_sample=False,
                no_repeat_ngram_size=2,
                max_new_tokens=6,
            )
        out_ref_fb = model.generate(input_ids, do_sample=False, no_repeat_ngram_size=2, max_new_tokens=6)
        self.assertTrue(len(fallback_ndims) > 0)
        self.assertTrue(all(ndim == 2 for ndim in fallback_ndims))
        self.assertTrue(torch.equal(out_assisted_fb, out_ref_fb))
