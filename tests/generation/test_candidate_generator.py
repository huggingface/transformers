import gc
import unittest
import weakref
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
    set_seed,
)
from transformers.generation.candidate_generator import (
    AssistantToTargetTranslator,
    AssistantVocabTranslatorCache,
    PromptLookupCandidateGenerator,
    UniversalSpeculativeDecodingGenerator,
)
from transformers.generation.logits_process import (
    LogitNormalization,
    LogitsProcessorList,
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
class TestAssistedDecodingContinueFromCache(unittest.TestCase):
    """Regression tests: with a non-empty cache, only the tokens that are not cached yet must be processed."""

    @classmethod
    def setUpClass(cls):
        set_seed(0)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            eos_token_id=None,
            pad_token_id=0,
            num_mtp_layers=2,
            # Use eager to be able to return the attentions
            attn_implementation="eager",
        )
        cls.model = LlamaForCausalLM(config).to(torch_device).eval()
        cls.mtp_model = MtpModel(cls.model, num_mtp_layers=2).to(torch_device).eval()
        assistant = LlamaForCausalLM(config).to(torch_device).eval()
        dflash_config = MuseGlimmerAssistantConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            block_size=4,
            mask_token_id=0,
            target_layer_ids=[0, 1],
        )
        dflash_assistant = MuseGlimmerAssistantModel(dflash_config).to(torch_device).eval()
        cls.assisted_kwargs = {
            "prompt_lookup": {"prompt_lookup_num_tokens": 3},
            "assistant_model": {"assistant_model": assistant},
            "mtp": {"use_mtp": True},
            "dflash": {"assistant_model": dflash_assistant, "speculation_type": "dflash"},
        }

    def _generate(self, input_ids, attention_mask, **kwargs):
        with patch.object(MtpModel, "from_pretrained", return_value=self.mtp_model):
            return self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                max_new_tokens=8,
                return_dict_in_generate=True,
                **kwargs,
            )

    def test_matches_greedy_search(self):
        # The repeated tokens make prompt lookup draft candidates in the first forward as well
        first_turn = torch.tensor([[5, 6, 7, 8, 9, 5, 6, 7]], device=torch_device)
        second_turn = torch.tensor([[10, 11, 5, 6]], device=torch_device)

        for name, assisted_kwargs in self.assisted_kwargs.items():
            for num_padding in (0, 2):
                for only_new_tokens in (False, True):
                    with self.subTest(name=name, num_padding=num_padding, only_new_tokens=only_new_tokens):
                        mask = torch.ones_like(first_turn)
                        mask[:, :num_padding] = 0
                        first_output = self._generate(first_turn, mask)
                        input_ids = torch.cat([first_output.sequences, second_turn], dim=-1)
                        mask = torch.nn.functional.pad(mask, (0, input_ids.shape[1] - mask.shape[1]), value=1)
                        expected = self._generate(input_ids, mask, use_cache=False).sequences[:, -8:]

                        cache = first_output.cache
                        if only_new_tokens:
                            input_ids = input_ids[:, cache.get_seq_length() :]
                        output = self._generate(input_ids, mask, cache=cache, **assisted_kwargs)

                        self.assertListEqual(output.sequences[:, -8:].tolist(), expected.tolist())
                        # Everything but the last generated token, without duplicates
                        self.assertEqual(output.cache.get_seq_length(), mask.shape[1] + 7)

    def test_dflash_mask_matches_assistant_cache(self):
        # The assistant only sees the tokens that were not cached, so the padding of the first turn must not hide them
        first_turn = torch.tensor([[0, 0, 5, 6, 7, 8]], device=torch_device)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1]], device=torch_device)
        first_output = self._generate(first_turn, mask)
        input_ids = torch.cat([first_output.sequences, torch.tensor([[10, 11]], device=torch_device)], dim=-1)
        mask = torch.nn.functional.pad(mask, (0, input_ids.shape[1] - mask.shape[1]), value=1)

        kwargs = self.assisted_kwargs["dflash"]
        assistant = kwargs["assistant_model"]
        original_forward = assistant.forward
        mask_lengths, expected_lengths = [], []

        def forward(**forward_kwargs):
            # `position_ids` covers the new context and the drafted block
            expected_lengths.append(forward_kwargs["cache"].get_seq_length() + forward_kwargs["position_ids"].shape[1])
            mask_lengths.append(forward_kwargs["attention_mask"].shape[1])
            self.assertTrue(forward_kwargs["attention_mask"].all())
            return original_forward(**forward_kwargs)

        with patch.object(assistant, "forward", forward):
            self._generate(input_ids, mask, cache=first_output.cache, **kwargs)
        self.assertGreater(len(mask_lengths), 1)
        self.assertListEqual(mask_lengths, expected_lengths)

    def test_output_shapes_match_greedy_search(self):
        first_turn = torch.tensor([[5, 6, 7, 8, 9, 5, 6, 7]], device=torch_device)
        second_turn = torch.tensor([[10, 11, 5, 6]], device=torch_device)
        outputs = {}
        for name in ("greedy", "prompt_lookup", "assistant_model"):
            first_output = self._generate(first_turn, torch.ones_like(first_turn))
            input_ids = torch.cat([first_output.sequences, second_turn], dim=-1)
            outputs[name] = self._generate(
                input_ids,
                torch.ones_like(input_ids),
                cache=first_output.cache,
                output_attentions=True,
                output_hidden_states=True,
                **self.assisted_kwargs.get(name, {}),
            )

        for name in ("prompt_lookup", "assistant_model"):
            for key in ("attentions", "hidden_states"):
                with self.subTest(name=name, key=key):
                    shapes = [[x.shape for x in step] for step in outputs[name][key]]
                    expected_shapes = [[x.shape for x in step] for step in outputs["greedy"][key]]
                    self.assertListEqual(shapes, expected_shapes)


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
