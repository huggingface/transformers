import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast, QwenAudioJevProcessor
from transformers.models.qwen_audio_jev.protocol import DECISION_TOKEN, decision_token_id


class QwenAudioJevProcessorTest(unittest.TestCase):
    def test_marker_must_have_its_own_trained_id(self):
        backend = Tokenizer(WordLevel({"[UNK]": 0, DECISION_TOKEN: 1}, unk_token="[UNK]"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        self.assertEqual(decision_token_id(tokenizer), 1)
        for token in ["not-in-vocab", "[UNK]"]:
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "one trained token"):
                decision_token_id(tokenizer, token)

    def test_window_token_count_survives_local_roundtrip(self):
        backend = Tokenizer(WordLevel({"[UNK]": 0, DECISION_TOKEN: 1}, unk_token="[UNK]"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        with tempfile.TemporaryDirectory() as tmp:
            filters = Path(tmp) / "filters.npz"
            filters.touch()  # Packing geometry does not invoke the audio frontend.
            processor = QwenAudioJevProcessor(tokenizer, filters, max_length=61, window_size=9, audio_downsample=4)
            saved = Path(tmp) / "processor"
            processor.save_pretrained(saved)
            recovered = QwenAudioJevProcessor.from_pretrained(saved, local_files_only=True)
            self.assertEqual(recovered.max_length, 61)
            self.assertEqual(recovered.decision_token_id, 1)
            self.assertEqual([recovered._audio_token_count(n) for n in [8, 9, 10]], [2, 3, 4])
