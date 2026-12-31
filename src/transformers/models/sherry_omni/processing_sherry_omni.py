# SPDX-License-Identifier: Apache-2.0
import re

import numpy as np

from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessorMixin


_SPEECH_BOUNDARY = re.compile(r"[，。！？、；]|[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]{8}")
_TOOL_MARKUP = re.compile(r"</?(?:tool_call|tool_response|function|parameter)\b")


class SherryOmniProcessor(ProcessorMixin):
    """Expand each audio marker to the number of paired FastConformer frames."""

    def __init__(self, feature_extractor, tokenizer, speech_tokenizer, chat_template=None):
        super().__init__(feature_extractor, tokenizer, speech_tokenizer, chat_template=chat_template)
        self.audio_token = "<|audio_pad|>"
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)

    def speech_ids(self, prompt_ids, answer_ids, max_prefill=4096):
        """Retokenize the final user turn and visible answer in the speech vocabulary."""
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        answer = self.tokenizer.decode(answer_ids, skip_special_tokens=False)
        answer = answer.partition("<|im_end|>")[0].partition("<|endoftext|>")[0].strip()
        if prompt.rstrip().endswith("<think>") or answer.startswith("<think>"):
            _, end, answer = answer.partition("</think>")
            if not end:
                return [], 0
        if not answer.strip():
            return [], 0
        # A generation limit can cut the opening tag before the parser sees a complete call.
        last_tag = answer.rfind("<")
        if _TOOL_MARKUP.search(answer) or (last_tag >= 0 and "<tool_call>".startswith(answer[last_tag:])):
            return [], 0
        if any(tag in answer for tag in ("<think>", "</think>", "<|")):
            raise ValueError("No safe visible answer after reasoning")
        question = prompt.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
        if "<|" in question:
            question = ""
        # Reserve nine assistant rows (including the speaker) and both user delimiters.
        head = self.speech_tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
        tail = self.speech_tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        budget = max_prefill - len(head) - len(tail) - 9
        if budget < 0:
            raise ValueError("Insufficient Talker context for speech controls")
        context = self.speech_tokenizer.encode(question, add_special_tokens=False)
        user = head + context[max(0, len(context) - budget) :] + tail
        assistant = self.speech_tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        # Match the streaming Talker's stable BPE boundaries for unspaced scripts.
        text = " ".join(answer.split())
        visible = []
        start = 0
        for boundary in _SPEECH_BOUNDARY.finditer(text):
            visible.extend(self.speech_tokenizer.encode(text[start : boundary.end()], add_special_tokens=False))
            start = boundary.end()
        if start < len(text):
            visible.extend(self.speech_tokenizer.encode(text[start:], add_special_tokens=False))
        return user + assistant + visible, len(user)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "audio_features", "audio_mask", "audio_lengths"]

    def __call__(self, text=None, audio=None, sampling_rate=16000, return_tensors="pt", **kwargs):
        prompts = [text] if isinstance(text, str) else list(text or [])
        if not prompts:
            raise ValueError("Provide text with one placeholder for each audio clip")
        waves = [] if audio is None else list(audio) if isinstance(audio, (list, tuple)) else [audio]
        if waves and np.isscalar(waves[0]):
            waves = [np.asarray(waves)]
        if sum(p.count(self.audio_token) for p in prompts) != len(waves):
            raise ValueError("Expected one audio placeholder per clip")
        data = {}
        if waves:
            if sampling_rate != 16000 or any(
                np.ndim(x) != 1 or not 320 <= len(x) <= 480000 or not np.isfinite(x).all() for x in waves
            ):
                raise ValueError("Expected finite mono audio at 16 kHz, 20 ms to 30 seconds per clip")
            features = self.feature_extractor(waves, sampling_rate=sampling_rate, return_tensors="np")
            lengths = (features.attention_mask.sum(-1) + 15) // 16
            sizes = iter(lengths)
            prompts = [
                re.sub(re.escape(self.audio_token), lambda _: self.audio_token * int(next(sizes)), p) for p in prompts
            ]
            data.update(
                audio_features=features.input_features, audio_mask=features.attention_mask, audio_lengths=lengths
            )
        tokens = self.tokenizer(prompts, **kwargs)
        if waves and sum(row.count(self.audio_token_id) for row in tokens.input_ids) != lengths.sum():
            raise ValueError("Audio placeholder expansion was truncated or tokenized incorrectly")
        return BatchFeature(data={**tokens, **data}, tensor_type=return_tensors)


__all__ = ["SherryOmniProcessor"]
