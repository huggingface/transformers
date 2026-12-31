# Copyright 2026 The Qwen Team and the HuggingFace Inc. team. All rights reserved.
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
#
# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""Pack an unlabeled audio request with the HF checkpoint tokenizer and mel resources."""

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ...decision import parse_questions
from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessorMixin
from ...utils import auto_docstring
from ...utils.hub import cached_file
from ...utils.import_utils import requires
from ..auto.tokenization_auto import AutoTokenizer
from .protocol import bundle_for, decision_token_id, normalize_request


AUDIO_MARKER = re.compile(r"<\|FUNAUDIO:([^|]+)\|>")


@auto_docstring
class QwenAudioJevProcessor(ProcessorMixin):
    def __init__(self, tokenizer, mel_filters_path, max_length=2048, *, audio_downsample=8, window_size=6000):
        r"""
        mel_filters_path (`str` or `Path`):
            Local path to the checkpoint's mel filter bank.
        max_length (`int`, *optional*, defaults to 2048):
            Maximum packed prefix length, including audio placeholders.
        audio_downsample (`int`, *optional*, defaults to 8):
            Number of mel frames per decoder audio token within a window.
        window_size (`int`, *optional*, defaults to 6000):
            Maximum number of mel frames per acoustic encoder window.
        """
        self.tokenizer = tokenizer
        self.decision_token_id = decision_token_id(tokenizer)
        self.mel_filters_path = Path(mel_filters_path).resolve()
        self.max_length = max_length
        self.audio_downsample = audio_downsample
        self.window_size = window_size
        if not self.mel_filters_path.is_file():
            raise ValueError("HF Jev export is missing mel_filters.npz")
        self.frontend = None

    @classmethod
    def from_pretrained(cls, path, *, max_length=None, **kwargs):
        hub = {
            k: kwargs[k] for k in ("cache_dir", "revision", "subfolder", "token", "local_files_only") if k in kwargs
        }
        settings = cached_file(path, "processor_config.json", _raise_exceptions_for_missing_entries=False, **hub)
        settings = json.loads(Path(settings).read_text(encoding="utf-8")) if settings else {}
        if max_length is None:
            max_length = settings.get("max_length", 2048)
        kwargs["trust_remote_code"] = False
        tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
        filters = cached_file(path, "mel_filters.npz", **hub)
        if settings.get("processor_class") == cls.__name__ and "audio_downsample" in settings:
            return cls(
                tokenizer,
                filters,
                max_length,
                audio_downsample=settings["audio_downsample"],
                window_size=settings["window_size"],
            )
        config = json.loads(Path(cached_file(path, "config.json", **hub)).read_text(encoding="utf-8"))
        audio = config.get("audio_config") or {}
        tiny = config.get("variant") in ("tiny", "qwen-audio-3.1-jev-tiny")
        downsample = 4 * audio.get("adaptor_downsample_rate", 4 if tiny else 2)
        return cls(
            tokenizer, filters, max_length, audio_downsample=downsample, window_size=audio.get("window_size", 6000)
        )

    def save_pretrained(self, save_directory, **kwargs):
        if kwargs:
            raise ValueError("Processor saving supports a local directory only")
        root = Path(save_directory)
        root.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(root)
        if (root / "mel_filters.npz").resolve() != self.mel_filters_path:
            shutil.copyfile(self.mel_filters_path, root / "mel_filters.npz")
        settings = {
            "processor_class": type(self).__name__,
            "audio_downsample": self.audio_downsample,
            "window_size": self.window_size,
            "max_length": self.max_length,
        }
        (root / "processor_config.json").write_text(json.dumps(settings, indent=2) + "\n")

    def prepare_decision_inputs(self, request, decision_config):
        """Use the checkpoint's audio prompt and one trained <decide> token per question."""
        import torch

        if isinstance(request, str):
            request = json.loads(request)
        if not isinstance(request, dict):
            raise ValueError("Expected a decision request with state, questions and audio assets.")
        state = request.get("state")
        # A single asset name is shorthand for one input clip. The full state can identify a reference pair.
        if isinstance(state, str):
            state = {"audio": [{"id": state}]}
        clips = state.get("audio") if isinstance(state, dict) else None
        assets = request.get("assets")
        if not (
            isinstance(assets, dict)
            and isinstance(clips, list)
            and 1 <= len(clips) <= 2
            and all(
                isinstance(clip, dict) and isinstance(clip.get("id"), str) and clip["id"] in assets for clip in clips
            )
        ):
            raise ValueError("Qwen-Audio-Jev state must name one or two local audio assets.")
        audio = [assets[clip["id"]] for clip in clips]
        roles = [clip.get("role", "input") for clip in clips]

        # The choice head has 64 rows, independent of the tokenizer's A-Z labels. The binary head predicts true.
        config = replace(
            decision_config, labels={"choice": [str(i) for i in range(64)]}, noul_options=["true", "false"]
        )
        prompts = []
        for question in parse_questions(request.get("questions"), config):
            criteria = request["questions"][question.name].get("criteria")
            inputs = dict(
                self(
                    {
                        "question_id": question.name,
                        "type": question.type,
                        "instructions": question.instructions,
                        "criteria": [0, 1] if criteria is None else criteria,
                        "audio": audio,
                        "audio_roles": roles,
                    }
                )
            )
            inputs["marks"] = torch.tensor([inputs.pop("decision_position") + 1])
            prompts.append((inputs, [question]))
        return prompts

    def _prepare_frontend(self):
        if self.frontend is not None:
            return
        from .frontend import JevLogMel

        self.frontend = JevLogMel(self.mel_filters_path)

    def _audio_token_count(self, frames):
        rate = self.audio_downsample
        windows, tail = divmod(frames, self.window_size)
        return windows * ((self.window_size + rate - 1) // rate) + (tail + rate - 1) // rate

    @requires(backends=("torch",))
    @auto_docstring
    def __call__(self, request, *, base_dir=None, return_tensors="pt"):
        r"""
        request (`dict`, `str` or `Path`):
            An offline decision request or the local path to its JSON representation.
        base_dir (`str` or `Path`, *optional*):
            Directory for resolving relative audio paths in an in-memory request.

        Returns:
            [`BatchFeature`]: Token IDs, audio features and positions for one decision.
        """
        import torch

        if return_tensors != "pt":
            raise ValueError("QwenAudioJevProcessor returns PyTorch tensors")
        if isinstance(request, (str, Path)):
            path = Path(request).expanduser().resolve()
            request, base_dir = json.loads(path.read_text()), path.parent
        normalized = normalize_request(request, base_dir)
        if normalized.get("streaming"):
            raise ValueError("Use JevStreamingSession or streaming_inputs for a streaming request")
        system, user, _ = bundle_for(normalized)["example"]["messages"]
        self._prepare_frontend()
        from .frontend import load_audio

        parts = AUDIO_MARKER.split(user["content"])
        references = user["audios"]

        def decode(key):
            audio = references[key]
            return load_audio(audio["path"], duration=audio["duration"])

        audio_keys = dict.fromkeys(key for marker in parts[1::2] for key in marker.split(","))
        with ThreadPoolExecutor(max_workers=2) as pool:
            waveforms = dict(zip(audio_keys, pool.map(decode, audio_keys), strict=True))

        encode = self.tokenizer.encode
        input_ids = encode(f"<|im_start|>system\n{system['content']}<|im_end|>\n")
        input_ids.extend(encode("<|im_start|>user\n"))
        speech, starts, counts = [], [], []
        with torch.no_grad():
            for index, part in enumerate(parts):
                if index % 2 == 0:
                    if part:
                        input_ids.extend(encode(part))
                    continue
                signals = [waveforms[key] for key in part.split(",")]
                waveform = signals[0] if len(signals) == 1 else torch.cat(signals)
                features, lengths = self.frontend(waveform[None, :], [waveform.numel()])
                features = features[0]
                if features.ndim != 2 or features.shape[0] != 128:
                    raise ValueError("The Whisper frontend must return [128 mel bins, frames]")
                if not torch.isfinite(features).all():
                    raise ValueError("Non-finite audio features")
                frames = int(lengths[0])
                count = self._audio_token_count(frames)
                starts.append(len(input_ids))
                counts.append(count)
                input_ids.extend([0] * count)
                speech.append(features.transpose(0, 1).contiguous())

        # The decoder stops at the User query, before User im_end or Assistant text.
        if (
            len(input_ids) > self.max_length
            or input_ids[-1] != self.decision_token_id
            or input_ids.count(self.decision_token_id) != 1
        ):
            raise ValueError("Audio packing failed; check audio and sequence length")
        return BatchFeature(
            {
                "input_ids": torch.tensor([input_ids], dtype=torch.long),
                "speech": speech,
                "feature_beg": starts,
                "fake_token_len": counts,
                "decision_position": len(input_ids) - 1,
            }
        )


__all__ = ["QwenAudioJevProcessor"]
