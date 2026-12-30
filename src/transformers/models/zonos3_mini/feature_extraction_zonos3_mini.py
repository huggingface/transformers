# Copyright 2026 Zyphra and The HuggingFace Inc. team. All rights reserved.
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
from typing import Any

import numpy as np

from ...audio_utils import AudioInput, make_list_of_audio, mel_filter_bank
from ...feature_extraction_sequence_utils import SequenceFeatureExtractor
from ...feature_extraction_utils import BatchFeature
from ...utils import TensorType, logging
from ...utils.import_utils import is_torch_available, is_torchaudio_available, requires


if is_torch_available():
    import torch
    import torch.nn.functional as F

if is_torchaudio_available():
    import torchaudio


logger = logging.get_logger(__name__)


@requires(backends=("torch", "torchaudio"))
class Zonos3MiniFeatureExtractor(SequenceFeatureExtractor):
    r"""
    Constructs a ZONOS3-Mini speaker feature extractor: the voice clips (mixed to mono) are resampled to
    `speaker_sampling_rate`, cut to `max_seconds` and turned into Kaldi log-mel filterbank features (Hamming window, no
    dither, no energy floor) with the mean of each clip removed, the input of [`Zonos3MiniSpeakerEncoderModel`].

    This feature extractor inherits from [`SequenceFeatureExtractor`] which contains most of the main methods. Users
    should refer to this superclass for more information regarding those methods.

    Args:
        feature_size (`int`, *optional*, defaults to 80):
            The feature dimension of the extracted features, the number of mel filterbank bins.
        sampling_rate (`int`, *optional*, defaults to 44100):
            The sampling rate at which the audio should be digitalized, expressed in hertz (Hz).
        padding_value (`float`, *optional*, defaults to 0.0):
            The value used to pad the features.
        speaker_sampling_rate (`int`, *optional*, defaults to 16000):
            The sampling rate the audio is resampled to, at which the features are computed.
        max_seconds (`float`, *optional*, defaults to 60.0):
            Longer clips are cut to this duration.
        waveform_scale (`float`, *optional*, defaults to 32768.0):
            Scale applied to the waveform before the filterbank (Kaldi expects 16-bit integer amplitudes).
        win_length (`int`, *optional*, defaults to 400):
            Length of each analysis frame, in samples at `speaker_sampling_rate`.
        hop_length (`int`, *optional*, defaults to 160):
            Number of samples between successive frames, at `speaker_sampling_rate`.
        n_fft (`int`, *optional*, defaults to 512):
            Size of the Fourier transform, frames are zero-padded to it.
        preemphasis (`float`, *optional*, defaults to 0.97):
            Preemphasis coefficient applied to each frame.
        min_frequency (`float`, *optional*, defaults to 20.0):
            Lowest frequency, in Hz, of the mel filter bank (the highest is `speaker_sampling_rate / 2`).
    """

    model_input_names = ["input_features", "input_features_mask"]

    def __init__(
        self,
        feature_size=80,
        sampling_rate=44100,
        padding_value=0.0,
        speaker_sampling_rate=16000,
        max_seconds=60.0,
        waveform_scale=32768.0,
        win_length=400,
        hop_length=160,
        n_fft=512,
        preemphasis=0.97,
        min_frequency=20.0,
        **kwargs,
    ):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        self.speaker_sampling_rate = speaker_sampling_rate
        self.max_seconds = max_seconds
        self.waveform_scale = waveform_scale
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.preemphasis = preemphasis
        self.min_frequency = min_frequency
        self.resampler = torchaudio.transforms.Resample(sampling_rate, speaker_sampling_rate)
        self.mel_filters = torch.from_numpy(
            mel_filter_bank(
                num_frequency_bins=n_fft // 2 + 1,
                num_mel_filters=feature_size,
                min_frequency=min_frequency,
                max_frequency=speaker_sampling_rate / 2,
                sampling_rate=speaker_sampling_rate,
                norm=None,
                mel_scale="kaldi",
                triangularize_in_mel_space=True,
            )
        ).float()

    def _resample(self, waveform: "torch.Tensor") -> "torch.Tensor":
        """`[batch_size, num_samples]` waveforms resampled from `sampling_rate` to `speaker_sampling_rate`."""
        orig_freq = self.resampler.orig_freq // self.resampler.gcd
        waveform = F.pad(waveform, (self.resampler.width, self.resampler.width + orig_freq))
        kernel = self.resampler.kernel.to(waveform.device)
        return F.conv1d(waveform[:, None], kernel, stride=orig_freq).transpose(1, 2).flatten(1)

    def _extract_fbank_features(self, waveform: "torch.Tensor") -> "torch.Tensor":
        """
        Kaldi log-mel filterbanks (`torchaudio.compliance.kaldi.fbank` with a Hamming window, no dither, no energy
        floor) of `[batch_size, num_samples]` waveforms: `[batch_size, num_frames, feature_size]`.
        """
        frames = (waveform * self.waveform_scale).unfold(-1, self.win_length, self.hop_length)
        frames = frames - frames.mean(-1, keepdim=True)
        frames = frames - self.preemphasis * F.pad(frames, (1, 0), mode="replicate")[..., :-1]
        window = torch.hamming_window(self.win_length, periodic=False, device=waveform.device)
        power_spectrogram = torch.fft.rfft(frames * window, n=self.n_fft).abs().pow(2)
        mel_spectrogram = power_spectrogram @ self.mel_filters.to(waveform.device)
        return torch.log(mel_spectrogram.clamp(min=torch.finfo(torch.float32).eps))

    def __call__(
        self,
        audio: AudioInput,
        sampling_rate: int | None = None,
        return_tensors: str | TensorType | None = None,
        device: str | None = "cpu",
    ) -> BatchFeature:
        """
        Args:
            audio (`np.ndarray`, `torch.Tensor`, `list[np.ndarray]`, `list[torch.Tensor]`):
                One voice clip of shape `(num_samples,)` or `(channels, num_samples)`, or a list of clips (channels are
                averaged).
            sampling_rate (`int`, *optional*):
                The sampling rate of `audio`; it must be `self.sampling_rate`.
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                The type of tensors to return (`"pt"` or `"np"`).
            device (`str`, *optional*, defaults to `"cpu"`):
                The device the resampling and the filterbank features are computed on.

        Returns:
            [`BatchFeature`]: `input_features` of shape `(batch_size, num_frames, feature_size)`, the features of
            each clip, and `input_features_mask` of shape `(batch_size, num_frames)`, the mask of its frames.
        """
        if sampling_rate is None:
            logger.warning(
                f"It is strongly recommended to pass the `sampling_rate` argument to `{self.__class__.__name__}()`. "
                "Failing to do so can result in silent errors that might be hard to debug."
            )
        elif sampling_rate != self.sampling_rate:
            raise ValueError(
                f"The model corresponding to this feature extractor: {self.__class__.__name__} was trained using a "
                f"sampling rate of {self.sampling_rate}. Please make sure that the provided `audio` input was sampled "
                f"with {self.sampling_rate} and not {sampling_rate}."
            )

        clips = [torch.as_tensor(np.asarray(clip, dtype=np.float32)) for clip in make_list_of_audio(audio)]
        clips = [clip.mean(0) if clip.ndim == 2 else clip for clip in clips]
        # the length of each clip resampled alone, rounded in float32 as `torchaudio` (and the original) does
        orig_freq, new_freq = (
            self.resampler.orig_freq // self.resampler.gcd,
            self.resampler.new_freq // self.resampler.gcd,
        )
        lengths = torch.tensor([new_freq * clip.shape[-1] / orig_freq for clip in clips], dtype=torch.float32)
        lengths = lengths.ceil().long().clamp(max=int(self.max_seconds * self.speaker_sampling_rate))
        if lengths.min() < self.win_length:
            raise ValueError(
                f"Voice clips need at least one frame of {self.win_length} samples at {self.speaker_sampling_rate} Hz."
            )
        waveform = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True).to(device)
        waveform = self._resample(waveform)[:, : lengths.max()]
        lengths = lengths.to(device)

        input_features = self._extract_fbank_features(waveform)
        num_frames = 1 + (lengths - self.win_length) // self.hop_length
        input_features_mask = torch.arange(input_features.shape[1], device=device) < num_frames[:, None]
        # the mean of each clip's own frames is removed
        mask = input_features_mask[..., None]
        mean = (input_features * mask).sum(1, keepdim=True) / num_frames[:, None, None]
        input_features = (input_features - mean).masked_fill(~mask, self.padding_value)

        return BatchFeature(
            {"input_features": input_features, "input_features_mask": input_features_mask.long()},
            tensor_type=return_tensors,
        )

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output.pop("resampler", None)
        return output


__all__ = ["Zonos3MiniFeatureExtractor"]
