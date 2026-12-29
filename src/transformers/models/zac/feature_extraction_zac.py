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
import math
from typing import Any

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
class ZacFeatureExtractor(SequenceFeatureExtractor):
    r"""
    Constructs a ZAC-1 feature extractor. It prepares the audio the way ZAC-1 does (mono, peak normalized only above 1,
    cut to whole code frames within `max_seconds`) and right-pads it to whole chunks: the model cuts it into the overlapping chunks the encoder runs on, of `chunk_length` code
    frames, one every `chunk_stride` frames. For each chunk it also computes the Wav2Vec2-BERT log-mel features of the
    chunk's audio for the semantic teacher, as ZAC-1 does.

    This feature extractor inherits from [`SequenceFeatureExtractor`] which contains most of the main methods. Users
    should refer to this superclass for more information regarding those methods.

    Args:
        feature_size (`int`, *optional*, defaults to 1):
            The feature dimension of the extracted features (mono audio).
        sampling_rate (`int`, *optional*, defaults to 44100):
            The sampling rate at which the audio should be digitalized, expressed in hertz (Hz).
        padding_value (`float`, *optional*, defaults to 0.0):
            The value used to pad the audio.
        hop_length (`int`, *optional*, defaults to 2940):
            Number of audio samples per code frame, at `sampling_rate`.
        chunk_length (`int`, *optional*, defaults to 300):
            Number of code frames per encoder chunk.
        chunk_stride (`int`, *optional*, defaults to 150):
            Number of code frames between the starts of two consecutive chunks.
        max_seconds (`float`, *optional*, defaults to 600.0):
            Longer audio is cut to the whole code frames within this duration.
        min_seconds (`float`, *optional*, defaults to 0.5):
            Shorter audio is rejected.
        semantic_sampling_rate (`int`, *optional*, defaults to 16000):
            Sampling rate the audio is resampled to for the semantic teacher's log-mel features.
        n_fft (`int`, *optional*, defaults to 512):
            Size of the Fourier transform of the semantic log-mel features.
        win_length (`int`, *optional*, defaults to 400):
            Window length, in samples at `semantic_sampling_rate`, of the semantic log-mel features.
        semantic_hop_length (`int`, *optional*, defaults to 160):
            Hop length, in samples at `semantic_sampling_rate`, of the semantic log-mel features.
        preemphasis (`float`, *optional*, defaults to 0.97):
            Preemphasis coefficient applied to each frame of the semantic log-mel features.
        num_mel_bins (`int`, *optional*, defaults to 80):
            Number of mel bins of the semantic log-mel features (each feature stacks two frames).
        min_frequency (`float`, *optional*, defaults to 20.0):
            Lowest frequency, in Hz, of the mel filter bank.
        max_frequency (`float`, *optional*, defaults to 8000.0):
            Highest frequency, in Hz, of the mel filter bank.
        mel_floor (`float`, *optional*, defaults to 1.192092955078125e-07):
            Minimum mel energy before the logarithm.
    """

    model_input_names = ["input_values", "input_features", "padding_mask"]

    def __init__(
        self,
        feature_size=1,
        sampling_rate=44100,
        padding_value=0.0,
        hop_length=2940,
        chunk_length=300,
        chunk_stride=150,
        max_seconds=600.0,
        min_seconds=0.5,
        semantic_sampling_rate=16000,
        n_fft=512,
        win_length=400,
        semantic_hop_length=160,
        preemphasis=0.97,
        num_mel_bins=80,
        min_frequency=20.0,
        max_frequency=8000.0,
        mel_floor=1.192092955078125e-07,
        **kwargs,
    ):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        if self.padding_side != "right":
            raise ValueError(f"`padding_side` must be 'right' for {self.__class__.__name__}, got {self.padding_side}.")
        self.hop_length = hop_length
        self.chunk_length = chunk_length
        self.chunk_stride = chunk_stride
        self.max_seconds = max_seconds
        self.min_seconds = min_seconds
        self.semantic_sampling_rate = semantic_sampling_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.semantic_hop_length = semantic_hop_length
        self.preemphasis = preemphasis
        self.num_mel_bins = num_mel_bins
        self.min_frequency = min_frequency
        self.max_frequency = max_frequency
        self.mel_floor = mel_floor
        self.semantic_resampler = torchaudio.transforms.Resample(sampling_rate, semantic_sampling_rate)
        self.mel_filters = torch.from_numpy(
            mel_filter_bank(
                num_frequency_bins=n_fft // 2 + 1,
                num_mel_filters=num_mel_bins,
                min_frequency=min_frequency,
                max_frequency=max_frequency,
                sampling_rate=semantic_sampling_rate,
                norm=None,
                mel_scale="kaldi",
                triangularize_in_mel_space=True,
            )
        )

    @staticmethod
    def _resample(waveform: "torch.Tensor", resampler: "torchaudio.transforms.Resample") -> "torch.Tensor":
        """
        `resampler` applied to `[batch_size, num_samples]`. The output length is computed with integers:
        `torchaudio` rounds it in float32, which is off by one sample on long audio.
        """
        orig_freq, new_freq = resampler.orig_freq // resampler.gcd, resampler.new_freq // resampler.gcd
        num_samples = -(-waveform.shape[-1] * new_freq // orig_freq)
        waveform = F.pad(waveform, (resampler.width, resampler.width + orig_freq))
        kernel = resampler.kernel.to(waveform.device)
        resampled = F.conv1d(waveform[:, None], kernel, stride=orig_freq).transpose(1, 2).flatten(1)
        return resampled[:, :num_samples]

    def _semantic_features(self, chunks: "torch.Tensor") -> "torch.Tensor":
        """
        Wav2Vec2-BERT 2.0 teacher features `[num_chunks, num_frames // 2, 160]` of `[num_chunks, num_samples]` chunks,
        batched over chunks: the 16 kHz Kaldi log-mel filterbanks of `SeamlessM4TFeatureExtractor`, normalized per mel
        bin, two frames stacked per feature. Computed in float64 with the spectrum rounded to complex64, as its numpy
        `spectrogram` does, to match it to float32 precision.
        """
        waveform = self._resample(chunks, self.semantic_resampler).double() * (2**15)
        frames = waveform.unfold(-1, self.win_length, self.semantic_hop_length)
        frames = frames - frames.mean(-1, keepdim=True)
        frames = torch.cat(
            [frames[..., :1] * (1 - self.preemphasis), frames[..., 1:] - self.preemphasis * frames[..., :-1]], dim=-1
        )
        window = torch.hann_window(self.win_length, periodic=False, dtype=torch.float64, device=chunks.device)
        spectrum = torch.fft.rfft(frames * window.pow(0.85), n=self.n_fft).to(torch.complex64)
        features = spectrum.abs().double().pow(2) @ self.mel_filters.to(chunks.device)
        features = torch.log(features.clamp(min=self.mel_floor)).float()
        features = (features - features.mean(1, keepdim=True)) / torch.sqrt(features.var(1, keepdim=True) + 1e-7)
        num_frames = features.shape[1] - features.shape[1] % 2
        return features[:, :num_frames].reshape(features.shape[0], num_frames // 2, -1)

    def __call__(
        self,
        audio: AudioInput,
        sampling_rate: int | None = None,
        return_tensors: str | TensorType | None = None,
        device: str | None = "cpu",
        padding: bool | str | None = None,
        max_length: int | None = None,
    ) -> BatchFeature:
        """
        Args:
            audio (`np.ndarray`, `torch.Tensor`, `list[np.ndarray]`, `list[torch.Tensor]`):
                One clip of shape `(num_samples,)` or `(channels, num_samples)`, or a list of clips (channels are
                averaged).
            sampling_rate (`int`, *optional*):
                The sampling rate of `audio`; it must be `self.sampling_rate`.
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                The type of tensors to return (`"pt"` or `"np"`).
            device (`str`, *optional*, defaults to `"cpu"`):
                The device the log-mel features are computed on.
            padding (`bool` or `str`, *optional*):
                Ignored, for compatibility with other feature extractors: each clip is padded to whole chunks.
            max_length (`int`, *optional*):
                Ignored, for compatibility with other feature extractors.

        Returns:
            [`BatchFeature`]: `input_values` of shape `(batch_size, num_samples)`, the audio at `sampling_rate`
            zero-padded to the end of its last chunk; `input_features` of shape
            `(batch_size, num_chunks * num_frames, 2 * num_mel_bins)`, the teacher features of each chunk, one chunk
            after the other; `padding_mask` of shape `(batch_size, num_samples)`, the samples of each clip.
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

        clips = [torch.as_tensor(clip, dtype=torch.float32, device=device) for clip in make_list_of_audio(audio)]
        if any(clip.ndim > 2 for clip in clips):
            raise ValueError("Each clip must be of shape `(num_samples,)` or `(channels, num_samples)`.")
        clips = [clip.mean(0) if clip.ndim == 2 else clip for clip in clips]
        lengths = torch.tensor([clip.shape[-1] for clip in clips], device=device)
        if lengths.min() < self.sampling_rate * self.min_seconds:
            raise ValueError(f"Audio shorter than {self.min_seconds} s is not supported.")
        waveform = torch.nn.utils.rnn.pad_sequence(clips, batch_first=True, padding_value=self.padding_value)
        if not torch.isfinite(waveform).all():
            raise ValueError("Expected finite audio.")
        waveform = waveform / waveform.abs().amax(-1, keepdim=True).clamp(min=1.0)
        max_samples = math.floor(self.max_seconds * self.sampling_rate / self.hop_length) * self.hop_length
        waveform, lengths = waveform[:, :max_samples], lengths.clamp(max=max_samples)

        # Chunk `i` holds the code frames `[i * chunk_stride, i * chunk_stride + chunk_length)`
        codes_length = -(-waveform.shape[-1] // self.hop_length)
        num_chunks = 1 + max(0, -(-(codes_length - self.chunk_length) // self.chunk_stride))
        num_frames = (num_chunks - 1) * self.chunk_stride + self.chunk_length
        waveform = F.pad(waveform, (0, num_frames * self.hop_length - waveform.shape[-1]))
        padding_mask = torch.arange(waveform.shape[-1], device=device) < lengths[:, None]

        # The teacher features are computed chunk by chunk (resampling and normalization see the chunk alone)
        chunks = waveform.unfold(-1, self.chunk_length * self.hop_length, self.chunk_stride * self.hop_length)
        input_features = self._semantic_features(chunks.flatten(0, 1)).unflatten(0, chunks.shape[:2]).flatten(1, 2)

        return BatchFeature(
            {"input_values": waveform, "input_features": input_features, "padding_mask": padding_mask.long()},
            tensor_type=return_tensors,
        )

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output.pop("semantic_resampler", None)
        return output


__all__ = ["ZacFeatureExtractor"]
