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

import warnings
from functools import cache

import torch
import torch.nn.functional as F

from ..audio_utils import mel_filter_bank


# Multi-scale Mel spectrogram settings used for the frequency-domain reconstruction loss.
ENCODEC_MEL_SCALES = (32, 64, 128, 256, 512, 1024, 2048)
ENCODEC_NUM_MELS = 64


@cache
def _mel_filters(num_mels: int, n_fft: int, sampling_rate: float):
    with warnings.catch_warnings():
        # At the smallest FFT scales some Mel filters are necessarily empty (more Mel bins than frequency bins);
        # this is expected and matches the reference implementation, so the warning is not useful here.
        warnings.filterwarnings("ignore", message="At least one mel filter has all zero values", category=UserWarning)
        return mel_filter_bank(
            num_frequency_bins=n_fft // 2 + 1,
            num_mel_filters=num_mels,
            min_frequency=0.0,
            max_frequency=sampling_rate / 2.0,
            sampling_rate=sampling_rate,
            norm=None,
            mel_scale="htk",
        )


def _compute_mel_spectrogram(
    audio: torch.Tensor,
    n_fft: int,
    hop_length: int,
    sampling_rate: int,
    num_mels: int,
    window: torch.Tensor,
    mel_filters: torch.Tensor,
) -> torch.Tensor:
    """Compute a power Mel spectrogram with a Hann window, without relying on `torchaudio`."""
    batch_size, num_channels, _ = audio.shape
    # `torch.stft` only accepts 1D or 2D inputs, so fold batch and channel dimensions into one.
    stft = torch.stft(
        audio.reshape(batch_size * num_channels, -1),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=False,
        normalized=False,
        return_complex=True,
    )
    # Equivalent to `torchaudio.transforms.MelSpectrogram(..., normalized=True, power=2)`.
    power = (stft.abs() / window.pow(2).sum().sqrt()).pow(2)
    # `power` has shape `(batch_size * num_channels, num_frequency_bins, num_frames)`.
    mel = torch.matmul(mel_filters.t(), power)
    return mel.reshape(batch_size, num_channels, num_mels, -1)


def _masked_mel_loss(
    input_values: torch.Tensor,
    audio_values: torch.Tensor,
    padding_mask: torch.Tensor | None,
    n_fft: int,
    hop_length: int,
    sampling_rate: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    num_mels = min(ENCODEC_NUM_MELS, n_fft // 2 + 1)
    window = torch.hann_window(n_fft, device=input_values.device, dtype=input_values.dtype)
    mel_filters = torch.from_numpy(_mel_filters(num_mels, n_fft, float(sampling_rate))).to(
        device=input_values.device, dtype=input_values.dtype
    )
    mel_input = _compute_mel_spectrogram(input_values, n_fft, hop_length, sampling_rate, num_mels, window, mel_filters)
    mel_output = _compute_mel_spectrogram(
        audio_values, n_fft, hop_length, sampling_rate, num_mels, window, mel_filters
    )
    difference = mel_output - mel_input

    if padding_mask is None:
        return F.l1_loss(mel_output, mel_input), F.mse_loss(mel_output, mel_input)

    # A frame is valid only if every sample under its STFT window is valid. This excludes frames that touch padded
    # positions, so the loss is unaffected by padding and matches the loss computed on the unpadded audio.
    valid_frames = padding_mask.unfold(-1, n_fft, hop_length).all(dim=-1)
    if not valid_frames.any():
        # No STFT window lies entirely inside the valid audio at this resolution.
        return None
    frame_weights = valid_frames.to(dtype=input_values.dtype).unsqueeze(2).expand_as(difference)
    # Mean over valid frames, channels and Mel bins (the padded positions contribute zero to the numerator).
    normalizer = frame_weights.sum()
    l1_loss = (frame_weights * difference.abs()).sum() / normalizer
    l2_loss = (frame_weights * difference.pow(2)).sum() / normalizer
    return l1_loss, l2_loss


def EncodecReconstructionLoss(
    input_values: torch.Tensor,
    audio_values: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
    sampling_rate: int = 24000,
) -> torch.Tensor:
    """
    Compute the time-domain and multi-scale Mel spectrogram reconstruction loss for EnCodec.

    Args:
        input_values (`torch.Tensor` of shape `(batch_size, channels, sequence_length)`):
            Original audio waveform.
        audio_values (`torch.Tensor` of shape `(batch_size, channels, sequence_length)`):
            Reconstructed audio waveform.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(batch_size, channels, sequence_length)`, *optional*):
            Mask where 1 indicates valid audio and 0 indicates padding. A 2D mask is applied to every audio channel.
        sampling_rate (`int`, *optional*, defaults to `24000`):
            Sampling rate of the audio, used to build the Mel filter banks.

    Returns:
        `torch.Tensor`: Scalar reconstruction loss.
    """
    if audio_values.shape != input_values.shape:
        raise ValueError(
            f"`audio_values` and `input_values` must have the same shape, got {audio_values.shape} and "
            f"{input_values.shape}."
        )

    # Upcast low-precision activations for numerically stable STFT and Mel computations.
    compute_dtype = torch.promote_types(input_values.dtype, torch.float32)
    input_values = input_values.to(compute_dtype)
    audio_values = audio_values.to(compute_dtype)

    if padding_mask is not None:
        padding_mask = padding_mask.to(dtype=torch.bool)
        if padding_mask.ndim == 2:
            padding_mask = padding_mask.unsqueeze(1)
        if padding_mask.ndim != 3:
            raise ValueError(
                "`padding_mask` must have shape `(batch_size, sequence_length)` or "
                f"`(batch_size, channels, sequence_length)`, got {tuple(padding_mask.shape)}."
            )
        if padding_mask.shape[0] != input_values.shape[0] or padding_mask.shape[-1] != input_values.shape[-1]:
            raise ValueError(
                "`padding_mask` must have the same batch size and sequence length as `input_values`, got "
                f"{tuple(padding_mask.shape)} and {tuple(input_values.shape)}."
            )
        if padding_mask.shape[1] == 1 and input_values.shape[1] > 1:
            padding_mask = padding_mask.expand(-1, input_values.shape[1], -1)
        elif padding_mask.shape[1] != input_values.shape[1]:
            raise ValueError(
                "`padding_mask` must have one channel or the same number of channels as `input_values`, got "
                f"{padding_mask.shape[1]} and {input_values.shape[1]}."
            )
        input_values = input_values * padding_mask
        audio_values = audio_values * padding_mask

    # Time-domain loss.
    if padding_mask is None:
        time_loss = F.l1_loss(audio_values, input_values)
    else:
        weights = padding_mask.to(dtype=compute_dtype)
        time_loss = ((audio_values - input_values).abs() * weights).sum() / weights.sum().clamp_min(1e-8)

    # Frequency-domain loss across multiple STFT resolutions. Scales larger than the input are skipped.
    frequency_loss = None
    num_scales = 0
    for n_fft in ENCODEC_MEL_SCALES:
        if input_values.shape[-1] < n_fft:
            continue
        mel_losses = _masked_mel_loss(input_values, audio_values, padding_mask, n_fft, n_fft // 4, sampling_rate)
        if mel_losses is None:
            continue
        l1_loss, l2_loss = mel_losses
        frequency_loss = l1_loss + l2_loss if frequency_loss is None else frequency_loss + l1_loss + l2_loss
        num_scales += 1

    if frequency_loss is None:
        frequency_loss = input_values.new_zeros(())
    else:
        frequency_loss = frequency_loss / (2 * num_scales)

    return time_loss + frequency_loss


def EncodecLoss(
    input_values: torch.Tensor,
    audio_values: torch.Tensor,
    commitment_loss: torch.Tensor,
    config,
    padding_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute the total EnCodec training loss.

    Args:
        input_values (`torch.Tensor` of shape `(batch_size, channels, sequence_length)`):
            Original audio waveform.
        audio_values (`torch.Tensor` of shape `(batch_size, channels, sequence_length)`):
            Reconstructed audio waveform.
        commitment_loss (`torch.Tensor`):
            Unweighted mean commitment loss returned by the residual vector quantizer.
        config ([`EncodecConfig`]):
            Model configuration. `config.commitment_weight` weights the commitment term.
        padding_mask (`torch.Tensor` of shape `(batch_size, sequence_length)` or `(batch_size, channels, sequence_length)`, *optional*):
            Mask where 1 indicates valid audio and 0 indicates padding. A 2D mask is applied to every audio channel.

    Returns:
        `tuple[torch.Tensor, torch.Tensor, torch.Tensor]`: The total loss, the reconstruction loss and the
        unweighted commitment loss.
    """
    reconstruction_loss = EncodecReconstructionLoss(
        input_values=input_values,
        audio_values=audio_values,
        padding_mask=padding_mask,
        sampling_rate=config.sampling_rate,
    )
    loss = reconstruction_loss + config.commitment_weight * commitment_loss
    return loss, reconstruction_loss, commitment_loss
