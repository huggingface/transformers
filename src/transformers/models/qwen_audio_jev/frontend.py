"""Local-only 16 kHz decoder and checkpoint-aligned log-mel frontend."""

import time
from itertools import chain
from pathlib import Path

import numpy as np
import torch


def load_audio(path, *, duration):
    from ...utils import requires_backends

    requires_backends(load_audio, "av")
    import av

    local = Path(path).expanduser().resolve(strict=True)
    if not local.is_file():
        raise ValueError("Expected a regular local audio file")
    remaining = int(duration * 16000) if duration >= 0 else None
    blocks = []
    deadline = time.monotonic() + 10

    def reject_external_resource(*args):
        raise ValueError("Audio may not open secondary resources")

    # Hand libav an open file, not a URL. Exclude playlists and nested protocols.
    options = {"format_whitelist": "wav,flac,mp3,ogg,aac,mov,matroska", "protocol_whitelist": "pipe"}
    try:
        with (
            local.open("rb") as handle,
            av.open(handle, mode="r", options=options, io_open=reject_external_resource, timeout=10.0) as container,
        ):
            if not container.streams.audio:
                raise ValueError("No audio stream found")
            stream = container.streams.audio[0]
            stream.codec_context.thread_count = 1
            resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
            for frame in chain(container.decode(stream), (None,)):
                if time.monotonic() > deadline:
                    raise ValueError("Local audio decoding timed out")
                for output in resampler.resample(frame):
                    samples = output.to_ndarray().reshape(-1)[:remaining]
                    if samples.size:
                        blocks.append(samples)
                    if remaining is not None:
                        remaining -= samples.size
                if remaining == 0:
                    break
    except (OSError, av.FFmpegError) as exc:
        raise ValueError("Could not decode local audio with PyAV") from exc
    if not blocks:
        raise ValueError("Empty audio")
    return torch.from_numpy(np.concatenate(blocks))


class JevLogMel:
    hop_length = 160
    n_mels = 128

    def __init__(self, filters):
        with np.load(filters, allow_pickle=False) as data:
            self.filters = torch.as_tensor(data["mel_128"], dtype=torch.float32)
        if self.filters.shape != (128, 201) or not self.filters.isfinite().all():
            raise ValueError("Expected finite mel_128 checkpoint filters of shape [128, 201]")
        self.window = torch.hann_window(400)

    def log_mel_spectrogram(self, audio, lengths):
        spectrum = torch.stft(audio.float(), 400, 160, window=self.window, return_complex=True)
        mel = (self.filters @ spectrum[..., :-1].abs().square()).clamp_min(1e-10).log10()
        floor = mel.amax(dim=(-1, -2), keepdim=True) - 8.0
        return (mel.maximum(floor) + 4.0) / 4.0, torch.as_tensor(lengths) // 160

    __call__ = log_mel_spectrogram
