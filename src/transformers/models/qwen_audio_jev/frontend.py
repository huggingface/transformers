"""Local-only 16 kHz decoder and checkpoint-aligned log-mel frontend."""

import subprocess
from pathlib import Path

import numpy as np
import torch


def load_audio(path, *, duration):
    local = Path(path).expanduser().resolve(strict=True)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(local),
        "-map",
        "0:a:0",
    ]
    if duration >= 0:
        command.extend(["-t", str(duration + 1)])
    command.extend(["-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", "16000", "-"])
    try:
        decoded = subprocess.run(command, check=True, capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not decode local audio with FFmpeg") from exc
    samples = np.frombuffer(decoded.stdout, dtype="<f4")
    if duration >= 0:
        samples = samples[: int(duration * 16000)]
    if not len(samples):
        raise ValueError("Empty audio")
    return torch.from_numpy(samples.copy())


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
