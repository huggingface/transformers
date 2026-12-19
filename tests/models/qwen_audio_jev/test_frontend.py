import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from transformers.models.qwen_audio_jev.frontend import load_audio
from transformers.testing_utils import require_av


@require_av
class JevLocalAudioTest(unittest.TestCase):
    def test_local_waveform_and_duration_without_external_executable(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PATH": ""}):
            path = Path(directory) / "tone.wav"
            pcm = np.arange(320, dtype="<i2")
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "PCM"))
                out.writeframes(pcm.tobytes())
            samples = load_audio(path, duration=0.01)
            np.testing.assert_array_equal(samples.numpy(), pcm[:160] / 32768.0)
            np.testing.assert_array_equal(load_audio(path, duration=-1).numpy(), pcm / 32768.0)

    def test_rejects_a_playlist_even_when_named_wav(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "playlist.wav"
            path.write_bytes(b"#EXTM3U\nmissing.wav\n")
            with self.assertRaises(ValueError):
                load_audio(path, duration=-1)
