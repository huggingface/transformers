"""Exercise the native Auto classes with a released checkpoint and a generated local WAV."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch

from transformers import AutoModelForDecision, AutoProcessor
from transformers.testing_utils import require_av, require_torch_gpu, slow


@slow
@require_av
@require_torch_gpu
class QwenAudioJevIntegrationTest(unittest.TestCase):
    @torch.inference_mode()
    def test_tiny_waveform_decision(self):
        if not torch.cuda.is_bf16_supported():
            self.skipTest("The reference path uses BF16")
        repo = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
        revision = "63057b786f90c0faf5a98ffaa285e05c9bb76a5d"
        processor = AutoProcessor.from_pretrained(repo, revision=revision, trust_remote_code=False)
        model = AutoModelForDecision.from_pretrained(
            repo,
            revision=revision,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        self.assertEqual(model.config.variant, "tiny")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            tone = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes((12000 * tone).astype("<i2").tobytes())
            inputs = processor({"audio": str(path), "task": "noul", "question": "Is human speech present?"})
            logits = model(**inputs.to("cuda:0")).noul_logits
        self.assertEqual(tuple(logits.shape), (1,))
        # Official BF16/SDPA reference on an L20Z; allow two BF16 ULPs across CUDA devices.
        torch.testing.assert_close(logits.float().cpu(), torch.tensor([-3.375]), rtol=0, atol=0.03125)
