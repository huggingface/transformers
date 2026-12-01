import tempfile
import unittest

import torch

from transformers import AutoConfig, AutoModel, AutoModelForDecision


class QwenAudioJevTest(unittest.TestCase):
    def config(self, variant):
        return AutoConfig.for_model(
            "qwen_audio_jev",
            variant=variant,
            text_config={
                "vocab_size": 64,
                "hidden_size": 16,
                "num_hidden_layers": 4,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "linear_key_head_dim": 4,
                "linear_value_head_dim": 4,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5},
            },
            audio_config={
                "input_size": 8,
                "encoder_dim": 16,
                "attention_heads": 2,
                "num_blocks": 1,
                "kernel_size": 3,
                "adaptor_ffn_dim": 16,
                "adaptor_attention_heads": 2,
                "adaptor_num_layers": int(variant == "base"),
                "conv_dim": 12,
                "intermediate_size": 32,
                "kv_heads": 1,
                "head_dim": 8,
            },
        )

    @torch.inference_mode()
    def test_auto_roundtrip(self):
        for variant in ("base", "tiny"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as path:
                config = self.config(variant)
                model = AutoModel.from_config(config).eval()
                args = {
                    "input_ids": torch.tensor([[1, 0, 0, 0, 0, 2, 3]]),
                    "speech": [torch.randn(32, 8)],
                    "feature_beg": [1],
                    "fake_token_len": [4 if variant == "base" else 2],
                    "decision_position": 6,
                }
                before = model(**args)
                model.save_pretrained(path)
                loaded = AutoModelForDecision.from_pretrained(path, local_files_only=True, trust_remote_code=False)
                after = loaded(**args)
                for key, width in (("choice_logits", 64), ("score_logits", 10)):
                    self.assertEqual(after[key].shape, (1, width))
                self.assertEqual(after.noul_logits.shape, (1,))
                for key in before:
                    torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
                args.pop("decision_position")
                if variant == "tiny":
                    self.assertEqual(loaded(**args, decision_positions=[4, 6]).choice_logits.shape, (1, 2, 64))
                else:
                    with self.assertRaisesRegex(ValueError, "Streaming"):
                        loaded(**args, decision_positions=[4, 6])
