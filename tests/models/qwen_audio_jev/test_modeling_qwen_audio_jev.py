import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from tests.test_modeling_common import ModelTesterMixin
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForDecision,
    DecisionConfig,
    PreTrainedTokenizerFast,
    QwenAudioJevForAudioDecision,
    QwenAudioJevProcessor,
    pipeline,
)
from transformers.testing_utils import require_av


class QwenAudioJevTest(unittest.TestCase):
    all_model_classes = (QwenAudioJevForAudioDecision,)
    # Jev is a frozen, single-question decision model, not a trainable causal LM.
    test_model_main_input_name = ModelTesterMixin.test_model_main_input_name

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
    def test_grouped_linear_attention_chunk_boundary(self):
        config = self.config("tiny")
        config.text_config.linear_num_value_heads = 4
        block = AutoModel.from_config(config)._decoder.layers[0].linear_attn.bfloat16().eval()
        for param in block.parameters():
            x = torch.arange(param.numel()).reshape(param.shape)
            param.copy_(((x * 11 + 3) % 29 - 14) / 13)
        x = torch.arange(67 * 16).reshape(1, 67, 16)
        x = (((x * 7 + 1) % 37 - 18) / 17).bfloat16()
        # Official BF16 torch fallback, grouped heads, both sides of its 64-token boundary.
        expected = torch.tensor(
            [
                [1.2734375, 1.140625, 0.7265625, 0.490234375],
                [0.380859375, 0.2353515625, -0.16015625, -0.455078125],
                [0.333984375, 0.97265625, 1.5625, 2.328125],
                [0.032958984375, 0.625, 1.1328125, 1.25],
                [-0.640625, -0.6953125, -0.267578125, 0.279296875],
            ]
        )
        torch.testing.assert_close(block(x)[0, [0, 62, 63, 64, 66], :4].float(), expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_expert_weights_keep_softmax_precision(self):
        config = self.config("base")
        config.text_config.num_experts_per_tok = 2
        router = AutoModel.from_config(config)._decoder.layers[0].mlp.gate.bfloat16()
        router.weight.zero_()
        router.weight[1, 0] = 0.5
        inputs = torch.ones(1, 16, dtype=torch.bfloat16)
        _, weights, selected = router(inputs)
        expected = torch.tensor([[0.5, 0.0]]).softmax(-1)
        self.assertEqual(selected.tolist(), [[1, 0]])
        torch.testing.assert_close(weights, expected)

    @torch.inference_mode()
    def test_routed_experts_uneven_and_empty_groups(self):
        config = self.config("base")
        config.text_config.num_experts = 4
        experts = AutoModel.from_config(config)._decoder.layers[0].mlp.experts.bfloat16().eval()
        for weight in experts.parameters():
            values = torch.arange(weight.numel()).reshape_as(weight)
            weight.copy_(((values * 13 + 1) % 47 - 23) / 29)
        tokens = ((torch.arange(48).view(3, 16) % 17 - 8) / 11).bfloat16()
        indices = torch.tensor([[2, 0], [0, 3], [0, 2]])
        weights = torch.tensor([[0.59, 0.41], [0.51, 0.49], [0.66, 0.34]])
        expected = []
        for token, ids, routing in zip(tokens, indices, weights):
            contributions = []
            for expert_id, probability in zip(ids, routing):
                gate, up = (token @ experts.gate_up_proj[expert_id].T).chunk(2)
                out = (torch.nn.functional.silu(gate) * up) @ experts.down_proj[expert_id].T
                contributions.append(out.float() * probability)
            expected.append(torch.stack(contributions).sum(0))
        torch.testing.assert_close(experts(tokens, indices, weights), torch.stack(expected).bfloat16(), rtol=0, atol=0)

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
                self.assertIsInstance(loaded, self.all_model_classes)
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

    @require_av
    @torch.inference_mode()
    def test_decision_pipeline(self):
        backend = Tokenizer(WordLevel({"[UNK]": 0, "<decide>": 1}, unk_token="[UNK]"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<decide>"]})
        config = self.config("tiny")
        config.audio_config["input_size"] = 128
        model = AutoModelForDecision.from_config(config).eval()
        with tempfile.TemporaryDirectory() as root:
            filters = Path(root) / "mel_filters.npz"
            np.savez(filters, mel_128=np.eye(128, 201, dtype=np.float32))
            processor = QwenAudioJevProcessor(tokenizer, filters, audio_downsample=16)
            audio = str(Path(root) / "tone.wav")
            with wave.open(audio, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "PCM"))
                wav.writeframes(np.arange(5120, dtype="<i2").tobytes())

            model.save_pretrained(root)
            processor.save_pretrained(root)
            custom = DecisionConfig(temperature={"choice": 2.0})
            loaded, info = QwenAudioJevForAudioDecision.from_pretrained(
                root, decision_config=custom, output_loading_info=True
            )
            self.assertIs(loaded.decision_config, custom)
            self.assertFalse(info["missing_keys"])
            decide = pipeline("decision", model=root, device="cpu")
            questions = {
                "sound": {
                    "type": "choice",
                    "instructions": "Which sound?",
                    "criteria": {"speech": None, "music": None},
                },
                "speech": {"type": "noul", "instructions": "Is this speech?"},
                "level": {"type": "score", "instructions": "How loud?", "criteria": ["low", "medium", "high"]},
            }
            answers = decide({"state": "clip", "assets": {"clip": audio}, "questions": questions})
            for name, question in questions.items():
                inputs = processor({"audio": audio, "question_id": name, **question})
                output = model(**inputs)
                answer = answers[name]
                self.assertEqual(answer["type"], question["type"])
                if question["type"] == "noul":
                    self.assertAlmostEqual(answer["noul"], output.noul_logits.sigmoid().item(), places=6)
                else:
                    n = len(question["criteria"])
                    expected = output[question["type"] + "_logits"][0, :n].softmax(-1)
                    self.assertEqual(
                        list(answer["probabilities"]), ["speech", "music"] if name == "sound" else ["0", "1", "2"]
                    )
                    torch.testing.assert_close(torch.tensor(list(answer["probabilities"].values())), expected)
            with self.assertRaisesRegex(ValueError, "local audio assets"):
                decide({"state": "missing", "assets": {"clip": audio}, "questions": questions})
