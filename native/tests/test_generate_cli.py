"""Native greedy decoding on a tiny local checkpoint, with no HF packages."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_checkpoint import BIN, tensor_file


class GenerateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        config = dict(model_type="llama", hidden_size=2, intermediate_size=2, vocab_size=4,
                      num_hidden_layers=1, num_attention_heads=1, max_position_embeddings=4,
                      rms_norm_eps=1e-5, tie_word_embeddings=True, eos_token_id=0)
        (self.path / "config.json").write_text(json.dumps(config))
        tokenizer = dict(model=dict(type="BPE", byte_fallback=True, vocab={"<s>": 0, "▁": 1, "a": 2, "▁a": 3},
                                    merges=["▁ a"]), pre_tokenizer=None, added_tokens=[])
        (self.path / "tokenizer.json").write_text(json.dumps(tokenizer))
        weights = [("model.norm.weight", [2], [1, 1]),
                   ("lm_head.weight", [4, 2], [0, 0, 0, 0, 0, 0, 1, 1])]
        prefix = "model.layers.0."
        for norm in ["input_layernorm", "post_attention_layernorm"]:
            weights.append((prefix + norm + ".weight", [2], [1, 1]))
        for op in ["self_attn." + op for op in ["q_proj", "k_proj", "v_proj", "o_proj"]] + [
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
        ]:
            weights.append((prefix + op + ".weight", [2, 2], [0] * 4))
        self.weights = weights
        tensor_file(self.path / "model.safetensors", weights)

    def run_cli(self, n, prompt="a"):
        return subprocess.run([os.environ.get("LIGHTFORMER_BINARY", BIN), "generate", self.path, prompt, "--max-new-tokens", str(n), "--json"],
                              capture_output=True, text=True)

    def test_cache_and_last_context_slot(self):
        result = self.run_cli(3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(prompt_ids=[0, 3], generated_ids=[3, 3, 3], text=" a a a"))
        result = self.run_cli(4)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("context", result.stderr)

    def test_llama_metaspace_prefix_at_special_token_boundaries(self):
        path = self.path / "tokenizer.json"
        tokenizer = json.loads(path.read_text())
        tokenizer["added_tokens"] = [dict(id=0, content="<s>", special=True)]
        path.write_text(json.dumps(tokenizer))
        cases = [
            ({}, "a<s>a", [0, 3, 0, 2]),
            ({"legacy": False}, "<s> a", [0, 0, 3]),
            ({"legacy": False}, "▁a", [0, 3]),
            ({"legacy": True}, "a<s>a", [0, 3, 0, 3]),
            ({"add_prefix_space": False}, "a", [0, 2]),
        ]
        for config, prompt, expected in cases:
            with self.subTest(config=config, prompt=prompt):
                (self.path / "tokenizer_config.json").write_text(json.dumps(config))
                result = self.run_cli(1, prompt)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["prompt_ids"], expected)

    def test_qwen_attention_weights(self):
        config_path = self.path / "config.json"
        config = json.loads(config_path.read_text())
        for family, parameters in (
            ("qwen2", ["q_proj.bias", "k_proj.bias", "v_proj.bias"]),
            ("qwen3", ["q_norm.weight", "k_norm.weight"]),
        ):
            with self.subTest(family=family):
                config_path.write_text(json.dumps(dict(config, model_type=family)))
                extra = [("model.layers.0.self_attn." + name, [2], [1, 1]) for name in parameters]
                tensor_file(self.path / "model.safetensors", self.weights + extra)
                result = self.run_cli(2)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["generated_ids"], [3, 3])
                tensor_file(self.path / "model.safetensors", self.weights + extra[1:])
                result = self.run_cli(2)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(parameters[0], result.stderr)

    def test_unsupported_qwen_attention_configuration(self):
        config_path = self.path / "config.json"
        config = json.loads(config_path.read_text())
        for change, message in [
            ({"use_sliding_window": True}, "sliding-window"),
            ({"layer_types": ["sliding_attention"]}, "sliding_attention"),
            ({"layer_types": []}, "too few layer_types"),
        ]:
            with self.subTest(change=change):
                config_path.write_text(json.dumps(dict(config, model_type="qwen2", **change)))
                result = self.run_cli(1)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

    def test_repetition_penalty_uses_prompt_and_generated_tokens(self):
        (self.path / "generation_config.json").write_text(json.dumps({"repetition_penalty": 2.0}))
        for head, expected in [
            ([0, 0, 0, 0, 0.8, 0.8, 1, 1], [2, 3, 3]),
            ([-3, -3, -3, -3, -1.2, -1.2, -0.9, -0.9], [2, 3, 3]),
        ]:
            with self.subTest(head=head):
                weights = [(name, shape, head if name == "lm_head.weight" else values)
                           for name, shape, values in self.weights]
                weights.append(("model.embed_tokens.weight", [4, 2], [1, 1] * 4))
                tensor_file(self.path / "model.safetensors", weights)
                result = self.run_cli(3)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)["generated_ids"], expected)

    def test_generation_config_eos(self):
        (self.path / "generation_config.json").write_text(json.dumps({"eos_token_id": [0, 3]}))
        result = self.run_cli(3)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), dict(prompt_ids=[0, 3], generated_ids=[3], text=""))


if __name__ == "__main__":
    unittest.main()
