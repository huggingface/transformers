"""Small local CLI fixtures. Run after make -C native lightformer."""
import json
import math
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parents[1] / "build/lightformer"
EMBED = "model.embed_tokens.weight"
NORM = "model.layers.0.input_layernorm.weight"
ROWS = [[i + 1.0, -0.5] for i in range(8)]
GAIN = [2.0, -1.0]


def tensor_file(path, entries):
    header = {}
    payload = bytearray()
    for name, shape, values in entries:
        start = len(payload)
        payload.extend(struct.pack(f"<{len(values)}f", *values))
        header[name] = dict(dtype="F32", shape=shape, data_offsets=[start, len(payload)])
    metadata = json.dumps(header).encode()
    metadata += b" " * (-len(metadata) % 8)
    path.write_bytes(struct.pack("<Q", len(metadata)) + metadata + payload)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        config = dict(model_type="llama", hidden_size=2, vocab_size=8, rms_norm_eps=0.125)
        (self.dir / "config.json").write_text(json.dumps(config))
        self.embed = (EMBED, [8, 2], sum(ROWS, []))
        self.norm = (NORM, [2], GAIN)
        self.single = self.dir / "model.safetensors"
        tensor_file(self.single, [self.embed, self.norm])

    def cli(self, command, *args, error=None):
        p = subprocess.run([BIN, command, self.dir, *args], text=True, capture_output=True)
        if error is not None:
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(error, p.stderr)
            return
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def check_norm(self):
        result = self.cli("first-norm", "--ids", "7,1,7")
        self.assertEqual(result["shape"], [3, 2])
        self.assertEqual(result["dtype"], "F32")
        actual = struct.unpack("<6f", bytes.fromhex(result["little_endian_hex"]))
        self.assertEqual(actual[:2], actual[-2:])
        for i, token in enumerate([7, 1, 7]):
            x = ROWS[token]
            rms = math.sqrt(sum(v*v for v in x) / 2 + 0.125)
            for j in range(2):
                self.assertAlmostEqual(actual[2*i+j], x[j]*GAIN[j]/rms, delta=2e-6)

    def test_single(self):
        self.assertEqual(self.cli("inspect", "--tensor", EMBED),
                         dict(name=EMBED, shape=[8, 2], dtype="F32", bytes=64))
        self.check_norm()

    def test_index_precedes_single(self):
        self.single.write_bytes(b"decoy")
        tensor_file(self.dir / "a.safetensors", [self.norm])
        tensor_file(self.dir / "b.safetensors", [self.embed])
        index = {"weight_map": {NORM: "a.safetensors", EMBED: "b.safetensors"}}
        (self.dir / "model.safetensors.index.json").write_text(json.dumps(index))
        self.check_norm()
        (self.dir / "a.safetensors").unlink()
        self.assertEqual(self.cli("inspect", "--tensor", EMBED)["bytes"], 64)

    def test_base_names(self):
        tensor_file(self.single, [(n.removeprefix("model."), s, v) for n, s, v in (self.embed, self.norm)])
        self.check_norm()

    def test_query_projection(self):
        config_path = self.dir / "config.json"
        config = json.loads(config_path.read_text())
        config.update(num_attention_heads=1, head_dim=3, attention_bias=True)
        config_path.write_text(json.dumps(config))
        name = "model.layers.0.self_attn.q_proj"
        matrix = [[2., 3.], [5., -7.], [0., 1.]]
        bias = [1., 2., -1.]
        tensor_file(self.single, [self.norm, self.embed, (name+".weight", [3, 2], sum(matrix, [])),
                                  (name+".bias", [3], bias)])
        result = self.cli("q-proj", "--ids", "7,1,7")
        self.assertEqual(result["shape"], [3, 3])
        self.assertEqual(result["dtype"], "F32")
        output = struct.unpack("<9f", bytes.fromhex(result["little_endian_hex"]))
        for r, token in enumerate([7, 1, 7]):
            x = ROWS[token]
            rms = math.sqrt(sum(v*v for v in x) / 2 + 0.125)
            for o, weights in enumerate(matrix):
                target = sum(a*g*w/rms for a, g, w in zip(x, GAIN, weights)) + bias[o]
                self.assertAlmostEqual(output[r*3+o], target, delta=2e-6)
        config["head_dim"] = 4
        config_path.write_text(json.dumps(config))
        self.cli("q-proj", "--ids", "7", error="weight shape")

    def test_kv_projections(self):
        path = self.dir / "config.json"
        config = json.loads(path.read_text())
        config.update(num_attention_heads=2, head_dim=1, attention_bias=True)
        for kv_heads in (1, None):
            if kv_heads is None:
                config.pop("num_key_value_heads")
            else:
                config["num_key_value_heads"] = kv_heads
            path.write_text(json.dumps(config))
            width = kv_heads or 2
            entries = [self.embed, self.norm]
            for name, gain in (("k", 2.), ("v", -3.)):
                prefix = f"model.layers.0.self_attn.{name}_proj"
                entries.append((prefix + ".weight", [width, 2], [gain, 0.] * width))
                entries.append((prefix + ".bias", [width], list(range(width))))
            tensor_file(self.single, entries)
            for name, gain in (("k", 2.), ("v", -3.)):
                with self.subTest(projection=name, kv_heads=kv_heads):
                    result = self.cli(name + "-proj", "--ids", "1")
                    self.assertEqual(result["shape"], [1, width])
                    values = struct.unpack(f"<{width}f", bytes.fromhex(result["little_endian_hex"]))
                    expected = gain * ROWS[1][0] * GAIN[0] / math.sqrt((4 + 0.25) / 2 + 0.125)
                    for i, value in enumerate(values):
                        self.assertAlmostEqual(value, expected + i, delta=2e-6)

    def test_errors(self):
        self.cli("first-norm", "--ids", "1,8", error="ID out of range")
        self.cli("inspect", "--tensor", "unknown", error="missing tensor")
        self.single.write_bytes(self.single.read_bytes()[:-1])
        self.cli("first-norm", "--ids", "1", error="truncated tensor")
        self.single.write_bytes(b"short")
        self.cli("inspect", "--tensor", EMBED, error="truncated safetensors prefix")


if __name__ == "__main__":
    unittest.main()
