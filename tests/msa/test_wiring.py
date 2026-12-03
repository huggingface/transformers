"""Tests for MSA wiring — no blocks wrapper, nesting IS the tree."""

import pytest
from transformers.msa.wiring import BlockEntry, WiringSpec, load_spec_from_config
import json


class TestBlockEntry:
    def test_parse_string_direct(self):
        e = BlockEntry.parse("nn.Embedding")
        assert e.base_class == "nn.Embedding"
        assert e.class_name is None
        assert e.effective_class == "nn.Embedding"

    def test_parse_dict_with_base_class(self):
        e = BlockEntry.parse({"base": "LlamaAttention", "class": "MyAttn"})
        assert e.base_class == "LlamaAttention"
        assert e.class_name == "MyAttn"

    def test_parse_dict_with_sub_blocks_inline(self):
        e = BlockEntry.parse({
            "base": "D",
            "class": "E",
            "shared_expert": {"base": "nn.Module", "class": "SE"},
            "gate": "nn.Linear"
        })
        assert e.get_sub("shared_expert").class_name == "SE"
        assert e.get_sub("gate").base_class == "nn.Linear"
        assert e.get_sub("gate").class_name is None

    def test_parse_dict_with_forward(self):
        e = BlockEntry.parse({"base": "nn.Module", "class": "G", "forward": ["x", "residual"]})
        assert e.forward_params == ["x", "residual"]

    def test_walk(self):
        e = BlockEntry.parse({
            "base": "M", "class": "C",
            "a": {"base": "A"},
            "b": {"base": "B", "c": {"base": "C"}}
        })
        paths = {p for p, _ in e.walk("parent")}
        assert paths == {"parent.a", "parent.b", "parent.b.c"}

    def test_get_sub(self):
        e = BlockEntry.parse({
            "base": "M",
            "a": {"base": "A", "b": {"base": "B"}}
        })
        assert e.get_sub("a.b").base_class == "B"
        assert e.get_sub("nonexistent") is None

    def test_to_dict_bare_string(self):
        e = BlockEntry(base_class="nn.Embedding")
        assert e.to_dict() == "nn.Embedding"

    def test_to_dict_with_class(self):
        e = BlockEntry(base_class="nn.Module", class_name="Foo")
        assert e.to_dict() == {"base": "nn.Module", "class": "Foo"}

    def test_to_dict_with_sub_blocks(self):
        e = BlockEntry.parse({
            "base": "M", "class": "C",
            "child": "nn.Embedding"
        })
        d = e.to_dict()
        assert d["base"] == "M"
        assert d["class"] == "C"
        assert d["child"] == "nn.Embedding"

    def test_get_contract(self):
        e = BlockEntry.parse({"base": "nn.Module", "class": "G", "forward": ["x"]})
        c = e.get_contract("my_block")
        assert c is not None
        assert "kwargs" in c.forward_params


class TestWiringSpec:
    def test_set_direct(self):
        s = WiringSpec(model_type="t")
        s["tok"] = "nn.Embedding"
        assert s["tok"].base_class == "nn.Embedding"

    def test_set_override(self):
        s = WiringSpec(model_type="t")
        s["attn"] = {"base": "L", "class": "M"}
        assert s["attn"].class_name == "M"

    def test_get_sub(self):
        s = WiringSpec(model_type="t")
        s["a"] = {"base": "A", "b": {"base": "B", "class": "MyB"}}
        assert s.get_sub("a.b").class_name == "MyB"
        assert s.get_sub("a.nonexistent") is None

    def test_walk(self):
        s = WiringSpec(model_type="t")
        s["causal_lm"] = {
            "base": "A", "class": "B",
            "model": {"base": "C", "class": "D"}
        }
        paths = {p for p, _ in s.walk()}
        assert paths == {"causal_lm", "causal_lm.model"}

    def test_serialize_round_trip(self):
        s = WiringSpec(model_type="ergo")
        s["causal_lm"] = {
            "base": "D", "class": "E",
            "model": {"base": "M", "class": "N",
                      "embed": "nn.Embedding"}
        }
        s2 = WiringSpec.from_json(s.to_json())
        assert s2["causal_lm"].class_name == "E"
        assert s2.get_sub("causal_lm.model.embed").base_class == "nn.Embedding"

    def test_load_from_config(self):
        config = {
            "model_type": "ergo",
            "hidden_size": 16,
            "msa": {
                "causal_lm": {
                    "base": "D", "class": "E",
                    "model": {"base": "M", "class": "N"}
                }
            }
        }
        s = load_spec_from_config(config)
        assert s.model_type == "ergo"
        assert s["causal_lm"].class_name == "E"

    def test_no_blocks_keyword(self):
        """The word 'blocks' should not appear anywhere in serialized output."""
        s = WiringSpec(model_type="t")
        s["causal_lm"] = {
            "base": "A", "class": "B",
            "model": {"base": "C"}
        }
        json_str = s.to_json()
        assert '"blocks"' not in json_str
        assert '"base"' in json_str
        assert '"class"' in json_str

    def test_sub_blocks_are_inline(self):
        s = WiringSpec(model_type="t")
        s["moe"] = {
            "base": "DeepseekV3MoE", "class": "MyMoE",
            "shared_expert": {"base": "nn.Module", "class": "SE"},
            "gate": "nn.Linear"
        }
        d = s["moe"].to_dict()
        assert d["shared_expert"] == {"base": "nn.Module", "class": "SE"}
        assert d["gate"] == "nn.Linear"
