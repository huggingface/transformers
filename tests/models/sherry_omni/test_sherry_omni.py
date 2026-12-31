import os

import numpy as np
import pytest
import torch

from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor


def test_nested_config(tmp_path):
    config = AutoConfig.for_model("sherry_omni", thinker_config={"hidden_size": 2048})
    config.save_pretrained(tmp_path)
    restored = AutoConfig.from_pretrained(tmp_path)
    assert restored.get_text_config().model_type == "qwen4_exp_text"
    assert restored.get_text_config().hidden_size == 2048
    assert restored.acoustic_config.model_type == "cohere_asr_v2_encoder"


@pytest.mark.skipif(not os.getenv("SHERRY_TEST_SNAPSHOT"), reason="requires SherryOmni snapshot")
def test_audio_history():
    processor = AutoProcessor.from_pretrained(os.environ["SHERRY_TEST_SNAPSHOT"], local_files_only=True)
    waves = [np.zeros(n, dtype=np.float32) for n in (16000, 32000)]
    inputs = processor(text="a<|audio_pad|>b<|audio_pad|>c", audio=waves, return_tensors="pt")
    assert inputs.audio_lengths.tolist() == [7, 13]
    assert inputs.input_ids[0].tolist().count(248076) == 20
    with pytest.raises(ValueError, match="placeholder"):
        processor(text="a<|audio_pad|>", audio=waves)


@pytest.mark.skipif(not os.getenv("SHERRY_TEST_SNAPSHOT"), reason="requires SherryOmni snapshot")
def test_snapshot_keys(tmp_path):
    import json
    from pathlib import Path

    root = Path(os.environ["SHERRY_TEST_SNAPSHOT"])
    config = AutoConfig.from_pretrained(root)
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(config)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    from transformers.conversion_mapping import get_model_conversion_mapping

    conversions = get_model_conversion_mapping(model)
    assert not any("ngram_embedding" in str(c.source_patterns) for c in conversions)
    assert any("mlp.experts.*.gate_proj.weight" in c.source_patterns for c in conversions)
    expected = set(model.state_dict())
    # Talker weights use individual HF experts on disk, fused banks in memory.
    for layer in range(config.talker_config.text_config.num_hidden_layers):
        prefix = f"talker.model.layers.{layer}.mlp.experts."
        expected.remove(prefix + "gate_up_proj")
        expected.remove(prefix + "down_proj")
        for i in range(config.talker_config.text_config.num_experts):
            expected.update(prefix + f"{i}.{proj}_proj.weight" for proj in ("gate", "up", "down"))
    assert expected == set(index)
    from transformers.integrations.accelerate import expand_device_map

    devices = expand_device_map(model.single_device_map("cuda:0"), list(model.state_dict()))
    assert all(device == ("cpu" if ".ngram_embedding." in k else "cuda:0") for k, device in devices.items())
    processor = AutoProcessor.from_pretrained(root)
    with pytest.raises(ValueError, match="Unknown speaker"):
        model.generate(input_ids=torch.tensor([[1]]), processor=processor, return_audio=True, speaker="unknown")
    assert processor.tokenizer.eos_token_id in model.generation_config.eos_token_id
    assert processor.tokenizer.pad_token_id == model.generation_config.pad_token_id
    prompt = processor.tokenizer.encode("<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>")
    answer = processor.tokenizer.encode("private</think>Hola desde Jerez.<|im_end|>")
    ids, start = processor.speech_ids(prompt, answer)
    assert processor.speech_tokenizer.decode(ids[start + 3 :]) == "Hola desde Jerez."
    assert processor.speech_ids(prompt, processor.tokenizer.encode("secret")) == ([], 0)
    processor.save_pretrained(tmp_path)
    saved = AutoProcessor.from_pretrained(tmp_path, local_files_only=True)
    assert saved.speech_ids(prompt, answer) == (ids, start)
    long_prompt = processor.tokenizer.encode(
        "<|im_start|>user\n" + " Hola" * 9000 + "<|im_end|>\n<|im_start|>assistant\n<think>"
    )
    assert processor.speech_ids(long_prompt, answer)[1] + 9 <= 4096
    # Streaming speech commits unspaced runs in groups of eight characters.
    thai = "ภาษาไทยไม่มีช่องว่างระหว่างคำ"
    ids, start = processor.speech_ids(prompt, processor.tokenizer.encode("private</think>" + thai))
    expected = []
    for i in range(0, len(thai), 8):
        expected.extend(processor.speech_tokenizer.encode(thai[i : i + 8], add_special_tokens=False))
    assert ids[start + 3 :] == expected


@pytest.mark.skipif(not os.getenv("SHERRY_TEST_SNAPSHOT"), reason="requires SherryOmni snapshot")
def test_fused_acoustic_projections():
    config = AutoConfig.from_pretrained(os.environ["SHERRY_TEST_SNAPSHOT"], acoustic_adapter_rank=0)
    with torch.device("meta"):
        model = AutoModelForMultimodalLM.from_config(config)
    attention = model.encoder.layers[0].self_attn
    assert isinstance(attention.q_proj, torch.nn.Linear)
    assert "o_proj.bias" in attention.state_dict()


def test_tool_calls_are_not_spoken():
    from transformers import CohereAsrFeatureExtractor, Qwen2Tokenizer, SherryOmniProcessor

    tokenizer = Qwen2Tokenizer(vocab={chr(i): i for i in range(33, 127)}, merges=[])
    processor = SherryOmniProcessor(CohereAsrFeatureExtractor(), tokenizer, speech_tokenizer=tokenizer)
    prompt = tokenizer.encode("<|im_start|>assistant\n<think>", add_special_tokens=False)
    for call in ("<tool_call><function=clock></function></tool_call>", "<tool_call><function=cl", "<tool_ca"):
        answer = tokenizer.encode("private</think>" + call, add_special_tokens=False)
        assert processor.speech_ids(prompt, answer) == ([], 0)
    reply = tokenizer.encode("private</think>3<5", add_special_tokens=False)
    ids, _ = processor.speech_ids(prompt, reply)
    assert tokenizer.decode(ids).endswith("3<5")


def test_speech_tokenizer_roundtrip(tmp_path):
    from transformers import CohereAsrFeatureExtractor, Qwen2Tokenizer, SherryOmniProcessor

    text = Qwen2Tokenizer(vocab={"a": 0, "b": 1}, merges=[])
    voice = Qwen2Tokenizer(vocab={"b": 0, "a": 1}, merges=[])
    processor = SherryOmniProcessor(CohereAsrFeatureExtractor(), text, speech_tokenizer=voice)
    processor.save_pretrained(tmp_path)
    restored = AutoProcessor.from_pretrained(tmp_path, local_files_only=True)
    assert restored.speech_tokenizer.encode("ab") == [1, 0]
    assert restored.tokenizer.encode("ab") == [0, 1]


@torch.no_grad()
def test_cached_acoustic_generation(tmp_path):
    config = AutoConfig.for_model(
        "sherry_omni",
        audio_token_id=37,
        enable_audio_output=False,
        thinker_config={
            "hidden_size": 32,
            "vocab_size": 64,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 8,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "head_dim": 16,
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "hc_count": 2,
            "hc_lowrank": 8,
            "ple_layer_ids": [1],
            "ple_embed_dim": 16,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 31,
            "make_ngram_vocab_size_divisible_by": 8,
            "split_ngram_parts": 4,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "pad_token_id": 0,
            "eos_token_id": 63,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.5, "mrope_section": [1, 1, 2]},
        },
        acoustic_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "subsampling_conv_channels": 4,
        },
    )
    model = AutoModelForMultimodalLM.from_config(config).eval()
    ids = torch.tensor([[2, 37, 37, 6]])
    audio = {
        "audio_features": torch.randn(1, 32, 128),
        "audio_mask": torch.ones(1, 32, dtype=torch.long),
        "audio_lengths": torch.tensor([2]),
    }
    model.save_pretrained(tmp_path)
    restored = AutoModelForMultimodalLM.from_pretrained(tmp_path)
    # Training used a BF16 encoder, including its nonpersistent RoPE buffer.
    bf16 = AutoModelForMultimodalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    reference = model.encoder.rotary_emb.inv_freq.bfloat16()
    torch.testing.assert_close(bf16.encoder.rotary_emb.inv_freq.float(), reference.float(), atol=0, rtol=0)
    ple_ids = []
    with model.model.layers[0].ple.register_forward_pre_hook(lambda module, args: ple_ids.append(args[1].clone())):
        prefill = model(input_ids=ids, **audio, use_cache=True)
    torch.testing.assert_close(ple_ids[0], ids)
    assert prefill.cache.get_seq_length() == ids.shape[1]
    assert torch.isfinite(prefill.logits).all()
    torch.testing.assert_close(restored(input_ids=ids, **audio).logits, prefill.logits)
    out = restored.generate(input_ids=ids, **audio, max_new_tokens=2, min_new_tokens=2, do_sample=False)
    assert out.shape == (1, 6)
    assert out[0, 4] == prefill.logits[0, -1, :63].argmax()
    cached = model(input_ids=ids.new_tensor([[7]]), cache=prefill.cache, use_cache=True)
    full = model(input_ids=torch.cat([ids, ids.new_tensor([[7]])], dim=1), **audio, use_cache=False)
    torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], atol=1e-5, rtol=1e-4)
    # A second audio turn must consume the new clip even with a nonempty cache.
    prefix = ids.new_tensor([[2, 4, 5]])
    suffix = ids[:, 1:]
    combined = torch.cat([prefix, suffix], dim=1)
    expected = model(input_ids=combined, **audio, use_cache=False)
    history = model(input_ids=prefix, use_cache=True).cache
    actual = model(input_ids=suffix, **audio, cache=history, use_cache=True)
    torch.testing.assert_close(actual.logits, expected.logits[:, -3:], atol=1e-5, rtol=1e-4)
    with model.encoder.register_forward_pre_hook(lambda module, args: calls.append(args[0].size(0))):
        calls = []
        history = model(input_ids=ids, **audio, use_cache=True).cache
        both = {k: torch.cat([v, v], dim=0) for k, v in audio.items()}
        turn = torch.cat([ids, suffix], dim=1)
        model.generate(
            input_ids=turn,
            attention_mask=torch.ones_like(turn),
            cache=history,
            **both,
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
        )
    assert calls == [1, 1]
