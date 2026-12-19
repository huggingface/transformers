# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Adapted for frozen HF inference from Megatron-based audio_encoder.py/audio_adaptor.py.
# Provenance and license: LICENSE-Megatron.txt in this directory.
"""PyTorch audio encoders and adaptor for HF Jev inference."""

import torch
from torch import nn
from torch.nn import functional as F

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding


def valid_mask(lengths, size):
    return torch.arange(size, device=lengths.device)[None, :] < lengths[:, None]


class Conv1d(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.conv = nn.Conv1d(input_size, output_size, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class AudioAttention(nn.Module):
    def __init__(self, size, heads, kernel_size, rope_theta):
        super().__init__()
        self.heads, self.rope_theta = heads, rope_theta
        self.query = nn.Linear(size, size)
        self.key = nn.Linear(size, size, bias=False)
        self.value = nn.Linear(size, size)
        self.out = nn.Linear(size, size)
        self.fsmn_block = nn.Conv1d(size, size, kernel_size, groups=size, bias=False)
        self.padding = (kernel_size - 1) // 2

    def forward(self, x, mask):
        batch, time, size = x.shape
        head_dim = size // self.heads
        q, k, v = self.query(x), self.key(x), self.value(x)
        memory = v * mask[..., None]
        memory = self.fsmn_block(F.pad(memory.transpose(1, 2), (self.padding, self.padding)))
        memory = (memory.transpose(1, 2) + v * mask[..., None]) * mask[..., None]
        q, k, value = [t.reshape(batch, time, self.heads, head_dim).transpose(1, 2) for t in (q, k, v)]
        # Frequencies are computed in FP32 before rounding the trigonometric cache,
        # matching the source encoder's precomputed cache for <= 2048 frames.
        frequency = 1.0 / (self.rope_theta ** (torch.arange(0, head_dim, 2, device=x.device).float() / head_dim))
        angle = torch.outer(torch.arange(time, device=x.device).float(), frequency)
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos().to(x.dtype)[None, None], angle.sin().to(x.dtype)[None, None]

        def rotate(t):
            left, right = t.chunk(2, dim=-1)
            return t * cos + torch.cat((-right, left), dim=-1) * sin

        result = F.scaled_dot_product_attention(
            rotate(q), rotate(k), value, attn_mask=mask[:, None, None, :], dropout_p=0.0
        )
        result = result.masked_fill(~mask[:, None, :, None], 0)
        return self.out(result.transpose(1, 2).reshape(batch, time, size)) + memory


class AudioEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config["encoder_dim"]
        self.attn = AudioAttention(size, config["attention_heads"], config["kernel_size"], config["rope_theta"])
        self.attn_ln = nn.LayerNorm(size)
        self.mlp = nn.Sequential(nn.Linear(size, size * 4), nn.GELU(), nn.Linear(size * 4, size))
        self.mlp_ln = nn.LayerNorm(size)

    def forward(self, x, mask):
        x = x + self.attn(self.attn_ln(x), mask)
        return x + self.mlp(self.mlp_ln(x))


class JevAudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        size = config["encoder_dim"]
        self.conv1, self.conv2 = Conv1d(config["input_size"], size), Conv1d(size, size)
        self.blocks = nn.ModuleList([AudioEncoderLayer(config) for _ in range(config["num_blocks"])])
        self.ln_post = nn.LayerNorm(size)

    def forward(self, speech, lengths):
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        mask = valid_mask(lengths, x.shape[1])
        for block in self.blocks:
            x = block(x, mask)
        return self.ln_post(x), lengths


class JevTinyAudioEncoder(nn.Module):
    """Qwen3 audio blocks with bidirectional attention within each causal block."""

    def __init__(self, config):
        super().__init__()
        size = config["encoder_dim"]
        self.conv1 = Conv1d(config["input_size"], config["conv_dim"])
        self.conv2 = Conv1d(config["conv_dim"], size)
        self.block_size = config["block_causal_size"]
        encoder = Qwen3Config(
            hidden_size=size,
            intermediate_size=config["intermediate_size"],
            num_hidden_layers=config["num_blocks"],
            num_attention_heads=config["attention_heads"],
            num_key_value_heads=config["kv_heads"],
            head_dim=config["head_dim"],
            rms_norm_eps=config["rms_norm_eps"],
            use_cache=False,
            rope_parameters={"rope_type": "default", "rope_theta": config["rope_theta"]},
        )
        encoder._attn_implementation = "sdpa"
        self.rotary_emb = Qwen3RotaryEmbedding(encoder)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(encoder, i) for i in range(encoder.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(size, eps=encoder.rms_norm_eps)

    def forward(self, speech, lengths):
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        valid = valid_mask(lengths, x.shape[1])
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        attention_mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        position_embeddings = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask, position_embeddings=position_embeddings)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class AdaptorAttention(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.heads = heads
        self.w_qs, self.w_ks, self.w_vs, self.linear = [nn.Linear(size, size) for _ in range(4)]

    def forward(self, x, mask):
        batch, time, size = x.shape
        q, k, v = [
            projection(x).reshape(batch, time, self.heads, -1).transpose(1, 2)
            for projection in (self.w_qs, self.w_ks, self.w_vs)
        ]
        scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
        invalid = ~mask[:, None, None, :]
        probability = scores.masked_fill(invalid, -float("inf")).softmax(-1).masked_fill(invalid, 0.0)
        return self.linear((probability @ v).transpose(1, 2).reshape(batch, time, size))


class AdaptorFeedForward(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.w_1, self.w_2 = nn.Linear(size, size // 4), nn.Linear(size // 4, size)

    def forward(self, x):
        return self.w_2(F.relu(self.w_1(x)))


class AudioAdaptorLayer(nn.Module):
    def __init__(self, size, heads):
        super().__init__()
        self.self_attn = AdaptorAttention(size, heads)
        self.feed_forward = AdaptorFeedForward(size)
        self.norm1, self.norm2 = nn.LayerNorm(size, eps=1e-12), nn.LayerNorm(size, eps=1e-12)

    def forward(self, x, mask):
        x = x + self.self_attn(self.norm1(x), mask)
        return x + self.feed_forward(self.norm2(x))


class JevAudioAdaptor(nn.Module):
    def __init__(self, config, hidden_size):
        super().__init__()
        self.k = config["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(config["encoder_dim"] * self.k, config["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(config["adaptor_ffn_dim"], hidden_size)
        self.blocks = nn.ModuleList(
            [
                AudioAdaptorLayer(hidden_size, config["adaptor_attention_heads"])
                for _ in range(config["adaptor_num_layers"])
            ]
        )

    def forward(self, x, lengths):
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time)).reshape(batch, chunks, size * self.k)
        x = self.linear2(F.relu(self.linear1(x)))
        lengths = (lengths + self.k - 1) // self.k
        mask = valid_mask(lengths, chunks)
        for block in self.blocks:
            x = block(x, mask)
        return x, lengths
