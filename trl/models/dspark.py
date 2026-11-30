# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * y).to(x.dtype)


def rotate(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotary embedding (rotate-half) of `x`, of shape `(tokens, heads, head_dim)`."""
    inv_freq = 1.0 / theta ** (torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1])
    angles = positions.float()[:, None] * inv_freq
    angles = torch.cat([angles, angles], -1)[:, None]
    x1, x2 = x.float().chunk(2, -1)
    return (x.float() * angles.cos() + torch.cat([-x2, x1], -1) * angles.sin()).to(x.dtype)


class DSparkLayer(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rope_theta = config.rope_parameters["rope_theta"]
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.self_attn.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.self_attn.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.mlp.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def key_value(self, x: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn = self.self_attn
        key = attn.k_norm(attn.k_proj(x).view(len(x), self.num_kv_heads, self.head_dim))
        value = attn.v_proj(x).view(len(x), self.num_kv_heads, self.head_dim)
        return rotate(key, positions, self.rope_theta), value

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        context_key: torch.Tensor,
        context_value: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        attn = self.self_attn
        x = self.input_layernorm(hidden)
        query = attn.q_norm(attn.q_proj(x).view(len(x), self.num_heads, self.head_dim))
        query = rotate(query, positions, self.rope_theta)
        key, value = self.key_value(x, positions)
        key, value = torch.cat([context_key, key]), torch.cat([context_value, value])
        query, key, value = (t.transpose(0, 1)[None] for t in (query, key, value))
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, enable_gqa=True)
        hidden = hidden + attn.o_proj(out[0].transpose(0, 1).reshape(len(x), -1))
        x = self.post_attention_layernorm(hidden)
        return hidden + self.mlp.down_proj(F.silu(self.mlp.gate_proj(x)) * self.mlp.up_proj(x))


class DSparkDrafter(nn.Module):
    """
    Qwen3 DSpark drafter, as vLLM's `Qwen3DSparkForCausalLM` drafts with it, in plain PyTorch for training. Parameter
    names are the checkpoint's, so it loads the checkpoint and its state dict loads into the vLLM server.

    A block is `[anchor, mask, ..., mask]` (`block_size` slots) at the positions that follow the anchor's context. Its
    queries attend to the context, the target's hidden states at `target_layer_ids` projected by `fc` and
    `hidden_norm`, and, non-causally, to the block itself. Slot `k` predicts the `k + 1`-th token after the anchor, its
    logits biased by a low-rank Markov head on the token before it. The embeddings and the output head are the
    target's, which vLLM shares with the drafter, so they are passed in rather than owned.

    Args:
        config ([`~transformers.PretrainedConfig`]):
            Configuration of the drafter checkpoint.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        self.fc = nn.Linear(len(config.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList(DSparkLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.markov_head = nn.Module()
        self.markov_head.markov_w1 = nn.Embedding(config.vocab_size, config.markov_rank)
        self.markov_head.markov_w2 = nn.Linear(config.markov_rank, config.vocab_size, bias=False)
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Linear(config.hidden_size + config.markov_rank, 1)

    def forward(
        self,
        target_hidden: torch.Tensor,
        context_positions: torch.Tensor,
        anchor_ids: torch.Tensor,
        anchor_positions: torch.Tensor,
        previous_ids: torch.Tensor,
        mask: torch.Tensor,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Drafts `A` blocks of `B` slots.

        Args:
            target_hidden (`torch.Tensor` of shape `(N, len(target_layer_ids) * hidden_size)`):
                Target hidden states at the `target_layer_ids` layers, concatenated, for every context token.
            context_positions (`torch.Tensor` of shape `(N,)`):
                Position of every context token.
            anchor_ids (`torch.Tensor` of shape `(A,)`):
                Token each block starts from.
            anchor_positions (`torch.Tensor` of shape `(A,)`):
                Position of each anchor.
            previous_ids (`torch.Tensor` of shape `(A, B)`):
                Token before each slot's prediction, the input of the Markov head.
            mask (`torch.Tensor` of shape `(A * B, N + A * B)`):
                Which context tokens, then which block slots, each slot attends to.
            embed_weight (`torch.Tensor`):
                Target input embedding weight.
            lm_head_weight (`torch.Tensor`):
                Target output head weight.

        Returns:
            `tuple[torch.Tensor, torch.Tensor]`:
                Draft logits of shape `(A, B, vocab_size)` and confidence logits of shape `(A, B)`.
        """
        num_blocks, block_size = previous_ids.shape
        context = self.hidden_norm(self.fc(target_hidden))
        block_ids = torch.full_like(previous_ids, self.config.mask_token_id)
        block_ids[:, 0] = anchor_ids
        hidden = F.embedding(block_ids.flatten(), embed_weight)
        positions = (anchor_positions[:, None] + torch.arange(block_size, device=hidden.device)).flatten()
        for layer in self.layers:
            hidden = layer(hidden, positions, *layer.key_value(context, context_positions), mask)
        hidden = self.norm(hidden).view(num_blocks, block_size, -1)
        markov = self.markov_head.markov_w1(previous_ids)
        logits = F.linear(hidden, lm_head_weight) + self.markov_head.markov_w2(markov)
        confidence = self.confidence_head.proj(torch.cat([hidden, markov], -1).float()).squeeze(-1)
        return logits, confidence
