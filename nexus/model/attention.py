"""Explicit multi-head causal self-attention for NEXUS-LLM."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus.model.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using explicit, ONNX-friendly tensor operations.

    Avoids opaque fused kernels so every tensor shape is inspectable and browser ONNX
    export can lower standard MatMul/Softmax operations directly.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.d_model = config.d_model
        self.head_dim = config.head_dim

        # Combined QKV projection improves memory locality: (B, T, d_model) -> (B, T, 3 * d_model)
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask (1, 1, T_max, T_max): 1 = allowed, 0 = future token (masked).
        mask = torch.tril(
            torch.ones(config.context_length, config.context_length, dtype=torch.bool)
        )
        self.register_buffer(
            "causal_mask", mask.view(1, 1, config.context_length, config.context_length)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute causal self-attention over `(B, T, d_model)` -> `(B, T, d_model)`."""
        bsz, seq_len, d_model = x.shape
        if d_model != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}, got {d_model}")

        # 1. Project to Q, K, V: each (B, T, d_model)
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        # 2. Reshape into heads: (B, n_heads, T, head_dim)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. Scaled dot-product attention scores: (B, n_heads, T, T)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # 4. Mask out future positions (j > i) before softmax so no future info leaks
        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~causal, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # 5. Weighted sum of values: (B, n_heads, T, head_dim) -> (B, T, d_model)
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.resid_dropout(self.out_proj(context))
