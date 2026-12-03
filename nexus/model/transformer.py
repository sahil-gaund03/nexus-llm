"""Decoder-only Transformer block and language model for NEXUS-LLM."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nexus.model.attention import CausalSelfAttention
from nexus.model.config import ModelConfig
from nexus.model.embeddings import TokenAndPositionalEmbedding


class FeedForward(nn.Module):
    """Position-wise two-layer MLP (`d_model -> d_ff -> d_model`) with GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform `(B, T, d_model)` -> `(B, T, d_model)`."""
        return self.dropout(self.fc_out(self.act(self.fc_in(x))))


class TransformerBlock(nn.Module):
    """Pre-Norm decoder block: LayerNorm -> CausalSelfAttention -> Residual -> MLP."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and MLP with residual connections on `(B, T, d_model)`."""
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NexusTransformer(nn.Module):
    """Decoder-only causal Transformer language model initialized from random weights."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embeddings = TokenAndPositionalEmbedding(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.weight_tying:
            # Share token embedding and output projection weights to save parameters.
            self.lm_head.weight = self.embeddings.token_embedding.weight

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers) for depth stability.
        resid_std = config.init_std / math.sqrt(2 * config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits `(B, T, vocab_size)` and optional cross-entropy loss.

        Args:
            input_ids: LongTensor `(B, T)` of token indices.
            targets: Optional LongTensor `(B, T)` of shifted next-token indices.
            ignore_index: Target token value ignored by cross-entropy (e.g., PAD ID).

        Returns:
            Tuple `(logits, loss)` where `logits` has shape `(B, T, vocab_size)` and
            `loss` is a scalar tensor when `targets` is provided, else `None`.
        """
        x = self.embeddings(input_ids)  # (B, T, d_model)
        for block in self.blocks:
            x = block(x)  # (B, T, d_model)
        x = self.ln_final(x)  # (B, T, d_model)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match input_ids {tuple(input_ids.shape)}"
                )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return exact unique parameter count from PyTorch modules (deduplicating tied weights)."""
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)
