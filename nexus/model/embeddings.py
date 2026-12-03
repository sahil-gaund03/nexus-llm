"""Token and learned positional embeddings for NEXUS-LLM."""

import torch
import torch.nn as nn

from nexus.model.config import ModelConfig


class TokenAndPositionalEmbedding(nn.Module):
    """Maps integer token IDs `(B, T)` to dense hidden vectors `(B, T, d_model)`.

    Combines a vocabulary embedding lookup with learned absolute position embeddings
    and applies dropout before entering the Transformer decoder stack.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.context_length = config.context_length
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.context_length, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            input_ids: LongTensor of shape `(B, T)` with `T <= context_length`.

        Returns:
            FloatTensor of shape `(B, T, d_model)`.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (B, T), got shape {tuple(input_ids.shape)}")
        _, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds context_length {self.context_length}"
            )

        positions = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
        # (B, T, d_model) + (T, d_model) -> broadcast to (B, T, d_model)
        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(positions)
        return self.dropout(tok_emb + pos_emb)
