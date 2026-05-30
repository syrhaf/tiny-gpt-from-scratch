"""Transformer block used by the tiny GPT model."""

import torch
from torch import nn

from src.models.attention import CausalSelfAttention


class TransformerBlock(nn.Module):
    """Attention, residual connections, layer norm, and feed-forward network."""

    def __init__(self, embedding_dim: int, block_size: int, dropout: float = 0.1):
        super().__init__()

        # Learning note:
        # LayerNorm keeps activations in a healthier range. This makes training
        # more stable as information moves through attention and MLP layers.
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feed_forward_norm = nn.LayerNorm(embedding_dim)
        self.attention = CausalSelfAttention(
            embedding_dim=embedding_dim,
            block_size=block_size,
            dropout=dropout,
        )

        # Learning note:
        # The feed-forward network is applied to each token position separately.
        # Attention mixes information across tokens; this MLP transforms each token.
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run one transformer block."""

        normalized = self.attention_norm(hidden_states)
        if return_attention:
            attention_output, attention_weights = self.attention(
                normalized,
                return_attention=True,
            )
        else:
            attention_output = self.attention(normalized)
            attention_weights = None

        # Learning note:
        # Residual connections add the new information to the old representation.
        # This helps gradients flow and lets the block refine tokens step by step.
        hidden_states = hidden_states + attention_output
        hidden_states = hidden_states + self.feed_forward(
            self.feed_forward_norm(hidden_states)
        )

        if return_attention:
            return hidden_states, attention_weights
        return hidden_states
