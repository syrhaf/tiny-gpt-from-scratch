"""Causal self-attention for GPT-style language modeling."""

import math

import torch
from torch import nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Single-head masked self-attention.

    GPT models use a causal mask so each token can only attend to itself and
    earlier tokens. This prevents the model from seeing the future answer while
    learning next-token prediction.
    """

    def __init__(self, embedding_dim: int, block_size: int, dropout: float = 0.1):
        super().__init__()

        # Learning note:
        # Query, key, and value are three learned views of the same token vectors.
        # Queries ask "what am I looking for?", keys answer "what do I contain?",
        # and values carry the information that gets mixed together.
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.output = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # Learning note:
        # The lower-triangular mask is what makes this GPT-style. A token can see
        # earlier tokens, but it cannot peek at future targets during training.
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("causal_mask", mask.view(1, block_size, block_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply masked attention to a batch of token representations."""

        _batch_size, sequence_length, embedding_dim = hidden_states.shape

        queries = self.query(hidden_states)
        keys = self.key(hidden_states)
        values = self.value(hidden_states)

        # Learning note:
        # Matrix multiplication compares every query with every key. The result is
        # a score table: "how much should token i pay attention to token j?"
        attention_scores = queries @ keys.transpose(-2, -1)
        attention_scores = attention_scores / math.sqrt(embedding_dim)

        mask = self.causal_mask[:, :sequence_length, :sequence_length]
        attention_scores = attention_scores.masked_fill(mask == 0, float("-inf"))

        # Learning note:
        # Softmax turns raw attention scores into percentages that add up to 1.
        # Those percentages decide how strongly each value vector contributes.
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        context = attention_weights @ values
        output = self.output(context)

        if return_attention:
            return output, attention_weights
        return output
