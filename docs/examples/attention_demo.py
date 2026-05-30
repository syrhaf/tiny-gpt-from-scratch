"""Attention demo: inspect causal attention weights."""

from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.attention import CausalSelfAttention  # noqa: E402


def main() -> None:
    """Run a toy sequence through causal self-attention."""

    torch.manual_seed(42)
    sequence_length = 4
    embedding_dim = 8

    hidden_states = torch.randn(1, sequence_length, embedding_dim)
    attention = CausalSelfAttention(
        embedding_dim=embedding_dim,
        block_size=sequence_length,
        dropout=0.0,
    )

    context, attention_weights = attention(hidden_states, return_attention=True)

    print("Input shape:")
    print(hidden_states.shape)
    print("\nContext shape:")
    print(context.shape)
    print("\nCausal attention weights:")
    print(attention_weights[0])


if __name__ == "__main__":
    main()

