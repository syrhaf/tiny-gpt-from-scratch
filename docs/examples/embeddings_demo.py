"""Embedding demo: convert token IDs into learned vectors."""

import torch
from torch import nn


def main() -> None:
    """Show how an embedding layer maps IDs to vectors."""

    vocab_size = 10
    embedding_dim = 4
    token_ids = torch.tensor([1, 2, 3])

    embedding_layer = nn.Embedding(vocab_size, embedding_dim)
    embedded_tokens = embedding_layer(token_ids)

    print("Token IDs:")
    print(token_ids)
    print("\nEmbedded tokens:")
    print(embedded_tokens)
    print("\nEmbedding shape:")
    print(embedded_tokens.shape)


if __name__ == "__main__":
    main()

