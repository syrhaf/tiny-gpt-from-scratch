"""Logits demo: convert embeddings into next-token scores."""

import torch
from torch import nn
import torch.nn.functional as F


def main() -> None:
    """Run embeddings through a linear layer and compute probabilities."""

    vocab_size = 10
    embedding_dim = 4
    token_ids = torch.tensor([1, 2, 3])
    next_token_targets = torch.tensor([2, 3, 4])

    embedding_layer = nn.Embedding(vocab_size, embedding_dim)
    output_layer = nn.Linear(embedding_dim, vocab_size)

    embedded_tokens = embedding_layer(token_ids)
    logits = output_layer(embedded_tokens)
    probabilities = F.softmax(logits, dim=-1)
    loss = F.cross_entropy(logits, next_token_targets)

    print("Logits shape:")
    print(logits.shape)
    print("\nProbabilities sum to:")
    print(probabilities.sum(dim=-1))
    print("\nNext-token targets:")
    print(next_token_targets)
    print("\nCross-entropy loss:")
    print(loss.item())


if __name__ == "__main__":
    main()

