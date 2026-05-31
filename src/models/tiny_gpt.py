"""A compact GPT-style language model for educational experiments."""

import torch
from torch import nn
import torch.nn.functional as F

from src.config import TinyGPTConfig
from src.models.transformer_block import TransformerBlock


class TinyGPT(nn.Module):
    """PyTorch implementation of a small GPT-style transformer."""

    def __init__(self, config: TinyGPTConfig):
        super().__init__()
        self.config = config

        # Learning note:
        # Token embeddings answer: "what token is this?"
        # Position embeddings answer: "where is this token in the sequence?"
        # GPT-style models need both because attention alone does not know order.
        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.position_embedding = nn.Embedding(config.block_size, config.embedding_dim)

        # Learning note:
        # Stacking blocks lets the model build richer context. Early layers learn
        # simple relationships; later layers can combine those into stronger patterns.
        transformer_blocks = []
        for layer_index in range(config.num_layers):
            block = TransformerBlock(
                embedding_dim=config.embedding_dim,
                block_size=config.block_size,
                dropout=config.dropout,
            )
            transformer_blocks.append(block)

        self.blocks = nn.ModuleList(transformer_blocks)
        self.final_norm = nn.LayerNorm(config.embedding_dim)

        # Learning note:
        # The language-model head turns each final token vector into vocab-sized
        # logits. One row of logits means "scores for every possible next token."
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size)

    def forward(
        self,
        token_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        """Return logits, optional loss, and optional attention weights."""

        if token_ids.ndim == 1:
            # The model expects a batch dimension. A single sequence like [1, 2, 3]
            # becomes [[1, 2, 3]] so the shape is [batch, sequence].
            batch_dimension = 0
            token_ids = token_ids.unsqueeze(batch_dimension)

        batch_size, sequence_length = token_ids.shape
        if sequence_length > self.config.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block size "
                f"{self.config.block_size}."
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        positions = positions.unsqueeze(0)
        positions = positions.expand(batch_size, sequence_length)

        # Learning note:
        # The model starts with token meaning plus token position. After this line,
        # each item has shape [batch, sequence, embedding_dim].
        token_vectors = self.token_embedding(token_ids)
        position_vectors = self.position_embedding(positions)
        hidden_states = token_vectors + position_vectors
        attention_maps = []

        for block in self.blocks:
            if return_attention:
                hidden_states, attention_weights = block(
                    hidden_states,
                    return_attention=True,
                )
                attention_maps.append(attention_weights)
            else:
                hidden_states = block(hidden_states)

        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if targets is not None:
            # Learning note:
            # Cross entropy compares all predicted next-token logits with the true
            # next-token IDs. Flattening lets PyTorch treat every position as one
            # training example.
            vocab_size = logits.size(-1)
            let_pytorch_count_rows = -1
            flat_logits = logits.reshape(let_pytorch_count_rows, vocab_size)
            flat_targets = targets.reshape(let_pytorch_count_rows)

            loss = F.cross_entropy(
                flat_logits,
                flat_targets,
            )

        attention_output = None
        if return_attention:
            attention_output = attention_maps

        return {
            "logits": logits,
            "loss": loss,
            "attention": attention_output,
        }
