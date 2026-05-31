"""Configuration objects for the tiny GPT project.

The model is intentionally small so the full training loop can be understood
from a single laptop-friendly repository.
"""

from dataclasses import asdict, dataclass


@dataclass
class TinyGPTConfig:
    """Hyperparameters for the GPT-style language model."""

    vocab_size: int
    block_size: int = 16
    embedding_dim: int = 64
    num_layers: int = 2
    dropout: float = 0.1

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation of the config."""

        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "TinyGPTConfig":
        """Create a config from data loaded from a checkpoint."""

        vocab_size = values["vocab_size"]
        block_size = values["block_size"]
        embedding_dim = values["embedding_dim"]
        num_layers = values["num_layers"]
        dropout = values["dropout"]

        config = cls(
            vocab_size=vocab_size,
            block_size=block_size,
            embedding_dim=embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        return config


@dataclass
class TrainingConfig:
    """Training settings used by the example trainer."""

    batch_size: int = 16
    max_steps: int = 500
    learning_rate: float = 3e-3
    eval_interval: int = 100
    eval_batches: int = 20
    checkpoint_path: str = "checkpoints/tiny_gpt.pt"
    seed: int = 42
