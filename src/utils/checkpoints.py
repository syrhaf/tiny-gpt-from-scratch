"""Checkpoint saving and loading."""

from pathlib import Path

import torch

from src.config import TinyGPTConfig
from src.models.tiny_gpt import TinyGPT
from src.tokenizer.vocabulary import Vocabulary


def save_checkpoint(
    path: str | Path,
    model: TinyGPT,
    vocabulary: Vocabulary | None = None,
    extra: dict | None = None,
) -> None:
    """Save model weights, config, and vocabulary data."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    # Learning note:
    # A useful checkpoint is more than weights. It also stores the model config
    # and vocabulary so inference can rebuild the same architecture later.
    payload = {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "vocabulary": vocabulary.to_dict() if vocabulary is not None else None,
        "extra": extra or {},
    }
    torch.save(payload, checkpoint_path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[TinyGPT, Vocabulary]:
    """Load a TinyGPT model and vocabulary from disk."""

    # Learning note:
    # map_location="cpu" makes checkpoints portable even if they were trained on
    # a GPU machine and later opened on a laptop.
    payload = torch.load(path, map_location=map_location)
    config = TinyGPTConfig.from_dict(payload["model_config"])
    model = TinyGPT(config)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    vocabulary_data = payload.get("vocabulary")
    if vocabulary_data is None:
        raise ValueError("Checkpoint does not include vocabulary data.")
    vocabulary = Vocabulary.from_dict(vocabulary_data)
    return model, vocabulary
