"""Command-line training entry point.

Run from the repository root:
    python -m src.training.train
"""

from pathlib import Path

import torch

from src.config import TinyGPTConfig, TrainingConfig
from src.models.tiny_gpt import TinyGPT
from src.tokenizer.word_tokenizer import WordTokenizer
from src.training.dataset import TextDataset
from src.training.trainer import train_model
from src.utils.seed import set_seed


def main() -> None:
    """Train a tiny GPT-style model on the sample text files."""

    train_path = Path("data/train.txt")
    val_path = Path("data/val.txt")
    train_text = train_path.read_text(encoding="utf-8")
    val_text = val_path.read_text(encoding="utf-8")

    training_config = TrainingConfig()
    set_seed(training_config.seed)

    # Learning note:
    # The tokenizer is built from the training text only. This mirrors real ML
    # practice: validation data should test generalization, not define the training setup.
    tokenizer = WordTokenizer.train_from_text(train_text)
    model_config = TinyGPTConfig(
        vocab_size=tokenizer.vocabulary.size,
        block_size=16,
        embedding_dim=64,
        num_layers=2,
        dropout=0.1,
    )

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model = TinyGPT(model_config).to(device)

    # Learning note:
    # The train and validation datasets share the same tokenizer and model config,
    # so the token IDs and sequence length mean the same thing in both splits.
    train_dataset = TextDataset(
        text=train_text,
        tokenizer=tokenizer,
        block_size=model_config.block_size,
        device=device,
    )
    val_dataset = TextDataset(
        text=val_text,
        tokenizer=tokenizer,
        block_size=model_config.block_size,
        device=device,
    )

    result = train_model(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        training_config=training_config,
        vocabulary=tokenizer.vocabulary,
    )
    print(f"saved checkpoint to {result.checkpoint_path}")


if __name__ == "__main__":
    main()
