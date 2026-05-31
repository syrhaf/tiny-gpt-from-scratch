"""Dataset helpers for next-token language modeling."""

from pathlib import Path

import torch

from src.tokenizer.word_tokenizer import WordTokenizer


class TextDataset:
    """Turns text into random input/target batches for next-token prediction."""

    def __init__(
        self,
        text: str,
        tokenizer: WordTokenizer,
        block_size: int,
        device: str = "cpu",
    ):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.device = device

        # Learning note:
        # Language-model training uses one long stream of token IDs. The batches
        # below will take short windows from this stream and ask the model to
        # predict the next token at every position.
        token_ids = tokenizer.encode(text, add_end_token=True)
        if len(token_ids) <= block_size:
            raise ValueError("Dataset needs more tokens than the configured block size.")
        self.data = torch.tensor(token_ids, dtype=torch.long, device=device)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        tokenizer: WordTokenizer,
        block_size: int,
        device: str = "cpu",
    ) -> "TextDataset":
        """Load text from disk and create a dataset."""

        text = Path(path).read_text(encoding="utf-8")
        return cls(text=text, tokenizer=tokenizer, block_size=block_size, device=device)

    def get_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a batch of input token IDs and next-token targets."""

        # Learning note:
        # If inputs are [Hello, AI, is], targets are [AI, is, cool].
        # Same text, shifted by one position. That is next-token prediction.
        max_start = len(self.data) - self.block_size - 1
        starts = torch.randint(0, max_start + 1, (batch_size,), device=self.device)

        input_examples = []
        target_examples = []

        for start in starts:
            input_start = start
            input_end = start + self.block_size

            target_start = start + 1
            target_end = start + self.block_size + 1

            input_example = self.data[input_start:input_end]
            target_example = self.data[target_start:target_end]

            input_examples.append(input_example)
            target_examples.append(target_example)

        inputs = torch.stack(input_examples)
        targets = torch.stack(target_examples)

        return inputs, targets
