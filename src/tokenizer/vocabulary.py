"""Vocabulary handling for a beginner-friendly word tokenizer."""

from collections import Counter
from dataclasses import dataclass


@dataclass
class Vocabulary:
    """Maps tokens to integer IDs and back again."""

    token_to_id: dict[str, int]

    pad_token: str = "<PAD>"
    unknown_token: str = "<UNK>"
    end_token: str = "<END>"

    @classmethod
    def build(cls, tokens: list[str], min_frequency: int = 1) -> "Vocabulary":
        """Build a deterministic vocabulary from a token stream."""

        # Learning note:
        # Special tokens are reserved IDs that give the model a way to represent
        # padding, unknown words, and sequence endings. Real LLM tokenizers also
        # reserve IDs for control tokens and chat formatting.
        special_tokens = [cls.pad_token, cls.unknown_token, cls.end_token]
        
        
        counts = Counter(tokens) # go through the list use each string as a key count how many times each string appears
        
        print("Token counts:", counts)

        # Sorting keeps the vocabulary stable between runs. This matters because
        # token ID 7 must mean the same token during training and inference.
        learned_tokens = sorted(
            token
            for token, count in counts.items()
            if count >= min_frequency and token not in special_tokens
        )
        all_tokens = special_tokens + learned_tokens
        return cls({token: index for index, token in enumerate(all_tokens)})

    @property
    def id_to_token(self) -> dict[int, str]:
        """Return the reverse ID-to-token mapping."""

        return {token_id: token for token, token_id in self.token_to_id.items()}

    @property
    def size(self) -> int:
        """Return the number of tokens in the vocabulary."""

        return len(self.token_to_id)

    @property
    def unknown_id(self) -> int:
        """Return the integer ID for unknown tokens."""

        return self.token_to_id[self.unknown_token]

    @property
    def end_id(self) -> int:
        """Return the integer ID used to mark sequence endings."""

        return self.token_to_id[self.end_token]

    def encode_tokens(self, tokens: list[str]) -> list[int]:
        """Convert tokens into integer token IDs."""

        # Learning note:
        # Neural networks do not read strings directly. This is the point where
        # human-readable tokens become integer IDs that can enter an embedding table.
        return [self.token_to_id.get(token, self.unknown_id) for token in tokens]

    def decode_ids(self, token_ids: list[int]) -> list[str]:
        """Convert integer token IDs back into tokens."""

        lookup = self.id_to_token
        return [lookup.get(token_id, self.unknown_token) for token_id in token_ids]

    def to_dict(self) -> dict:
        """Return checkpoint-friendly vocabulary data."""

        return {
            "token_to_id": self.token_to_id,
            "pad_token": self.pad_token,
            "unknown_token": self.unknown_token,
            "end_token": self.end_token,
        }

    @classmethod
    def from_dict(cls, values: dict) -> "Vocabulary":
        """Load a vocabulary from checkpoint data."""

        return cls(**values)
