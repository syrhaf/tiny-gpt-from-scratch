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

        # Counter goes through the token list and counts how many times each
        # token appears. It behaves like a dictionary: token -> count.
        counts = Counter(tokens)
        print("Token counts:", counts)

        # Sorting keeps the vocabulary stable between runs. This matters because
        # token ID 7 must mean the same token during training and inference.
        learned_tokens = []
        for token, count in counts.items():
            token_is_common_enough = count >= min_frequency
            token_is_not_special = token not in special_tokens

            if token_is_common_enough and token_is_not_special:
                learned_tokens.append(token)

        learned_tokens = sorted(learned_tokens)

        all_tokens = special_tokens + learned_tokens

        token_to_id = {}
        for index, token in enumerate(all_tokens):
            token_to_id[token] = index

        return cls(token_to_id)

    @property
    def id_to_token(self) -> dict[int, str]:
        """Return the reverse ID-to-token mapping."""

        id_to_token = {}
        for token, token_id in self.token_to_id.items():
            id_to_token[token_id] = token

        return id_to_token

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
        token_ids = []

        for token in tokens:
            token_id = self.token_to_id.get(token, self.unknown_id)
            token_ids.append(token_id)

        return token_ids

    def decode_ids(self, token_ids: list[int]) -> list[str]:
        """Convert integer token IDs back into tokens."""

        lookup = self.id_to_token
        tokens = []

        for token_id in token_ids:
            token = lookup.get(token_id, self.unknown_token)
            tokens.append(token)

        return tokens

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

        token_to_id = values["token_to_id"]
        pad_token = values["pad_token"]
        unknown_token = values["unknown_token"]
        end_token = values["end_token"]

        vocabulary = cls(
            token_to_id=token_to_id,
            pad_token=pad_token,
            unknown_token=unknown_token,
            end_token=end_token,
        )

        return vocabulary
