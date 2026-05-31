"""A tiny word-level tokenizer.

This tokenizer is deliberately simple. It teaches the same pipeline used by
larger LLM systems: text -> tokens -> token IDs -> tensors.
"""

import re # this library specifies a set of strings that matches it; the functions in this module let you check if a particular string matches a given regular expression

from src.tokenizer.vocabulary import Vocabulary


class WordTokenizer:
    """Whitespace and punctuation-aware tokenizer for small demos."""

    # Learning note:
    # This regex keeps punctuation as separate tokens, so "world." becomes
    # ["world", "."]. That is closer to real tokenizers than a plain split().
    _token_pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    def __init__(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary

    @classmethod
    def train_from_text(cls, text: str, min_frequency: int = 1) -> "WordTokenizer":
        """Build a tokenizer vocabulary from raw text."""

        # Learning note:
        # "Training" this tokenizer means learning the vocabulary from text.
        # The model training later is separate: that learns neural network weights.
        tokens = cls.tokenize(text) # here we save all the non-overlapping matches
        vocabulary = Vocabulary.build(tokens, min_frequency=min_frequency)
        return cls(vocabulary)

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Split text into simple word and punctuation tokens."""

        return cls._token_pattern.findall(text) # Return all non-overlapping matches in a list of str

    def encode(self, text: str, add_end_token: bool = False) -> list[int]:
        """Convert raw text into token IDs."""

        tokens = self.tokenize(text)
        token_ids = self.vocabulary.encode_tokens(tokens)

        # Learning note:
        # Adding <END> teaches the model where a short sequence can stop.
        # This is a tiny version of how larger systems use special boundary tokens.
        if add_end_token:
            token_ids.append(self.vocabulary.end_id)
        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into readable text."""

        tokens = self.vocabulary.decode_ids(token_ids)
        if skip_special_tokens:
            special = {
                self.vocabulary.pad_token,
                self.vocabulary.unknown_token,
                self.vocabulary.end_token,
            }

            clean_tokens = []
            for token in tokens:
                if token not in special:
                    clean_tokens.append(token)

            tokens = clean_tokens
        return self._join_tokens(tokens)

    @staticmethod
    def _join_tokens(tokens: list[str]) -> str:
        """Join tokens while keeping punctuation readable."""

        # Learning note:
        # Decoding is not always a perfect inverse of encoding. Here we do a
        # small cleanup step so punctuation looks natural when IDs become text again.
        text = " ".join(tokens)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text
