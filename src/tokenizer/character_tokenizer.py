"""Character-level tokenizer for tiny language-model experiments."""

from src.tokenizer.vocabulary import Vocabulary


class CharacterTokenizer:
    """Tokenizer that treats every character as one token."""

    def __init__(self, vocabulary: Vocabulary):
        self.vocabulary = vocabulary

    @classmethod
    def train_from_text(
        cls,
        text: str,
        min_frequency: int = 1,
    ) -> "CharacterTokenizer":
        """Build a character vocabulary from raw text."""

        characters = cls.tokenize(text)
        vocabulary = Vocabulary.build(characters, min_frequency=min_frequency)
        tokenizer = cls(vocabulary)

        return tokenizer

    @classmethod
    def tokenize(cls, text: str) -> list[str]:
        """Split text into one token per character."""

        characters = []

        for character in text:
            characters.append(character)

        return characters

    def encode(self, text: str, add_end_token: bool = False) -> list[int]:
        """Convert text characters into token IDs."""

        characters = self.tokenize(text)
        token_ids = self.vocabulary.encode_tokens(characters)

        if add_end_token:
            token_ids.append(self.vocabulary.end_id)

        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Convert token IDs back into text."""

        characters = self.vocabulary.decode_ids(token_ids)

        if skip_special_tokens:
            special_tokens = {
                self.vocabulary.pad_token,
                self.vocabulary.unknown_token,
                self.vocabulary.end_token,
            }

            clean_characters = []
            for character in characters:
                if character not in special_tokens:
                    clean_characters.append(character)

            characters = clean_characters

        text = "".join(characters)
        return text
