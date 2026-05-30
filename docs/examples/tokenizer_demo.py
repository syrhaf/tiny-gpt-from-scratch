"""Tokenizer demo: text -> tokens -> token IDs -> decoded text."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.tokenizer.word_tokenizer import WordTokenizer  # noqa: E402


def main() -> None:
    """Build a tiny tokenizer and inspect its vocabulary."""

    text = "Hello AI world. Hello transformer world."
    tokenizer = WordTokenizer.train_from_text(text)
    token_ids = tokenizer.encode("Hello AI world.", add_end_token=True)

    print("Raw text:")
    print(text)
    print("\nTokens:")
    print(WordTokenizer.tokenize(text))
    print("\nVocabulary:")
    print(tokenizer.vocabulary.token_to_id)
    print("\nToken IDs:")
    print(token_ids)
    print("\nDecoded text:")
    print(tokenizer.decode(token_ids))


if __name__ == "__main__":
    main()

