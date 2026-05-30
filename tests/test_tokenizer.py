from src.tokenizer.word_tokenizer import WordTokenizer


def test_word_tokenizer_round_trip_keeps_known_words():
    tokenizer = WordTokenizer.train_from_text("Hello AI world.")

    token_ids = tokenizer.encode("Hello AI world.", add_end_token=True)
    decoded = tokenizer.decode(token_ids)

    assert decoded == "Hello AI world."


def test_unknown_token_is_used_for_unseen_words():
    tokenizer = WordTokenizer.train_from_text("Hello AI")

    token_ids = tokenizer.encode("unseen")

    assert token_ids == [tokenizer.vocabulary.unknown_id]

