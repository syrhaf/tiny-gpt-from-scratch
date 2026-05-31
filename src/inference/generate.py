"""Text generation for the tiny GPT model."""

from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.tiny_gpt import TinyGPT
from src.tokenizer.word_tokenizer import WordTokenizer
from src.utils.checkpoints import load_checkpoint


@torch.no_grad()
def generate_token_ids(
    model: TinyGPT,
    seed_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> list[int]:
    """Generate token IDs autoregressively from a seed prompt."""

    model.eval()
    device = next(model.parameters()).device
    generated = torch.tensor([seed_ids], dtype=torch.long, device=device)

    for generation_step in range(max_new_tokens):
        # Learning note:
        # GPT generation is autoregressive: predict one token, append it, then use
        # the longer sequence to predict the next token.
        context_start = -model.config.block_size

        # This keeps only the latest tokens that fit inside the model's block size.
        # The colon means "take all batches"; context_start: means "from here to end".
        context = generated[:, context_start:]

        model_output = model(context)
        all_logits = model_output["logits"]
        last_token_position = -1

        # We only sample from the final position because that is the model's
        # prediction for the next token after the prompt.
        logits = all_logits[:, last_token_position, :]

        # Learning note:
        # Temperature controls randomness. Lower values make choices sharper;
        # higher values make the model explore more.
        minimum_temperature = 1e-6
        safe_temperature = max(temperature, minimum_temperature)
        logits = logits / safe_temperature

        if top_k is not None:
            # Learning note:
            # top_k sampling keeps only the strongest candidate tokens. This often
            # makes tiny models generate less chaotic text.
            vocab_size = logits.size(-1)
            number_of_tokens_to_keep = min(top_k, vocab_size)
            top_values, _top_indices = torch.topk(logits, k=number_of_tokens_to_keep)

            last_kept_token_position = -1
            lowest_top_value = top_values[:, last_kept_token_position]
            lowest_top_value = lowest_top_value.unsqueeze(1)

            logits_that_are_too_small = logits < lowest_top_value
            logits[logits_that_are_too_small] = float("-inf")

        probabilities = F.softmax(logits, dim=-1)

        # Learning note:
        # multinomial samples from the probability distribution instead of always
        # choosing argmax. That is why generation can vary between runs.
        next_id = torch.multinomial(probabilities, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)

    first_sequence = generated[0]
    generated_token_ids = first_sequence.tolist()

    return generated_token_ids


def generate_text(
    checkpoint_path: str | Path,
    prompt: str,
    max_new_tokens: int = 20,
    temperature: float = 0.8,
    top_k: int | None = 5,
) -> str:
    """Load a checkpoint and generate text from a prompt."""

    # Learning note:
    # Loading the checkpoint restores the trained weights and the exact vocabulary
    # used during training, which keeps token IDs consistent.
    model, vocabulary = load_checkpoint(checkpoint_path)
    tokenizer = WordTokenizer(vocabulary)
    seed_ids = tokenizer.encode(prompt)
    if not seed_ids:
        seed_ids = [vocabulary.end_id]
    generated_ids = generate_token_ids(
        model=model,
        seed_ids=seed_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return tokenizer.decode(generated_ids)


def main() -> None:
    """Small CLI for generation."""

    text = generate_text(
        checkpoint_path="checkpoints/tiny_gpt.pt",
        prompt="AI systems",
        max_new_tokens=20,
    )
    print(text)


if __name__ == "__main__":
    main()
