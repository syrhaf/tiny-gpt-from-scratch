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

    for _ in range(max_new_tokens):
        # Learning note:
        # GPT generation is autoregressive: predict one token, append it, then use
        # the longer sequence to predict the next token.
        context = generated[:, -model.config.block_size :]
        logits = model(context)["logits"][:, -1, :]

        # Learning note:
        # Temperature controls randomness. Lower values make choices sharper;
        # higher values make the model explore more.
        logits = logits / max(temperature, 1e-6)

        if top_k is not None:
            # Learning note:
            # top_k sampling keeps only the strongest candidate tokens. This often
            # makes tiny models generate less chaotic text.
            values, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
            logits[logits < values[:, [-1]]] = float("-inf")

        probabilities = F.softmax(logits, dim=-1)

        # Learning note:
        # multinomial samples from the probability distribution instead of always
        # choosing argmax. That is why generation can vary between runs.
        next_id = torch.multinomial(probabilities, num_samples=1)
        generated = torch.cat([generated, next_id], dim=1)

    return generated[0].tolist()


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
