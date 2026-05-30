import torch

from src.config import TinyGPTConfig
from src.models.tiny_gpt import TinyGPT


def test_tiny_gpt_returns_logits_and_loss():
    config = TinyGPTConfig(
        vocab_size=12,
        block_size=8,
        embedding_dim=16,
        num_layers=1,
        dropout=0.0,
    )
    model = TinyGPT(config)
    token_ids = torch.randint(0, config.vocab_size, (2, config.block_size))
    targets = torch.randint(0, config.vocab_size, (2, config.block_size))

    output = model(token_ids, targets=targets, return_attention=True)

    assert output["logits"].shape == (2, config.block_size, config.vocab_size)
    assert output["loss"].ndim == 0
    assert len(output["attention"]) == config.num_layers

