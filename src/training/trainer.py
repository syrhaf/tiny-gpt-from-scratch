"""Training loop for the educational GPT model."""

from dataclasses import dataclass

import torch

from src.config import TrainingConfig
from src.models.tiny_gpt import TinyGPT
from src.training.dataset import TextDataset
from src.utils.checkpoints import save_checkpoint


@dataclass
class TrainingResult:
    """Summary returned after training."""

    final_train_loss: float
    final_val_loss: float | None
    checkpoint_path: str


@torch.no_grad()
def estimate_loss(
    model: TinyGPT,
    dataset: TextDataset,
    batch_size: int,
    eval_batches: int,
) -> float:
    """Estimate average loss on random batches from a dataset."""

    # Learning note:
    # During evaluation we turn off gradient tracking with @torch.no_grad().
    # This is faster and avoids accidentally updating the model while measuring it.
    model.eval()
    losses = []

    for batch_number in range(eval_batches):
        inputs, targets = dataset.get_batch(batch_size)
        output = model(inputs, targets=targets)
        losses.append(output["loss"].item())

    model.train()

    total_loss = sum(losses)
    number_of_losses = len(losses)
    average_loss = total_loss / number_of_losses

    return average_loss


def train_model(
    model: TinyGPT,
    train_dataset: TextDataset,
    training_config: TrainingConfig,
    val_dataset: TextDataset | None = None,
    vocabulary: object | None = None,
) -> TrainingResult:
    """Train the model and save a checkpoint."""

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
    )
    final_train_loss = 0.0
    final_val_loss = None

    for step in range(training_config.max_steps + 1):
        # Learning note:
        # Each training step repeats the same loop:
        # 1. sample text windows
        # 2. predict next tokens
        # 3. measure loss
        # 4. update weights
        inputs, targets = train_dataset.get_batch(training_config.batch_size)
        output = model(inputs, targets=targets)
        loss = output["loss"]

        # Learning note:
        # Gradients accumulate in PyTorch by default. zero_grad clears the old
        # gradients so this update is based only on the current batch.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        final_train_loss = loss.item()

        if step % training_config.eval_interval == 0:
            # Learning note:
            # Training loss shows how well the model fits the examples it sees.
            # Validation loss is more honest: it checks text held out from training.
            message = f"step {step:04d} | train loss {final_train_loss:.4f}"
            if val_dataset is not None:
                final_val_loss = estimate_loss(
                    model=model,
                    dataset=val_dataset,
                    batch_size=training_config.batch_size,
                    eval_batches=training_config.eval_batches,
                )
                message += f" | val loss {final_val_loss:.4f}"
            print(message)

    # Learning note:
    # A checkpoint needs both weights and vocabulary. Without the vocabulary,
    # token ID 12 might decode to the wrong word later.
    save_checkpoint(
        path=training_config.checkpoint_path,
        model=model,
        vocabulary=vocabulary,
        extra={"final_train_loss": final_train_loss, "final_val_loss": final_val_loss},
    )

    return TrainingResult(
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        checkpoint_path=training_config.checkpoint_path,
    )
