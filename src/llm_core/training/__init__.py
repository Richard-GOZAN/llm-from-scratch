"""
Training Module

Handles model training, evaluation, and checkpoint management.

Functions:
    train_model_simple: Main training loop
    evaluate_model: Evaluate on train/val sets
    calc_loss_batch: Calculate loss for single batch
    calc_loss_loader: Calculate average loss over dataloader
    save_checkpoint: Save model checkpoint
    load_checkpoint: Load model checkpoint
"""

from .trainer import (
    train_model_simple,
    evaluate_model,
    generate_and_print_sample,
    text_to_token_ids,
    token_ids_to_text,
)
from .loss import calc_loss_batch, calc_loss_loader
from .checkpoints import save_checkpoint, load_checkpoint

__all__ = [
    "train_model_simple",
    "evaluate_model",
    "generate_and_print_sample",
    "text_to_token_ids",
    "token_ids_to_text",
    "calc_loss_batch",
    "calc_loss_loader",
    "save_checkpoint",
    "load_checkpoint",
]
