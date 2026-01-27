"""
Classification Module

Provides utilities for fine-tuning GPT models for classification tasks.

Components:
    - SpamDataset: Dataset for spam/ham classification
    - Metrics: Accuracy calculation and evaluation
    - Classifier utilities: Text classification with finetuned models

Functions:
    - calc_accuracy_loader: Calculate accuracy on dataset
    - calc_loss_batch: Calculate classification loss
    - classify_review: Classify a single text sample
"""

from .spam_dataset import SpamDataset
from .metrics import (
    calc_accuracy_loader,
    calc_loss_batch,
    calc_loss_loader,
    evaluate_model
)

__all__ = [
    "SpamDataset",
    "calc_accuracy_loader",
    "calc_loss_batch",
    "calc_loss_loader",
    "evaluate_model",
]
