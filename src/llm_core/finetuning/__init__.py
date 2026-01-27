"""
Fine-tuning Module

Utilities for fine-tuning GPT models on classification tasks.

Components:
    - data_utils: Download and prepare datasets
    - finetune_trainer: Training loop for classification
    
Functions:
    - prepare_spam_dataset: Complete dataset preparation pipeline
    - train_classifier_simple: Classification training loop
    - plot_values: Visualization of training metrics
"""

from .data_utils import (
    download_and_unzip_spam_data,
    create_balanced_dataset,
    random_split,
    prepare_spam_dataset
)
from .finetune_trainer import (
    train_classifier_simple,
    plot_values
)

__all__ = [
    "download_and_unzip_spam_data",
    "create_balanced_dataset",
    "random_split",
    "prepare_spam_dataset",
    "train_classifier_simple",
    "plot_values",
]
