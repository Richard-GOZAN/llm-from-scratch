"""
Inference utilities for text classification models.

This module exposes a clean public API for loading and running
finetuned classification models. Implementation details are
encapsulated in core.py.
"""

from .core import (
    GPT2_SMALL_CONFIG,
    load_classifier,
    classify_text,
    classify_batch
)

__all__ = [
    "GPT2_SMALL_CONFIG",
    "load_classifier",
    "classify_text",
    "classify_batch"
]

__version__ = "1.0.0"
