"""
Pretrained Models Module

Functions for downloading and loading pretrained GPT-2 weights.

Functions:
    download_and_load_gpt2: Download GPT-2 weights from OpenAI
    load_weights_into_gpt: Map weights to our GPT model
"""

from .gpt2_loader import download_and_load_gpt2
from .weight_mapping import load_weights_into_gpt

__all__ = ["download_and_load_gpt2", "load_weights_into_gpt"]
