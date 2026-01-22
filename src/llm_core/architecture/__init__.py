"""
GPT Architecture Module

Implements the complete GPT model architecture and its components.

This module contains:
    - Layer normalization
    - GELU activation function
    - Feed-forward network
    - Transformer block (attention + FFN + residual connections)
    - Complete GPT model

The architecture follows the GPT-2 design with:
    - Token and positional embeddings
    - Multiple transformer blocks
    - Final layer normalization
    - Output projection to vocabulary

Classes:
    LayerNorm: Layer normalization with learnable scale and shift
    GELU: Gaussian Error Linear Unit activation
    FeedForward: Position-wise feed-forward network
    TransformerBlock: Single transformer block with attention and FFN
    GPTModel: Complete GPT model architecture

Functions:
    generate_text_simple: Simple greedy text generation
"""

from .layers import LayerNorm, GELU, FeedForward
from .transformer_block import TransformerBlock
from .gpt_model import GPTModel, generate_text_simple

__all__ = [
    "LayerNorm",
    "GELU",
    "FeedForward",
    "TransformerBlock",
    "GPTModel",
    "generate_text_simple",
]
