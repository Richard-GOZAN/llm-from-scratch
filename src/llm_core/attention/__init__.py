"""
Attention Mechanisms Module

Implements various attention mechanisms used in transformer architectures.

This module provides a progression from simple to complex attention:
    1. Simple self-attention without trainable weights
    2. Self-attention with trainable Query, Key, Value projections
    3. Causal self-attention with masking for autoregressive generation
    4. Multi-head attention for parallel attention computations

Classes:
    SelfAttention_v1: Basic self-attention with trainable weights (matrix form)
    SelfAttention_v2: Self-attention using nn.Linear layers
    CausalAttention: Self-attention with causal masking and dropout
    MultiHeadAttentionWrapper: Naive multi-head implementation (stacking heads)
    MultiHeadAttention: Efficient multi-head attention with weight splitting
    PyTorchMultiHeadAttention: Optimized version using PyTorch's scaled_dot_product_attention
"""

from .self_attention import SelfAttention_v1, SelfAttention_v2
from .causal_attention import CausalAttention
from .multihead_attention import (
    MultiHeadAttentionWrapper,
    MultiHeadAttention,
    PyTorchMultiHeadAttention
)

__all__ = [
    "SelfAttention_v1",
    "SelfAttention_v2",
    "CausalAttention",
    "MultiHeadAttentionWrapper",
    "MultiHeadAttention",
    "PyTorchMultiHeadAttention",
]
