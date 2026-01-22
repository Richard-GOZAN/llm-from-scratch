"""
Self-attention implementations.

This module implements two versions of self-attention mechanism:
- SelfAttention_v1: Using nn.Parameter for Query, Key, Value weights
- SelfAttention_v2: Using nn.Linear layers (more standard)

Self-attention allows the model to weigh the importance of different tokens
in the input sequence when processing each token.
"""

import torch
import torch.nn as nn


class SelfAttention_v1(nn.Module):
    """
    Self-attention mechanism using nn.Parameter for weight matrices.
    
    Args:
        d_in (int): Input dimension (embedding dimension)
        d_out (int): Output dimension (typically same as d_in)
    """
    
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        """
        Apply self-attention.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_in)
            
        Returns:
            torch.Tensor: Context vectors of shape (batch_size, seq_len, d_out)
        """
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value

        attn_scores = queries @ keys.transpose(1, 2)
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )

        context_vec = attn_weights @ values
        return context_vec


class SelfAttention_v2(nn.Module):
    """
    Self-attention mechanism using nn.Linear layers.
    
    This is a more standard implementation using nn.Linear for projections.
    It's functionally equivalent to v1 but more flexible (supports bias).
    
    Args:
        d_in (int): Input dimension
        d_out (int): Output dimension
        qkv_bias (bool): Whether to use bias in QKV projections. Default: False
    
    Note:
        This version is preferred over v1 for actual implementations.
    """
    
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """
        Apply self-attention.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, d_in)
            
        Returns:
            torch.Tensor: Context vectors of shape (batch_size, seq_len, d_out)
        """
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)

        context_vec = attn_weights @ values
        return context_vec
