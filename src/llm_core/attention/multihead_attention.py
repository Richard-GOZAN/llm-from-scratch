"""
Multi-head attention implementations.

This module provides:
- MultiHeadAttentionWrapper: Naive implementation stacking multiple heads
- MultiHeadAttention: Efficient implementation with weight splitting
- PyTorchMultiHeadAttention: Optimized version using PyTorch's built-in functions

Multi-head attention allows the model to attend to different representation
subspaces at different positions simultaneously.
"""

import torch
import torch.nn as nn


class MultiHeadAttentionWrapper(nn.Module):
    """
    Naive multi-head attention by stacking multiple CausalAttention heads.
    
    Args:
        d_in (int): Input dimension
        d_out (int): Output dimension per head
        context_length (int): Maximum sequence length
        dropout (float): Dropout probability
        num_heads (int): Number of attention heads
        qkv_bias (bool): Whether to use bias in QKV projections
    
    Note:
        Total output dimension = d_out * num_heads
    """
    
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        from .causal_attention import CausalAttention
        self.heads = nn.ModuleList([
            CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
            for _ in range(num_heads)
        ])

    def forward(self, x):
        """Concatenate outputs from all heads."""
        return torch.cat([head(x) for head in self.heads], dim=-1)


class MultiHeadAttention(nn.Module):
    """
    Efficient multi-head attention with weight splitting.
    
    Instead of creating separate modules for each head, this implementation:
    1. Projects input to Q, K, V with dimension (d_out * num_heads)
    2. Splits into num_heads
    3. Applies attention in parallel
    4. Concatenates and projects back
    
    This is the standard implementation used in transformers.
    
    Args:
        d_in (int): Input dimension
        d_out (int): Output dimension (typically same as d_in)
        context_length (int): Maximum sequence length
        dropout (float): Dropout probability
        num_heads (int): Number of attention heads
        qkv_bias (bool): Whether to use bias in QKV projections. Default: False
    """
    
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """
        Apply multi-head attention.
        
        Args:
            x (torch.Tensor): Input of shape (batch_size, num_tokens, d_in)
            
        Returns:
            torch.Tensor: Output of shape (batch_size, num_tokens, d_out)
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        # Split into multiple heads
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose to (batch, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Compute attention scores
        attn_scores = queries @ keys.transpose(2, 3)

        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Combine heads
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


class PyTorchMultiHeadAttention(nn.Module):
    """
    Multi-head attention using PyTorch's optimized functions.
    
    This implementation uses torch.nn.functional.scaled_dot_product_attention,
    which is highly optimized and supports FlashAttention on compatible GPUs.
    
    Benefits:
    - Faster inference and training
    - Lower memory usage
    - Automatic kernel selection
    - FlashAttention support
    
    Args:
        d_in (int): Input dimension
        d_out (int): Output dimension
        num_heads (int): Number of attention heads
        dropout (float): Dropout probability. Default: 0.0
        qkv_bias (bool): Whether to use bias in QKV projections. Default: False
    
    Note:
        This is the recommended implementation for production use.
    """
    
    def __init__(self, d_in, d_out, num_heads, dropout=0.0, qkv_bias=False):
        super().__init__()

        assert d_out % num_heads == 0, "d_out is indivisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.d_out = d_out

        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)
        self.proj = nn.Linear(d_out, d_out)
        self.dropout = dropout

    def forward(self, x):
        """
        Apply multi-head attention using PyTorch's optimized function.
        
        Args:
            x (torch.Tensor): Input of shape (batch_size, num_tokens, d_in)
            
        Returns:
            torch.Tensor: Output of shape (batch_size, num_tokens, d_out)
        """
        batch_size, num_tokens, embed_dim = x.shape

        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv

        use_dropout = 0. if not self.training else self.dropout

        context_vec = nn.functional.scaled_dot_product_attention(
            queries, keys, values, 
            attn_mask=None, 
            dropout_p=use_dropout, 
            is_causal=True
        )

        context_vec = context_vec.transpose(1, 2).contiguous().view(
            batch_size, num_tokens, self.d_out
        )
        context_vec = self.proj(context_vec)

        return context_vec
