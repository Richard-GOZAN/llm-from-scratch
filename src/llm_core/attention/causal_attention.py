"""
Causal attention with masking for autoregressive language modeling.

This module implements causal (masked) self-attention, which prevents the model
from attending to future tokens. This is essential for autoregressive generation
where each token can only depend on previous tokens.
"""

import torch
import torch.nn as nn


class CausalAttention(nn.Module):
    """
    Causal self-attention with masking and dropout.
    This attention mechanism masks future tokens to ensure the model can only
    attend to previous positions in the sequence.
    
    Args:
        d_in (int): Input dimension
        d_out (int): Output dimension
        context_length (int): Maximum sequence length (for creating mask)
        dropout (float): Dropout probability for attention weights
        qkv_bias (bool): Whether to use bias in QKV projections. Default: False
    """
    
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask", 
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        """
        Apply causal self-attention with masking.
        
        Args:
            x (torch.Tensor): Input of shape (batch_size, num_tokens, d_in)
            
        Returns:
            torch.Tensor: Output of shape (batch_size, num_tokens, d_out)
        
        Note:
            If num_tokens < context_length, only the relevant part of the
            mask is used.
        """
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        attn_scores = queries @ keys.transpose(1, 2)
        
        # Apply causal mask (mask future tokens)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        context_vec = attn_weights @ values
        return context_vec
