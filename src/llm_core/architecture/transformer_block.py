"""
Transformer block implementation.

A transformer block consists of:
1. Multi-head self-attention with residual connection
2. Feed-forward network with residual connection
3. Layer normalization before each sub-layer (pre-norm)
4. Dropout after each sub-layer

This is the core building block that gets stacked to create the full GPT model.
"""

import torch.nn as nn
from ..attention import MultiHeadAttention
from .layers import LayerNorm, FeedForward


class TransformerBlock(nn.Module):
    """
    Single transformer block with attention and feed-forward layers.
    
    Args:
        cfg (dict): Configuration dictionary with keys:
            - emb_dim: Embedding dimension
            - n_heads: Number of attention heads
            - context_length: Maximum sequence length
            - drop_rate: Dropout probability
            - qkv_bias: Whether to use bias in attention QKV projections
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        """
        Apply transformer block.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, emb_dim)
            
        Returns:
            torch.Tensor: Output tensor of same shape as input
        """
        # Attention block with residual connection
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_resid(x)
        x = x + shortcut

        # Feed-forward block with residual connection
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_resid(x)
        x = x + shortcut

        return x
