"""
Core layers for transformer architecture.

This module implements:
- LayerNorm: Layer normalization for stabilizing training
- GELU: Gaussian Error Linear Unit activation function
- FeedForward: Position-wise feed-forward network

These are fundamental building blocks used in each transformer block.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """
    Layer normalization with learnable scale and shift parameters.
    It normalizes activations across the feature dimension,
    which helps stabilize training and allows for higher learning rates.
    
    Args:
        emb_dim (int): Embedding dimension to normalize
        eps (float): Small constant for numerical stability. Default: 1e-5
    """
    
    def __init__(self, emb_dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        """
        Apply layer normalization.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, emb_dim)
            
        Returns:
            torch.Tensor: Normalized tensor of same shape as input
        """
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """
    Gaussian Error Linear Unit (GELU) activation function.

    GELU is a smooth approximation to ReLU that weights inputs by their magnitude
    rather than gating them by their sign. It's used in GPT-2, BERT, and most
    modern transformers.
    """
    
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Apply GELU activation.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            torch.Tensor: Activated tensor of same shape as input
        """
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    
    This is a simple two-layer MLP applied independently to each position.
    The hidden layer typically has 4x the embedding dimension.
    
    Args:
        cfg (dict): Configuration dictionary with 'emb_dim' key
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        """
        Apply feed-forward network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, emb_dim)
            
        Returns:
            torch.Tensor: Output tensor of same shape as input
        """
        return self.layers(x)
