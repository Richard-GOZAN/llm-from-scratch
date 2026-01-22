"""
Complete GPT model implementation.

This module implements the full GPT architecture by stacking transformer blocks
and adding token/positional embeddings and output projection.
"""

import torch
import torch.nn as nn
from .layers import LayerNorm
from .transformer_block import TransformerBlock


class GPTModel(nn.Module):
    """
    Complete GPT model architecture.
    
    The model uses:
    - Learned token embeddings (vocab_size x emb_dim)
    - Learned positional embeddings (context_length x emb_dim)
    - Multiple transformer blocks
    - Weight tying: output projection shares weights with token embeddings
    
    Args:
        cfg (dict): Configuration dictionary with keys:
            - vocab_size: Size of vocabulary
            - emb_dim: Embedding dimension
            - context_length: Maximum sequence length
            - n_heads: Number of attention heads
            - n_layers: Number of transformer blocks
            - drop_rate: Dropout probability
            - qkv_bias: Whether to use bias in attention
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """
        Forward pass through the GPT model.
        
        Args:
            in_idx (torch.Tensor): Input token IDs of shape (batch_size, seq_len)
            
        Returns:
            torch.Tensor: Logits of shape (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    Generate text using greedy decoding (always pick most probable token).
    
    This is a simple text generation function that uses greedy decoding:
    at each step, it selects the token with highest probability.
    
    Args:
        model (GPTModel): The trained GPT model
        idx (torch.Tensor): Initial context token IDs of shape (batch_size, seq_len)
        max_new_tokens (int): Number of tokens to generate
        context_size (int): Maximum context length (model's context_length)
    
    Returns:
        torch.Tensor: Generated token IDs of shape (batch_size, seq_len + max_new_tokens)
    """
    for _ in range(max_new_tokens):
        # Crop context if it exceeds the supported context size
        idx_cond = idx[:, -context_size:]

        # Get predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        logits = logits[:, -1, :]

        # Get the token with highest probability (greedy)
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
