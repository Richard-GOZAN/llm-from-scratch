"""
Advanced text generation with sampling strategies.

This module implements various text generation strategies:
- Temperature sampling: Control randomness
- Top-k sampling: Limit vocabulary to k most likely tokens
- Combined strategies for best results
"""

import torch


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, 
             top_k=None, eos_id=None):
    """
    Generate text with advanced sampling strategies.
    
    This function supports:
    - Greedy decoding (temperature=0)
    - Temperature sampling (temperature>0)
    - Top-k sampling (top_k=K)
    - Early stopping with EOS token
    
    Args:
        model (nn.Module): Trained GPT model
        idx (torch.Tensor): Starting context of shape (batch_size, seq_len)
        max_new_tokens (int): Maximum number of tokens to generate
        context_size (int): Model's context length
        temperature (float): Sampling temperature. 
                            0.0 = greedy, >1.0 = more random. Default: 0.0
        top_k (int, optional): Keep only top k tokens. Default: None (no filtering)
        eos_id (int, optional): End-of-sequence token ID for early stopping
    
    Returns:
        torch.Tensor: Generated sequence of shape (batch_size, seq_len + new_tokens)
    
    Example:
        >>> # Greedy decoding
        >>> output = generate(model, start_ids, max_new_tokens=50, 
        ...                   context_size=1024, temperature=0.0)
        
        >>> # Creative generation
        >>> output = generate(model, start_ids, max_new_tokens=100,
        ...                   context_size=1024, temperature=0.8, top_k=50)
    
    Note:
        - temperature=0.0: Deterministic (always picks most likely)
        - temperature=1.0: Sample from full probability distribution
        - temperature>1.0: More random (flatter distribution)
        - temperature<1.0: Less random (sharper distribution)
        - top_k: Limits choices to k most probable tokens
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        
        with torch.no_grad():
            logits = model(idx_cond)
        
        logits = logits[:, -1, :]

        # Top-k filtering
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val, 
                torch.tensor(float("-inf")).to(logits.device), 
                logits
            )

        # Temperature sampling
        if temperature > 0.0:
            logits = logits / temperature
            
            # Numerical stability
            logits = logits - logits.max(dim=-1, keepdim=True).values
            
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            # Greedy decoding
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        # Early stopping with EOS
        if idx_next == eos_id:
            break

        idx = torch.cat((idx, idx_next), dim=1)

    return idx
