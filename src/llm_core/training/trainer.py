"""
Training utilities for GPT models.

This module provides the main training loop with:
- Periodic evaluation on train/val sets
- Sample text generation during training
- Progress tracking with tokens seen
"""

import torch
from .loss import calc_loss_batch, calc_loss_loader


def train_model_simple(model, train_loader, val_loader, optimizer, device, 
                       num_epochs, eval_freq, eval_iter, start_context, tokenizer):
    """
    Simple training loop for GPT model.
    
    This function implements a standard training loop with:
    - Forward pass -> Loss -> Backward pass -> Update
    - Periodic evaluation on train/val sets
    - Sample text generation after each epoch
    
    Args:
        model (nn.Module): GPT model to train
        train_loader (DataLoader): Training data
        val_loader (DataLoader): Validation data
        optimizer (Optimizer): PyTorch optimizer (e.g., AdamW)
        device (str): Device to train on ('cpu', 'cuda', 'mps')
        num_epochs (int): Number of training epochs
        eval_freq (int): Evaluate every N steps
        eval_iter (int): Number of batches for evaluation
        start_context (str): Starting text for sample generation
        tokenizer: Tokenizer with encode/decode methods
    
    Returns:
        tuple: (train_losses, val_losses, track_tokens_seen)
            - train_losses (list): Training losses at eval points
            - val_losses (list): Validation losses at eval points
            - track_tokens_seen (list): Number of tokens seen at eval points
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """
    Evaluate model on train and validation sets.
    
    Sets model to eval mode, calculates losses, then returns to train mode.
    
    Args:
        model (nn.Module): Model to evaluate
        train_loader (DataLoader): Training data
        val_loader (DataLoader): Validation data
        device (str): Device to use
        eval_iter (int): Number of batches to evaluate
    
    Returns:
        tuple: (train_loss, val_loss) as floats
    """
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """
    Generate and print sample text during training.
    
    This helps monitor training progress by generating text from
    a fixed starting context after each epoch.
    
    Args:
        model (nn.Module): Model to generate with
        tokenizer: Tokenizer with encode/decode methods
        device (str): Device to use
        start_context (str): Starting text for generation
    """
    from ..architecture import generate_text_simple
    
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, 
            idx=encoded,
            max_new_tokens=50, 
            context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(decoded_text.replace("\n", " "))
    
    model.train()


def text_to_token_ids(text, tokenizer):
    """
    Convert text to token IDs tensor.
    
    Args:
        text (str): Input text
        tokenizer: Tokenizer with encode method
    
    Returns:
        torch.Tensor: Token IDs of shape (1, seq_len)
    """
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    """
    Convert token IDs to text.
    
    Args:
        token_ids (torch.Tensor): Token IDs of shape (batch_size, seq_len)
        tokenizer: Tokenizer with decode method
    
    Returns:
        str: Decoded text
    """
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())
