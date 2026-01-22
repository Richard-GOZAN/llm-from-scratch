"""
Loss calculation utilities for training.

This module provides functions to calculate cross-entropy loss
for language modeling tasks, both for individual batches and
entire dataloaders.
"""

import torch
import torch.nn.functional as F


def calc_loss_batch(input_batch, target_batch, model, device):
    """
    Calculate cross-entropy loss for a single batch.
    
    Args:
        input_batch (torch.Tensor): Input token IDs of shape (batch_size, seq_len)
        target_batch (torch.Tensor): Target token IDs of shape (batch_size, seq_len)
        model (nn.Module): GPT model
        device (str): Device to run on ('cpu', 'cuda', or 'mps')
    
    Returns:
        torch.Tensor: Scalar loss value
    
    Note:
        Targets are shifted by 1 position compared to inputs (next-token prediction)
    """
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """
    Calculate average loss over a dataloader.
    
    This function is used for evaluation on train/validation sets.
    It computes the average loss without updating model parameters.
    
    Args:
        data_loader (DataLoader): DataLoader with input-target pairs
        model (nn.Module): GPT model
        device (str): Device to run on
        num_batches (int, optional): Number of batches to evaluate.
                                     If None, uses entire dataloader.
    
    Returns:
        float: Average loss over the batches
    """
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    
    return total_loss / num_batches
