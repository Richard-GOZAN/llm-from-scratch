"""
Checkpoint management for saving and loading models.

This module provides utilities to save model checkpoints during training
and load them for inference or continued training.
"""

import torch
from pathlib import Path


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """
    Save model checkpoint.
    
    Saves model state, optimizer state, and training metadata.
    
    Args:
        model (nn.Module): Model to save
        optimizer (Optimizer): Optimizer to save
        epoch (int): Current epoch number
        loss (float): Current loss value
        filepath (str or Path): Path to save checkpoint
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")


def load_checkpoint(model, optimizer, filepath, device='cpu'):
    """
    Load model checkpoint.
    
    Loads model state, optimizer state, and training metadata.
    
    Args:
        model (nn.Module): Model to load weights into
        optimizer (Optimizer): Optimizer to load state into
        filepath (str or Path): Path to checkpoint file
        device (str): Device to load to. Default: 'cpu'
    
    Returns:
        dict: Checkpoint metadata (epoch, loss)
    """
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded: {filepath}")
    return {
        'epoch': checkpoint['epoch'],
        'loss': checkpoint['loss']
    }
