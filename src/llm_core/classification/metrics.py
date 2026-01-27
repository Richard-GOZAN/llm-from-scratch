"""
Metrics for classification tasks.

This module provides evaluation metrics for binary classification,
including accuracy calculation and model evaluation utilities.
"""

import torch


def calc_accuracy_loader(data_loader, model, device, num_batches=None):
    """
    Calculate accuracy on a data loader.
    
    This function evaluates the model's classification accuracy by:
    1. Getting predictions from the model (last token logits)
    2. Comparing with true labels
    3. Computing percentage of correct predictions
    
    Args:
        data_loader (DataLoader): DataLoader with (input_ids, labels)
        model (nn.Module): Model with classification head
        device (str): Device to run on
        num_batches (int, optional): Number of batches to evaluate.
                                      If None, uses entire dataloader.
    
    Returns:
        float: Accuracy as decimal (e.g., 0.95 for 95%)
    
    Note:
        - Model should be in eval mode before calling
        - Uses logits from LAST token position only
        - For classification, we only care about final prediction
    """
    model.eval()
    correct_predictions, num_examples = 0, 0
    
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)
            
            with torch.no_grad():
                # Get logits from last token position
                logits = model(input_batch)[:, -1, :]
            
            # Get predicted labels (argmax)
            predicted_labels = torch.argmax(logits, dim=-1)
            
            # Count correct predictions
            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    
    return correct_predictions / num_examples


def calc_loss_batch(input_batch, target_batch, model, device):
    """
    Calculate cross-entropy loss for a single batch.
    
    Unlike language modeling, we only compute loss on the LAST token,
    which represents the classification decision.
    
    Args:
        input_batch (torch.Tensor): Input token IDs of shape (batch_size, seq_len)
        target_batch (torch.Tensor): Labels of shape (batch_size,)
        model (nn.Module): Model with classification head
        device (str): Device to run on
    
    Returns:
        torch.Tensor: Scalar loss value
    """
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    
    # Get logits from last token position
    logits = model(input_batch)[:, -1, :]
    
    # Cross-entropy loss
    loss = torch.nn.functional.cross_entropy(logits, target_batch)
    
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """
    Calculate average loss over a data loader.
    
    Args:
        data_loader (DataLoader): DataLoader to evaluate
        model (nn.Module): Model to evaluate
        device (str): Device to run on
        num_batches (int, optional): Number of batches to evaluate
    
    Returns:
        float: Average loss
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


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """
    Evaluate model on train and validation sets.
    
    Sets model to eval mode, computes losses, then returns to train mode.
    
    Args:
        model (nn.Module): Model to evaluate
        train_loader (DataLoader): Training data
        val_loader (DataLoader): Validation data
        device (str): Device to use
        eval_iter (int): Number of batches to evaluate
    
    Returns:
        tuple: (train_loss, val_loss)
    """
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss
