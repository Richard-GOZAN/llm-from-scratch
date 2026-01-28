"""
Fine-tuning trainer for classification tasks.

This module provides the training loop adapted for classification,
including accuracy tracking and visualization.
"""

import torch
import matplotlib.pyplot as plt
from ..classification.metrics import calc_loss_batch, evaluate_model, calc_accuracy_loader


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, 
                            num_epochs, eval_freq, eval_iter):
    """
    Training loop for classification fine-tuning.
    
    This function implements a classification training loop with:
    - Loss calculation on last token only
    - Accuracy tracking after each epoch
    - Periodic evaluation during training
    
    Args:
        model (nn.Module): GPT model with classification head
        train_loader (DataLoader): Training data
        val_loader (DataLoader): Validation data
        optimizer (Optimizer): PyTorch optimizer
        device (str): Device to train on
        num_epochs (int): Number of training epochs
        eval_freq (int): Evaluate every N steps
        eval_iter (int): Number of batches for evaluation
    
    Returns:
        tuple: (train_losses, val_losses, train_accs, val_accs, examples_seen)
    """
    # Initialize tracking lists
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1
    
    # Main training loop
    for epoch in range(num_epochs):
        model.train()
        
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            
            examples_seen += input_batch.shape[0]
            global_step += 1
            
            # Periodic evaluation
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")
        
        # Calculate accuracy after each epoch
        train_accuracy = calc_accuracy_loader(
            train_loader, model, device, num_batches=eval_iter
        )
        val_accuracy = calc_accuracy_loader(
            val_loader, model, device, num_batches=eval_iter
        )
        
        print(f"Training accuracy: {train_accuracy*100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_accuracy*100:.2f}%")
        
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)
    
    return train_losses, val_losses, train_accs, val_accs, examples_seen


def plot_values(epochs_seen, examples_seen, train_values, val_values, label="loss", output_dir="outputs"):
    """
    Plot training and validation metrics.
    
    Creates a dual-axis plot showing metrics vs epochs and examples seen.
    
    Args:
        epochs_seen (list): Epoch numbers at evaluation points
        examples_seen (list): Number of examples seen at evaluation points
        train_values (list): Training metric values
        val_values (list): Validation metric values
        label (str): Metric name ('loss' or 'accuracy')
        output_dir (str): Directory to save plot (default: "outputs")
    """

    from pathlib import Path
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(5, 3))
    
    # Plot training and validation values
    ax1.plot(epochs_seen, train_values, label=f"Training {label}")
    ax1.plot(epochs_seen, val_values, linestyle="-.", label=f"Validation {label}")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel(label.capitalize())
    ax1.legend()
    
    # Create second x-axis for examples seen
    ax2 = ax1.twiny()
    ax2.plot(examples_seen, train_values, alpha=0)
    ax2.set_xlabel("Examples seen")
    
    fig.tight_layout()

    # Save with explicit name
    output_path = Path(output_dir) / f"finetuning-{label}-plot.pdf"
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
    
    plt.show()