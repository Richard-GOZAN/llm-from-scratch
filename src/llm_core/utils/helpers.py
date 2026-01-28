"""
Helper utilities for training and evaluation.

This module provides various helper functions used across
the project for plotting, text conversion, and more.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, output_dir="outputs", filename="pretraining-loss-plot.pdf"):
    """
    Plot training and validation losses.
    
    Creates a dual-axis plot showing losses vs epochs and tokens seen.
    
    Args:
        epochs_seen (list): Epoch numbers at evaluation points
        tokens_seen (list): Number of tokens seen at evaluation points
        train_losses (list): Training losses
        val_losses (list): Validation losses
        output_dir (str): Directory to save the plot file
        filename (str): Name of the saved plot file
    """

    from pathlib import Path

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(5, 3))

    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()

    # Save to outputs directory
    output_path = Path(output_dir) / filename
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")
    
    plt.show()
