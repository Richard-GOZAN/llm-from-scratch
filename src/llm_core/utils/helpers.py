"""
Helper utilities for training and evaluation.

This module provides various helper functions used across
the project for plotting, text conversion, and more.
"""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    """
    Plot training and validation losses.
    
    Creates a dual-axis plot showing losses vs epochs and tokens seen.
    
    Args:
        epochs_seen (list): Epoch numbers at evaluation points
        tokens_seen (list): Number of tokens seen at evaluation points
        train_losses (list): Training losses
        val_losses (list): Validation losses
    
    Example:
        >>> plot_losses(epochs, tokens, train_losses, val_losses)
    """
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
    plt.savefig("loss-plot.pdf")
    plt.show()
