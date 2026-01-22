"""
Sampling strategies for text generation.

This module provides explanations and utilities for different
sampling strategies used in text generation.
"""


def get_strategy_description(strategy):
    """
    Get description of a sampling strategy.
    
    Args:
        strategy (str): Strategy name ('greedy', 'temperature', 'top_k')
    
    Returns:
        str: Description of the strategy
    """
    descriptions = {
        'greedy': (
            "Greedy Decoding: Always selects the most probable token. "
            "Deterministic but can be repetitive."
        ),
        'temperature': (
            "Temperature Sampling: Controls randomness by scaling logits. "
            "temperature < 1.0 = less random, > 1.0 = more random."
        ),
        'top_k': (
            "Top-k Sampling: Limits vocabulary to k most likely tokens. "
            "Prevents very unlikely tokens from being selected."
        ),
    }
    return descriptions.get(strategy, "Unknown strategy")
