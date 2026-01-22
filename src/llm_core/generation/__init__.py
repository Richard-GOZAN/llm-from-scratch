"""
Text Generation Module

Implements various text generation strategies and sampling methods.

Functions:
    generate: Advanced generation with temperature and top-k sampling
    get_strategy_description: Get description of sampling strategy
"""

from .generator import generate
from .strategies import get_strategy_description

__all__ = ["generate", "get_strategy_description"]
