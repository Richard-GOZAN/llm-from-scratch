"""
Tokenization Module

Handles text tokenization, vocabulary creation, and dataset preparation for training.

This module implements:
    - Simple tokenizer based on regex splitting
    - Byte Pair Encoding (BPE) using tiktoken
    - GPT dataset with sliding window approach
    - DataLoader creation utilities

Classes:
    SimpleTokenizer: Simple regex-based tokenizer
    GPTDatasetV1: Dataset class for GPT training with sliding window

Functions:
    build_vocab: Build vocabulary from text
    get_tiktoken_tokenizer: Get tiktoken encoder
    create_dataloader_v1: Create DataLoader for GPT training
"""

from .tokenizer import SimpleTokenizer, build_vocab, get_tiktoken_tokenizer
from .dataset import GPTDatasetV1, create_dataloader_v1

__all__ = [
    "SimpleTokenizer",
    "build_vocab",
    "get_tiktoken_tokenizer",
    "GPTDatasetV1",
    "create_dataloader_v1",
]
