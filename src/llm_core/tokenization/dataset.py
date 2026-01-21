"""
Dataset and DataLoader utilities for GPT training.

This module implements:
- GPTDatasetV1: Dataset with sliding window approach for text sequences
- create_dataloader_v1: Utility to create DataLoader with tiktoken tokenizer

The sliding window approach creates overlapping sequences from the text,
which is essential for training autoregressive language models.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import tiktoken


class GPTDatasetV1(Dataset):
    """
    PyTorch Dataset for GPT training using sliding window approach.
    
    This dataset:
    1. Tokenizes the entire input text
    2. Uses a sliding window to create overlapping sequences
    3. Creates input-target pairs where target is shifted by 1 token
    
    The sliding window ensures we use all available training data efficiently
    while maintaining the context length required by the model.
    
    Attributes:
        tokenizer: Tokenizer instance (e.g., tiktoken encoder)
        input_ids (list): List of input token ID tensors
        target_ids (list): List of target token ID tensors (shifted by 1)
    """
    
    def __init__(self, txt, tokenizer, max_length, stride):
        """
        Initialize the dataset with text and tokenization parameters.
        
        Args:
            txt (str): Input text to create dataset from
            tokenizer: Tokenizer with encode() method (e.g., tiktoken.Encoding)
            max_length (int): Maximum sequence length (context window)
            stride (int): Step size for sliding window. 
        """
        self.tokenizer = tokenizer
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """
        Get a single input-target pair.
        
        Args:
            idx (int): Index of the sample
            
        Returns:
            tuple: (input_ids, target_ids) where both are torch.Tensor
        """
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True, 
                         num_workers=0, tokenizer_name="gpt2"):
    """
    Create a DataLoader for GPT training with tiktoken tokenizer.
    
    Args:
        txt (str): Input text for training
        batch_size (int): Number of sequences per batch. Default: 4
        max_length (int): Maximum sequence length (context window). Default: 256
        stride (int): Sliding window stride. Default: 128 (50% overlap)
        shuffle (bool): Whether to shuffle data. Default: True
        drop_last (bool): Drop last incomplete batch. Default: True
        num_workers (int): Number of subprocesses for data loading. Default: 0
        tokenizer_name (str): Tiktoken model name. Default: "gpt2"
    
    Returns:
        DataLoader: PyTorch DataLoader ready for training
    """
    tokenizer = tiktoken.get_encoding(tokenizer_name)
    
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        drop_last=drop_last, 
        num_workers=num_workers
    )
    
    return dataloader
