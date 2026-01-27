"""
Spam Dataset for Classification Fine-tuning.

This module provides the SpamDataset class for loading and preprocessing
SMS spam data for binary classification tasks.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset


class SpamDataset(Dataset):
    """
    Dataset for spam/ham SMS classification.
    
    This dataset:
    - Loads data from CSV file
    - Tokenizes text with GPT-2 tokenizer
    - Truncates/pads sequences to max_length
    - Returns (input_ids, label) pairs
    
    Args:
        csv_file (str): Path to CSV file with 'Text' and 'Label' columns
        tokenizer: Tokenizer with encode() method (e.g., tiktoken)
        max_length (int, optional): Maximum sequence length. 
                                     If None, uses longest sequence in dataset
        pad_token_id (int): Token ID for padding. Default: 50256 (<|endoftext|>)
    
    Example:
        >>> import tiktoken
        >>> tokenizer = tiktoken.get_encoding("gpt2")
        >>> dataset = SpamDataset("train.csv", tokenizer, max_length=120)
        >>> input_ids, label = dataset[0]
        >>> print(f"Shape: {input_ids.shape}, Label: {label}")
    
    Note:
        - Labels: 0 = ham (not spam), 1 = spam
        - Sequences longer than max_length are truncated
        - Sequences shorter than max_length are padded with pad_token_id
    """
    
    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256):
        """Initialize dataset and pre-tokenize all texts."""
        self.data = pd.read_csv(csv_file)
        
        # Pre-tokenize all texts
        self.encoded_texts = [
            tokenizer.encode(text) for text in self.data["Text"]
        ]
        
        # Determine max_length
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            # Truncate sequences longer than max_length
            self.encoded_texts = [
                encoded_text[:self.max_length]
                for encoded_text in self.encoded_texts
            ]
        
        # Pad all sequences to max_length
        self.encoded_texts = [
            encoded_text + [pad_token_id] * (self.max_length - len(encoded_text))
            for encoded_text in self.encoded_texts
        ]
    
    def __getitem__(self, index):
        """
        Get a single sample.
        
        Args:
            index (int): Sample index
        
        Returns:
            tuple: (input_ids, label)
                - input_ids (torch.Tensor): Token IDs of shape (max_length,)
                - label (torch.Tensor): Scalar label (0 or 1)
        """
        encoded = self.encoded_texts[index]
        label = self.data.iloc[index]["Label"]
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(label, dtype=torch.long)
        )
    
    def __len__(self):
        """Return number of samples in dataset."""
        return len(self.data)
    
    def _longest_encoded_length(self):
        """
        Find the longest encoded sequence in the dataset.
        
        Returns:
            int: Length of longest sequence
        """
        max_length = 0
        for encoded_text in self.encoded_texts:
            encoded_length = len(encoded_text)
            if encoded_length > max_length:
                max_length = encoded_length
        return max_length
