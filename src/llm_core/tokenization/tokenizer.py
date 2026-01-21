"""
Simple tokenizer implementation based on regex pattern matching.

This module provides a basic tokenizer that splits text using regex patterns.
It serves as an educational example before moving to more sophisticated
tokenization methods like BPE (Byte Pair Encoding).
"""

import re


class SimpleTokenizer:
    """
    A simple regex-based tokenizer for educational purposes.
    
    This tokenizer splits text into tokens using a regex pattern that captures:
    - Words (sequences of letters)
    - Numbers (sequences of digits)
    - Punctuation and special characters
    - Whitespace
    
    Attributes:
        str_to_int (dict): Mapping from string tokens to integer IDs
        int_to_str (dict): Mapping from integer IDs to string tokens
    """
    
    def __init__(self, vocab):
        """
        Initialize the tokenizer with a vocabulary.
        
        Args:
            vocab (dict): Dictionary mapping tokens (str) to IDs (int)
        """
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}
    
    def encode(self, text):
        """
        Encode text into a list of token IDs.
        
        Args:
            text (str): Input text to tokenize
            
        Returns:
            list: List of integer token IDs
            
        Raises:
            KeyError: If a token is not in the vocabulary
        """
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        ids = [self.str_to_int[token] for token in preprocessed]
        return ids
    
    def decode(self, ids):
        """
        Decode a list of token IDs back into text.
        
        Args:
            ids (list): List of integer token IDs
            
        Returns:
            str: Decoded text
        """
        text = " ".join([self.int_to_str[i] for i in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text


def build_vocab(text):
    """
    Build a vocabulary from text by extracting unique tokens.
    
    This function:
    1. Splits text using the same regex pattern as SimpleTokenizer
    2. Creates a sorted list of unique tokens
    3. Adds special tokens (<|endoftext|> and <|unk|>)
    4. Returns a dictionary mapping tokens to IDs
    
    Args:
        text (str): Input text to build vocabulary from
        
    Returns:
        dict: Vocabulary mapping tokens (str) to IDs (int)
    """
    preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', text)
    preprocessed = [item.strip() for item in preprocessed if item.strip()]
    
    all_tokens = sorted(set(preprocessed))
    all_tokens.extend(["<|endoftext|>", "<|unk|>"])
    
    vocab = {token: integer for integer, token in enumerate(all_tokens)}
    return vocab


def get_tiktoken_tokenizer(model_name="gpt2"):
    """
    Get a tiktoken tokenizer for GPT models.
    
    Tiktoken is OpenAI's fast BPE tokenizer used in GPT-2, GPT-3, and GPT-4.
    It's significantly more efficient than training a BPE tokenizer from scratch.
    
    Args:
        model_name (str): Model name for tokenizer encoding.
                         Options: "gpt2", "gpt-3.5-turbo", "gpt-4"
                         Default: "gpt2"
    
    Returns:
        tiktoken.Encoding: Tiktoken tokenizer instance
    """
    import tiktoken
    return tiktoken.get_encoding(model_name)
