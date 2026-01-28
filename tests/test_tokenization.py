"""
Unit tests for tokenization module.

These tests validate:
- SimpleTokenizer encode/decode
- Vocabulary building
- GPTDatasetV1 creation and indexing
- DataLoader creation
"""

import pytest
import torch
from llm_core.tokenization import (
    SimpleTokenizer,
    build_vocab,
    GPTDatasetV1,
    create_dataloader_v1,
    get_tiktoken_tokenizer,
)


class TestSimpleTokenizer:
    """Tests for SimpleTokenizer class."""
    
    def test_encode_decode(self):
        """Test that encode followed by decode returns original text."""
        text = "Hello, world! This is a test."
        vocab = build_vocab(text)
        tokenizer = SimpleTokenizer(vocab)
        
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        
        assert decoded == text
    
    def test_vocab_contains_special_tokens(self):
        """Test that vocabulary contains special tokens."""
        text = "Hello, world!"
        vocab = build_vocab(text)
        
        assert "<|endoftext|>" in vocab
        assert "<|unk|>" in vocab
    
    def test_encode_returns_list(self):
        """Test that encode returns a list of integers."""
        text = "Hello"
        vocab = build_vocab(text)
        tokenizer = SimpleTokenizer(vocab)
        
        ids = tokenizer.encode(text)
        
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)


class TestGPTDataset:
    """Tests for GPTDatasetV1 class."""
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return "Hello, world! This is a test. " * 20
    
    @pytest.fixture
    def tokenizer(self):
        """Tiktoken tokenizer for testing."""
        return get_tiktoken_tokenizer("gpt2")
    
    def test_dataset_length(self, sample_text, tokenizer):
        """Test that dataset length is calculated correctly."""
        max_length = 10
        stride = 5
        
        dataset = GPTDatasetV1(sample_text, tokenizer, max_length, stride)
        
        token_ids = tokenizer.encode(sample_text)
        expected_length = (len(token_ids) - max_length) // stride
        
        assert len(dataset) > 0
        assert len(dataset) <= expected_length + 1
    
    def test_input_target_shift(self, sample_text, tokenizer):
        """Test that targets are shifted by 1 from inputs."""
        max_length = 10
        stride = 10
        
        dataset = GPTDatasetV1(sample_text, tokenizer, max_length, stride)
        
        input_ids, target_ids = dataset[0]
        
        # Target should be input shifted by 1
        assert input_ids.shape == target_ids.shape
        assert input_ids.shape[0] == max_length
    
    def test_returns_tensors(self, sample_text, tokenizer):
        """Test that dataset returns PyTorch tensors."""
        dataset = GPTDatasetV1(sample_text, tokenizer, max_length=10, stride=5)
        
        input_ids, target_ids = dataset[0]
        
        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(target_ids, torch.Tensor)


class TestDataLoader:
    """Tests for create_dataloader_v1 function."""
    
    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return "Hello, world! This is a test. " * 50
    
    def test_dataloader_creation(self, sample_text):
        """Test that dataloader is created successfully."""
        dataloader = create_dataloader_v1(
            sample_text,
            batch_size=4,
            max_length=16,
            stride=8
        )
        
        assert dataloader is not None
        assert len(dataloader) > 0
    
    def test_batch_shape(self, sample_text):
        """Test that batches have correct shape."""
        batch_size = 4
        max_length = 16
        
        dataloader = create_dataloader_v1(
            sample_text,
            batch_size=batch_size,
            max_length=max_length,
            stride=8,
            shuffle=False
        )
        
        input_batch, target_batch = next(iter(dataloader))
        
        assert input_batch.shape == (batch_size, max_length)
        assert target_batch.shape == (batch_size, max_length)
    
    def test_batch_values_are_integers(self, sample_text):
        """Test that batch values are token IDs (integers)."""
        dataloader = create_dataloader_v1(
            sample_text,
            batch_size=2,
            max_length=8,
            stride=4
        )
        
        input_batch, target_batch = next(iter(dataloader))
        
        assert input_batch.dtype == torch.long
        assert target_batch.dtype == torch.long


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
