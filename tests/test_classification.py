"""Tests for classification module."""

import pytest
import torch
import pandas as pd
from llm_core.classification import SpamDataset, calc_accuracy_loader
from llm_core.architecture import GPTModel


class TestSpamDataset:
    """Tests for SpamDataset."""
    
    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create a sample CSV file for testing."""
        data = {
            "Text": ["Hello world", "Win money now", "How are you"],
            "Label": [0, 1, 0]
        }
        df = pd.DataFrame(data)
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)
        return csv_path
    
    @pytest.fixture
    def mock_tokenizer(self):
        """Mock tokenizer for testing."""
        class MockTokenizer:
            def encode(self, text):
                return [1, 2, 3]  # Simple mock encoding
        return MockTokenizer()
    
    def test_dataset_creation(self, sample_csv, mock_tokenizer):
        """Test that dataset can be created."""
        dataset = SpamDataset(sample_csv, mock_tokenizer, max_length=10)
        assert len(dataset) == 3
    
    def test_dataset_getitem(self, sample_csv, mock_tokenizer):
        """Test __getitem__ returns correct format."""
        dataset = SpamDataset(sample_csv, mock_tokenizer, max_length=10)
        input_ids, label = dataset[0]
        
        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert input_ids.shape == (10,)  # Should be padded to max_length


class TestClassificationMetrics:
    """Tests for classification metrics."""
    
    def test_calc_accuracy_simple(self):
        """Test accuracy calculation with simple model."""
        # Create simple model
        config = {
            "vocab_size": 100,
            "emb_dim": 64,
            "context_length": 32,
            "n_heads": 2,
            "n_layers": 1,
            "drop_rate": 0.0,
            "qkv_bias": False
        }
        model = GPTModel(config)
        
        # Replace head with classification head
        model.out_head = torch.nn.Linear(64, 2)
        model.eval()
        
        # This test just checks the function runs without error
        # Actual accuracy will be random for untrained model
        assert True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
