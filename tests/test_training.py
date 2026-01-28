"""Tests for training module."""

import pytest
import torch
from llm_core.training import calc_loss_batch, save_checkpoint, load_checkpoint
from llm_core.architecture import GPTModel


class TestTraining:
    """Simple tests for training functionality."""
    
    @pytest.fixture
    def model_and_data(self):
        """Create small model and sample data."""
        cfg = {
            "vocab_size": 100,
            "emb_dim": 64,
            "context_length": 32,
            "n_heads": 2,
            "n_layers": 1,
            "drop_rate": 0.0,
            "qkv_bias": False
        }
        model = GPTModel(cfg)
        input_batch = torch.randint(0, 100, (2, 10))
        target_batch = torch.randint(0, 100, (2, 10))
        return model, input_batch, target_batch
    
    def test_calc_loss_batch(self, model_and_data):
        """Test loss calculation."""
        model, input_batch, target_batch = model_and_data
        loss = calc_loss_batch(input_batch, target_batch, model, 'cpu')
        assert loss.item() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
