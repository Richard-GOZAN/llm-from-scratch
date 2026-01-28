"""
Unit tests for GPT architecture components.

These tests validate:
- LayerNorm, GELU, FeedForward
- TransformerBlock
- Complete GPTModel
- Text generation
"""

import pytest
import torch
from llm_core.architecture import (
    LayerNorm,
    GELU,
    FeedForward,
    TransformerBlock,
    GPTModel,
    generate_text_simple,
)


class TestLayers:
    """Tests for basic layers."""
    
    def test_layer_norm_shape(self):
        """Test LayerNorm output shape."""
        emb_dim = 768
        layer_norm = LayerNorm(emb_dim)
        
        x = torch.randn(2, 4, emb_dim)
        output = layer_norm(x)
        
        assert output.shape == x.shape
    
    def test_layer_norm_properties(self):
        """Test LayerNorm has learnable parameters."""
        emb_dim = 768
        layer_norm = LayerNorm(emb_dim)
        
        assert layer_norm.scale.shape == (emb_dim,)
        assert layer_norm.shift.shape == (emb_dim,)
    
    def test_gelu_shape(self):
        """Test GELU preserves shape."""
        gelu = GELU()
        x = torch.randn(2, 4, 768)
        output = gelu(x)
        
        assert output.shape == x.shape
    
    def test_feed_forward_shape(self):
        """Test FeedForward output shape."""
        cfg = {"emb_dim": 768}
        ffn = FeedForward(cfg)
        
        x = torch.randn(2, 4, 768)
        output = ffn(x)
        
        assert output.shape == x.shape


class TestTransformerBlock:
    """Tests for TransformerBlock."""
    
    @pytest.fixture
    def config(self):
        """Sample configuration."""
        return {
            "emb_dim": 768,
            "n_heads": 12,
            "context_length": 1024,
            "drop_rate": 0.1,
            "qkv_bias": False
        }
    
    def test_transformer_block_shape(self, config):
        """Test TransformerBlock output shape."""
        block = TransformerBlock(config)
        
        x = torch.randn(2, 4, config["emb_dim"])
        output = block(x)
        
        assert output.shape == x.shape
    
    def test_transformer_block_has_components(self, config):
        """Test TransformerBlock has all required components."""
        block = TransformerBlock(config)
        
        assert hasattr(block, 'att')
        assert hasattr(block, 'ff')
        assert hasattr(block, 'norm1')
        assert hasattr(block, 'norm2')
        assert hasattr(block, 'drop_resid')


class TestGPTModel:
    """Tests for complete GPTModel."""
    
    @pytest.fixture
    def config(self):
        """Small GPT configuration for testing."""
        return {
            "vocab_size": 50257,
            "emb_dim": 256,
            "context_length": 128,
            "n_heads": 4,
            "n_layers": 2,
            "drop_rate": 0.1,
            "qkv_bias": False
        }
    
    def test_gpt_model_forward(self, config):
        """Test GPTModel forward pass."""
        model = GPTModel(config)
        
        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, config["vocab_size"], (batch_size, seq_len))
        
        logits = model(input_ids)
        
        assert logits.shape == (batch_size, seq_len, config["vocab_size"])
    
    def test_gpt_model_components(self, config):
        """Test GPTModel has all components."""
        model = GPTModel(config)
        
        assert hasattr(model, 'tok_emb')
        assert hasattr(model, 'pos_emb')
        assert hasattr(model, 'trf_blocks')
        assert hasattr(model, 'final_norm')
        assert hasattr(model, 'out_head')
        
        assert len(model.trf_blocks) == config["n_layers"]
    
    def test_gpt_model_parameter_count(self, config):
        """Test parameter count is reasonable."""
        model = GPTModel(config)
        
        total_params = sum(p.numel() for p in model.parameters())
        
        # Should have millions of parameters
        assert total_params > 1_000_000
        assert total_params < 1_000_000_000  # But not billions for small config


class TestTextGeneration:
    """Tests for text generation."""
    
    @pytest.fixture
    def model_and_config(self):
        """Create small model for testing."""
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
        model.eval()
        return model, config
    
    def test_generate_text_simple_shape(self, model_and_config):
        """Test text generation output shape."""
        model, config = model_and_config
        
        start_context = torch.tensor([[1, 2, 3]])
        max_new_tokens = 5
        
        generated = generate_text_simple(
            model, 
            start_context, 
            max_new_tokens, 
            config["context_length"]
        )
        
        expected_length = start_context.shape[1] + max_new_tokens
        assert generated.shape == (1, expected_length)
    
    def test_generate_extends_sequence(self, model_and_config):
        """Test that generation extends the input sequence."""
        model, config = model_and_config
        
        start_context = torch.tensor([[1, 2]])
        original_length = start_context.shape[1]
        max_new_tokens = 3
        
        generated = generate_text_simple(
            model, 
            start_context, 
            max_new_tokens, 
            config["context_length"]
        )
        
        # Should contain original tokens
        assert torch.equal(generated[:, :original_length], start_context)
        
        # Should have added new tokens
        assert generated.shape[1] == original_length + max_new_tokens
    
    def test_generated_tokens_in_vocab(self, model_and_config):
        """Test that generated tokens are valid vocab indices."""
        model, config = model_and_config
        
        start_context = torch.tensor([[1, 2]])
        max_new_tokens = 5
        
        generated = generate_text_simple(
            model, 
            start_context, 
            max_new_tokens, 
            config["context_length"]
        )
        
        # All tokens should be within vocabulary
        assert generated.min() >= 0
        assert generated.max() < config["vocab_size"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
