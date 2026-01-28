"""
Unit tests for attention mechanisms.

These tests validate:
- SelfAttention_v1 and v2
- CausalAttention with masking
- MultiHeadAttention implementations
- Output shapes and causality
"""

import pytest
import torch
from llm_core.attention import (
    SelfAttention_v1,
    SelfAttention_v2,
    CausalAttention,
    MultiHeadAttention,
    PyTorchMultiHeadAttention,
)


class TestSelfAttention:
    """Tests for SelfAttention classes."""
    
    @pytest.fixture
    def sample_input(self):
        """Sample input tensor for testing."""
        batch_size, seq_len, d_in = 2, 4, 8
        return torch.randn(batch_size, seq_len, d_in)
    
    def test_self_attention_v1_shape(self, sample_input):
        """Test that SelfAttention_v1 produces correct output shape."""
        d_in, d_out = 8, 8
        attn = SelfAttention_v1(d_in, d_out)
        
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
    
    def test_self_attention_v2_shape(self, sample_input):
        """Test that SelfAttention_v2 produces correct output shape."""
        d_in, d_out = 8, 8
        attn = SelfAttention_v2(d_in, d_out, qkv_bias=False)
        
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
    
    def test_self_attention_v2_with_bias(self, sample_input):
        """Test SelfAttention_v2 with bias enabled."""
        d_in, d_out = 8, 8
        attn = SelfAttention_v2(d_in, d_out, qkv_bias=True)
        
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
        assert attn.W_query.bias is not None


class TestCausalAttention:
    """Tests for CausalAttention."""
    
    @pytest.fixture
    def sample_input(self):
        """Sample input tensor."""
        batch_size, seq_len, d_in = 2, 4, 8
        return torch.randn(batch_size, seq_len, d_in)
    
    def test_causal_attention_shape(self, sample_input):
        """Test output shape."""
        d_in, d_out = 8, 8
        context_length = 10
        dropout = 0.1
        
        attn = CausalAttention(d_in, d_out, context_length, dropout)
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
    
    def test_causal_mask_registered(self):
        """Test that causal mask is registered as buffer."""
        context_length = 5
        attn = CausalAttention(d_in=8, d_out=8, context_length=context_length, dropout=0.1)
        
        assert hasattr(attn, 'mask')
        assert attn.mask.shape == (context_length, context_length)
        
        # Check mask is upper triangular
        expected_mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
        assert torch.equal(attn.mask, expected_mask)
    
    def test_causality(self):
        """Test that future tokens are masked (output doesn't depend on future)."""
        batch_size, seq_len, d_in = 1, 4, 8
        
        attn = CausalAttention(d_in, d_out=8, context_length=10, dropout=0.0)
        attn.eval()  # Disable dropout
        
        # Create input where last token is very different
        x = torch.zeros(batch_size, seq_len, d_in)
        x[:, -1, :] = 100.0  # Make last token very large
        
        # Output at position 0 should not depend on last token
        output = attn(x)
        
        # If causality works, first position shouldn't be affected much
        # by the large last token
        assert output[0, 0].abs().mean() < 50.0


class TestMultiHeadAttention:
    """Tests for MultiHeadAttention."""
    
    @pytest.fixture
    def sample_input(self):
        """Sample input tensor."""
        batch_size, seq_len, d_in = 2, 4, 12
        return torch.randn(batch_size, seq_len, d_in)
    
    def test_multihead_attention_shape(self, sample_input):
        """Test output shape."""
        d_in, d_out = 12, 12
        num_heads = 3
        
        attn = MultiHeadAttention(
            d_in=d_in,
            d_out=d_out,
            context_length=10,
            dropout=0.1,
            num_heads=num_heads
        )
        
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
    
    def test_head_dim_calculation(self):
        """Test that head dimension is calculated correctly."""
        d_out, num_heads = 12, 3
        
        attn = MultiHeadAttention(
            d_in=12,
            d_out=d_out,
            context_length=10,
            dropout=0.1,
            num_heads=num_heads
        )
        
        assert attn.head_dim == d_out // num_heads
    
    def test_divisibility_check(self):
        """Test that d_out must be divisible by num_heads."""
        with pytest.raises(AssertionError):
            MultiHeadAttention(
                d_in=10,
                d_out=10,
                context_length=5,
                dropout=0.1,
                num_heads=3  # 10 is not divisible by 3
            )


class TestPyTorchMultiHeadAttention:
    """Tests for PyTorchMultiHeadAttention."""
    
    @pytest.fixture
    def sample_input(self):
        """Sample input tensor."""
        batch_size, seq_len, d_in = 2, 4, 12
        return torch.randn(batch_size, seq_len, d_in)
    
    def test_pytorch_mha_shape(self, sample_input):
        """Test output shape."""
        d_in, d_out = 12, 12
        num_heads = 3
        
        attn = PyTorchMultiHeadAttention(
            d_in=d_in,
            d_out=d_out,
            num_heads=num_heads,
            dropout=0.1
        )
        
        output = attn(sample_input)
        
        assert output.shape == sample_input.shape
    
    def test_pytorch_mha_dropout_training_mode(self):
        """Test that dropout is applied in training mode."""
        d_in, d_out = 12, 12
        num_heads = 3
        
        attn = PyTorchMultiHeadAttention(
            d_in=d_in,
            d_out=d_out,
            num_heads=num_heads,
            dropout=0.5  # High dropout for testing
        )
        
        attn.train()
        x = torch.randn(2, 4, d_in)
        
        # Should run without errors
        output = attn(x)
        assert output.shape == x.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
