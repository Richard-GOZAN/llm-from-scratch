"""
Core inference implementation.

This module contains the actual implementation of inference functions
for the spam classifier.

Internal Functions:
    - load_classifier: Load finetuned classification model
    - classify_text: Classify single text as spam/not spam
    - classify_batch: Classify multiple texts efficiently
    
Configuration:
    - GPT2_SMALL_CONFIG: Default GPT-2 Small configuration for inference
"""

import torch
from pathlib import Path
from ..architecture import GPTModel
from ..tokenization import get_tiktoken_tokenizer


# ============================================================================
# Configuration
# ============================================================================

GPT2_SMALL_CONFIG = {
    "vocab_size": 50257,      # GPT-2 vocabulary size
    "context_length": 1024,   # Maximum sequence length
    "emb_dim": 768,           # Embedding dimension
    "n_heads": 12,            # Number of attention heads
    "n_layers": 12,           # Number of transformer blocks
    "drop_rate": 0.0,         # No dropout in inference!
    "qkv_bias": True          # Use bias in QKV projections
}


# ============================================================================
# Model Loading
# ============================================================================

def load_classifier(
    checkpoint_path="checkpoints/review_classifier.pth",
    config=None,
    num_classes=2,
    device=None
):
    """
    Load finetuned classification model.
    This function loads a GPT-2 model that has been fine-tuned for
    binary classification (spam detection).
    
    Args:
        checkpoint_path (str): Path to model checkpoint (.pth file)
            Default: "checkpoints/review_classifier.pth"
        config (dict, optional): Model configuration. If None, uses
            GPT2_SMALL_CONFIG with drop_rate=0.0 for inference.
        num_classes (int): Number of output classes (default: 2)
        device (str, optional): Device to load model on. If None,
            automatically detects CUDA or falls back to CPU.
    
    Returns:
        tuple: (model, tokenizer, device)
            - model (GPTModel): Loaded model in eval mode
            - tokenizer: GPT-2 tokenizer
            - device (torch.device): Device model is on
    
    Raises:
        FileNotFoundError: If checkpoint file doesn't exist
    """
    # Auto-detect device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    
    # Check checkpoint exists
    model_path = Path(checkpoint_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find checkpoint: {model_path}\n"
            f"Please run: poetry run python scripts/finetune_spam.py"
        )
    
    # Use default config if none provided
    if config is None:
        config = GPT2_SMALL_CONFIG
    
    # Create base model
    model = GPTModel(config)
    
    # Replace output head with classification head
    model.out_head = torch.nn.Linear(
        in_features=config["emb_dim"],
        out_features=num_classes
    )
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    # Load tokenizer
    tokenizer = get_tiktoken_tokenizer("gpt2")
    
    # Print info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded from {model_path}")
    print(f"Device: {device}")
    print(f"Parameters: {total_params:,}")
    
    return model, tokenizer, device


# ============================================================================
# Single Text Classification
# ============================================================================

def classify_text(
    text,
    model,
    tokenizer,
    device,
    max_length=120,
    pad_token_id=50256
):
    """
    Classify a single text as spam or not spam.
    This function takes a text string and classifies it using the
    finetuned GPT-2 model.
    
    Args:
        text (str): Text to classify
        model (nn.Module): Finetuned classifier (from load_classifier)
        tokenizer: GPT-2 tokenizer (from load_classifier)
        device (torch.device): Device model is on (from load_classifier)
        max_length (int): Maximum sequence length (default: 120).
            Longer texts will be truncated.
        pad_token_id (int): Token ID for padding (default: 50256,
            which is <|endoftext|> token in GPT-2)
    
    Returns:
        str: "spam" or "not spam"
    """
    model.eval()
    
    # Tokenize
    input_ids = tokenizer.encode(text)
    
    # Get model's maximum context length
    supported_context_length = model.pos_emb.weight.shape[0]
    
    # Truncate if too long
    input_ids = input_ids[:min(max_length, supported_context_length)]
    
    # Pad to max_length
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    
    # Convert to tensor
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    
    # Predict (use last token only for classification)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    
    # Get predicted class
    predicted_label = torch.argmax(logits, dim=-1).item()
    
    return "spam" if predicted_label == 1 else "not spam"


# ============================================================================
# Batch Classification
# ============================================================================

def classify_batch(
    texts,
    model,
    tokenizer,
    device,
    max_length=120,
    pad_token_id=50256
):
    """
    Classify multiple texts at once.
    
    This function is more efficient than calling classify_text() in a loop
    because it processes all texts in a single forward pass through the model.
    
    Args:
        texts (list of str): List of texts to classify
        model (nn.Module): Finetuned classifier
        tokenizer: GPT-2 tokenizer
        device (torch.device): Device model is on
        max_length (int): Maximum sequence length (default: 120)
        pad_token_id (int): Token ID for padding (default: 50256)
    
    Returns:
        list of str: List of predictions ["spam", "not spam", ...]
    
    
    Performance:
        For N texts:
        - classify_text() loop: N forward passes
        - classify_batch(): 1 forward pass (N times faster!)
    """
    model.eval()
    
    # Tokenize all texts
    all_input_ids = []
    for text in texts:
        input_ids = tokenizer.encode(text)
        input_ids = input_ids[:max_length]
        input_ids += [pad_token_id] * (max_length - len(input_ids))
        all_input_ids.append(input_ids)
    
    # Convert to tensor (batch_size, seq_len)
    input_tensor = torch.tensor(all_input_ids, device=device)
    
    # Predict (single forward pass for all texts)
    with torch.no_grad():
        logits = model(input_tensor)[:, -1, :]
    
    # Get predictions
    predicted_labels = torch.argmax(logits, dim=-1).tolist()
    
    return ["spam" if label == 1 else "not spam" for label in predicted_labels]
