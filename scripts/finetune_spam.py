"""
Fine-tune GPT-2 for spam classification.

Usage:
    python scripts/finetune_spam.py

This script:
1. Downloads and prepares SMS spam dataset
2. Creates train/val/test dataloaders
3. Loads pretrained GPT-2
4. Adds classification head
5. Freezes base weights
6. Fine-tunes on spam data
7. Saves finetuned model
"""

import sys
sys.path.append('src')

import torch
from torch.utils.data import DataLoader
import yaml
import time

from llm_core.architecture import GPTModel
from llm_core.pretrained import download_and_load_gpt2, load_weights_into_gpt
from llm_core.classification import SpamDataset
from llm_core.finetuning import prepare_spam_dataset, train_classifier_simple, plot_values
from llm_core.tokenization import get_tiktoken_tokenizer


def main():
    print("=" * 70)
    print("FINE-TUNING GPT-2 FOR SPAM CLASSIFICATION")
    print("=" * 70)
    
    # ========================================
    # 1. Prepare dataset
    # ========================================
    print("\nStep 1: Preparing dataset...")
    train_df, val_df, test_df = prepare_spam_dataset("data/spam")
    
    # ========================================
    # 2. Create dataloaders
    # ========================================
    print("\nStep 2: Creating dataloaders...")
    tokenizer = get_tiktoken_tokenizer("gpt2")
    
    train_dataset = SpamDataset(
        "data/spam/train.csv",
        tokenizer,
        max_length=None
    )
    
    val_dataset = SpamDataset(
        "data/spam/validation.csv",
        tokenizer,
        max_length=train_dataset.max_length
    )
    
    test_dataset = SpamDataset(
        "data/spam/test.csv",
        tokenizer,
        max_length=train_dataset.max_length
    )
    
    print(f"Max sequence length: {train_dataset.max_length}")
    
    batch_size = 8
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # ========================================
    # 3. Load pretrained GPT-2
    # ========================================
    print("\nStep 3: Loading pretrained GPT-2...")
    
    BASE_CONFIG = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,
        "qkv_bias": True
    }
    
    model_configs = {
        "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    }
    
    CHOOSE_MODEL = "gpt2-small (124M)"
    BASE_CONFIG.update(model_configs[CHOOSE_MODEL])
    
    # Check dataset fits in context
    assert train_dataset.max_length <= BASE_CONFIG["context_length"], (
        f"Dataset length {train_dataset.max_length} exceeds model's context "
        f"length {BASE_CONFIG['context_length']}"
    )
    
    # Download and load weights
    model_size = "124M"
    print(f"Downloading GPT-2 {model_size}...")
    settings, params = download_and_load_gpt2(model_size, "models")
    
    model = GPTModel(BASE_CONFIG)
    load_weights_into_gpt(model, params)
    print("GPT-2 weights loaded")
    
    # ========================================
    # 4. Modify for classification
    # ========================================
    print("\nStep 4: Modifying for classification...")
    
    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Replace output head
    num_classes = 2
    model.out_head = torch.nn.Linear(
        in_features=BASE_CONFIG["emb_dim"],
        out_features=num_classes
    )
    
    # Unfreeze last transformer block
    for param in model.trf_blocks[-1].parameters():
        param.requires_grad = True
    
    # Unfreeze final layer norm
    for param in model.final_norm.parameters():
        param.requires_grad = True
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)
    
    # ========================================
    # 5. Fine-tune
    # ========================================
    print("\nStep 5: Fine-tuning...")
    print("=" * 70)
    start_time = time.time()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    num_epochs = 5
    
    train_losses, val_losses, train_accs, val_accs, examples_seen = train_classifier_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=num_epochs, eval_freq=50, eval_iter=5
    )
    
    end_time = time.time()
    execution_time = (end_time - start_time) / 60
    
    print("=" * 70)
    print(f"\nFine-tuning completed in {execution_time:.2f} minutes")
    
    # ========================================
    # 6. Save model
    # ========================================
    print("\nStep 6: Saving model...")
    torch.save(model.state_dict(), "checkpoints/review_classifier.pth")
    print("Model saved to checkpoints/review_classifier.pth")
    
    # ========================================
    # 7. Plot results
    # ========================================
    print("\nStep 7: Plotting results...")
    
    # Loss plot
    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    examples_tensor = torch.linspace(0, examples_seen, len(train_losses))
    plot_values(epochs_tensor, examples_tensor, train_losses, val_losses, label="loss")
    
    # Accuracy plot
    epochs_tensor = torch.linspace(0, num_epochs, len(train_accs))
    examples_tensor = torch.linspace(0, examples_seen, len(train_accs))
    plot_values(epochs_tensor, examples_tensor, train_accs, val_accs,
                label="accuracy", output_dir="outputs")
    print("Plots saved:")
    print("  - outputs/finetuning-loss-plot.pdf")
    print("  - outputs/finetuning-accuracy-plot.pdf")
    
    # ========================================
    # Final summary
    # ========================================
    print("\n" + "=" * 70)
    print("ALL DONE!")
    print("=" * 70)
    print(f"Final training accuracy: {train_accs[-1]*100:.2f}%")
    print(f"Final validation accuracy: {val_accs[-1]*100:.2f}%")
    print(f"Model saved: checkpoints/review_classifier.pth")
    print("=" * 70)


if __name__ == "__main__":
    main()
