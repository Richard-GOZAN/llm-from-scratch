"""
Script to train a GPT model from scratch.

Usage:
    python scripts/train.py

This script will:
1. Load data from data/raw/the-verdict.txt
2. Create train/val dataloaders
3. Initialize GPT model
4. Train for specified epochs
5. Save checkpoint to checkpoints/
"""

import sys
sys.path.append('src')

import torch
from llm_core.architecture import GPTModel
from llm_core.tokenization import create_dataloader_v1, get_tiktoken_tokenizer
from llm_core.training import train_model_simple, save_checkpoint
from llm_core.utils import plot_losses
import yaml


def main():
    print("=" * 70)
    print("TRAINING GPT MODEL FROM SCRATCH")
    print("=" * 70)
    
    # Load config
    print("\nLoading configuration...")
    with open('configs/gpt_small.yaml', 'r') as f:
        model_config = yaml.safe_load(f)['model']
    
    with open('configs/training.yaml', 'r') as f:
        train_config = yaml.safe_load(f)['training']
    
    print(f"Model: GPT-2 Small ({sum([model_config['emb_dim']*model_config['vocab_size']])/1e6:.0f}M+ params)")
    print(f"Epochs: {train_config['num_epochs']}")
    print(f"Batch size: {train_config['batch_size']}")
    print(f"Learning rate: {train_config['learning_rate']}")
    
    # Load data
    print("\nLoading data...")
    with open('data/raw/the-verdict.txt', 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Total text length: {len(text):,} characters")
    
    # Train/val split
    train_ratio = 0.9
    split_idx = int(train_ratio * len(text))
    
    train_loader = create_dataloader_v1(
        text[:split_idx],
        batch_size=train_config['batch_size'],
        max_length=train_config['max_length'],
        stride=train_config['stride'],
        shuffle=True,
        drop_last=True
    )
    
    val_loader = create_dataloader_v1(
        text[split_idx:],
        batch_size=train_config['batch_size'],
        max_length=train_config['max_length'],
        stride=train_config['stride'],
        shuffle=False,
        drop_last=False
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    torch.manual_seed(123)
    model = GPTModel(model_config)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,} (~{total_params/1e6:.1f}M)")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config['learning_rate'],
        weight_decay=0.1
    )
    
    # Tokenizer
    tokenizer = get_tiktoken_tokenizer("gpt2")
    
    # Train
    print("\nStarting training...")
    print("=" * 70)
    
    train_losses, val_losses, tokens_seen = train_model_simple(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=train_config['num_epochs'],
        eval_freq=train_config['eval_freq'],
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer
    )
    
    print("=" * 70)
    print("\nTraining complete!")
    
    # Save checkpoint
    print("\nSaving checkpoint...")
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        epoch=train_config['num_epochs'],
        loss=train_losses[-1],
        filepath="checkpoints/model_trained.pth"
    )
    
    # Plot losses
    print("\nPlotting losses...")
    epochs = torch.linspace(0, train_config['num_epochs'], len(train_losses)).tolist()
    plot_losses(epochs, tokens_seen, train_losses, val_losses)
    print("Loss plot saved to loss-plot.pdf")
    
    print("\n" + "=" * 70)
    print("ALL DONE!")
    print(f"Final train loss: {train_losses[-1]:.3f}")
    print(f"Final val loss: {val_losses[-1]:.3f}")
    print(f"Checkpoint saved: checkpoints/model_trained.pth")
    print("=" * 70)


if __name__ == "__main__":
    main()
