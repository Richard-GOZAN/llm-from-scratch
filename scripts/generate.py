"""
Script to generate text with a trained model.

Usage:
    python scripts/generate.py --prompt "Once upon a time" --max-tokens 100

This script will:
1. Load trained model from checkpoint
2. Generate text from prompt
3. Support temperature and top-k sampling
"""

import sys
sys.path.append('src')

import argparse
import torch
from llm_core.architecture import GPTModel
from llm_core.generation import generate
from llm_core.tokenization import get_tiktoken_tokenizer
from llm_core.training import load_checkpoint
import yaml


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained GPT model")
    parser.add_argument("--prompt", type=str, default="Every effort moves you",
                        help="Starting prompt")
    parser.add_argument("--max-tokens", type=int, default=100,
                        help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (0.0 = greedy, higher = more random)")
    parser.add_argument("--top-k", type=int, default=50,
                        help="Top-k sampling (None = no filtering)")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/model_trained.pth",
                        help="Path to model checkpoint")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("TEXT GENERATION")
    print("=" * 70)
    print(f"Prompt: '{args.prompt}'")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-k: {args.top_k}")
    print("=" * 70)
    
    # Load config
    with open('configs/gpt_small.yaml', 'r') as f:
        model_config = yaml.safe_load(f)['model']
    
    # Set dropout to 0 for generation
    model_config['drop_rate'] = 0.0
    
    # Create model
    print("\nLoading model...")
    model = GPTModel(model_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Load checkpoint
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004)
    checkpoint_info = load_checkpoint(model, optimizer, args.checkpoint, device)
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint_info['epoch']}")
    print(f"Loss: {checkpoint_info['loss']:.3f}")
    
    # Tokenizer
    tokenizer = get_tiktoken_tokenizer("gpt2")
    
    # Encode prompt
    encoded = tokenizer.encode(args.prompt)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0).to(device)
    
    # Generate
    print("\nGenerating...")
    with torch.no_grad():
        token_ids = generate(
            model=model,
            idx=encoded_tensor,
            max_new_tokens=args.max_tokens,
            context_size=model_config['context_length'],
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None
        )
    
    # Decode
    generated_text = tokenizer.decode(token_ids.squeeze(0).tolist())
    
    print("\n" + "=" * 70)
    print("GENERATED TEXT:")
    print("=" * 70)
    print(generated_text)
    print("=" * 70)


if __name__ == "__main__":
    main()
