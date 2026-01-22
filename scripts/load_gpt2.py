"""
Script to download and use pretrained GPT-2 from OpenAI.

Usage:
    python scripts/load_gpt2.py --prompt "Once upon a time" --model-size 124M

This script will:
1. Download GPT-2 weights from OpenAI
2. Load into our GPT model
3. Generate text
"""

import sys
sys.path.append('src')

import argparse
import torch
from llm_core.architecture import GPTModel
from llm_core.generation import generate
from llm_core.tokenization import get_tiktoken_tokenizer
from llm_core.pretrained import download_and_load_gpt2, load_weights_into_gpt


def main():
    parser = argparse.ArgumentParser(description="Generate text with pretrained GPT-2")
    parser.add_argument("--prompt", type=str, default="Once upon a time",
                        help="Starting prompt")
    parser.add_argument("--max-tokens", type=int, default=100,
                        help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=50,
                        help="Top-k sampling")
    parser.add_argument("--model-size", type=str, default="124M",
                        choices=["124M", "355M", "774M", "1558M"],
                        help="GPT-2 model size")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("GPT-2 PRETRAINED MODEL")
    print("=" * 70)
    print(f"Model size: {args.model_size}")
    print(f"Prompt: '{args.prompt}'")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Temperature: {args.temperature}")
    print(f"Top-k: {args.top_k}")
    print("=" * 70)
    
    # Download GPT-2
    print("\nDownloading GPT-2...")
    settings, params = download_and_load_gpt2(
        model_size=args.model_size,
        models_dir="models"
    )
    
    print("\nGPT-2 downloaded!")
    print(f"Config: n_layer={settings['n_layer']}, n_head={settings['n_head']}, "
          f"n_embd={settings['n_embd']}")
    
    # Create model
    print("\nCreating model...")
    gpt_config = {
        "vocab_size": 50257,
        "context_length": 1024,
        "emb_dim": settings["n_embd"],
        "n_heads": settings["n_head"],
        "n_layers": settings["n_layer"],
        "drop_rate": 0.0,
        "qkv_bias": True
    }
    
    model = GPTModel(gpt_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model.to(device)
    
    # Load weights
    print("\nLoading GPT-2 weights...")
    load_weights_into_gpt(model, params)
    model.eval()
    print("Weights loaded!")
    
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
            context_size=1024,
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

