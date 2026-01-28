"""
Classify text with finetuned spam classifier.

Usage:
    poetry run python scripts/classify_text.py --text "Win $1000 now!"
    poetry run python scripts/classify_text.py --text "Hey, see you tonight?"
"""

import sys
sys.path.append('src')

import argparse
from llm_core.inference import load_classifier, classify_text


def main():
    parser = argparse.ArgumentParser(description="Classify text with spam classifier")
    parser.add_argument("--text", type=str, required=True, help="Text to classify")
    parser.add_argument(
        "--model", 
        type=str, 
        default="checkpoints/review_classifier.pth",
        help="Path to finetuned model"
    )
    parser.add_argument(
        "--max-length", 
        type=int, 
        default=120,
        help="Maximum sequence length"
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("SPAM CLASSIFIER")
    print("=" * 70)
    print(f"Text: {args.text}")
    print("=" * 70)
    
    # Load model using centralized function
    print("\nLoading model...")
    try:
        model, tokenizer, device = load_classifier(
            checkpoint_path=args.model
        )
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        return 1
    
    # Classify using centralized function
    print("\nClassifying...")
    result = classify_text(
        args.text, 
        model, 
        tokenizer, 
        device, 
        max_length=args.max_length
    )
    
    print("\n" + "=" * 70)
    print(f"RESULT: {result.upper()}")
    print("=" * 70)
    
    # Emoji feedback
    if result == "spam":
        print("This message looks like spam!")
    else:
        print("This message looks legitimate.")

    return 0


if __name__ == "__main__":
    sys.exit(main())