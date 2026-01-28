"""
Chainlit Web UI for Spam Classifier.

This application provides a ChatGPT-like interface to interact with
the finetuned GPT-2 spam classifier.


Usage:
    poetry run chainlit run ui/app.py
"""

import sys
import chainlit as cl

from pathlib import Path
from llm_core.inference import load_classifier, classify_text

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Load model at startup (before Chainlit starts)
print("\n" + "=" * 70)
print("SPAM CLASSIFIER - WEB INTERFACE")
print("=" * 70)

try:
    model, tokenizer, device = load_classifier()
except FileNotFoundError as e:
    print(f"\nError: {e}\n")
    print("Please run the fine-tuning script first:")
    print("   poetry run python scripts/finetune_spam.py\n")
    sys.exit(1)

print("=" * 70)
print("Ready! Starting web server...\n")


@cl.on_chat_start
async def on_start():
    """
    Initialize chat session with welcome message.
    
    This runs once when user opens the app.
    """
    welcome_message = (
        "👋 **Welcome to the Spam Classifier!**\n\n"
        "I'm a GPT-2 model fine-tuned on SMS spam data.\n"
        "Type any message to test it!"
    )
    
    await cl.Message(content=welcome_message).send()


@cl.on_message
async def on_message(message: cl.Message):
    """
    Handle incoming user messages.
    This runs every time the user sends a message.

    
    Args:
        message (cl.Message): User's message from Chainlit
    """
    # Get user input
    user_text = message.content
    
    # Show "thinking" message
    response_msg = cl.Message(content="🔍 Analyzing your message...")
    await response_msg.send()
    
    # Classify using centralized function
    result = classify_text(
        user_text, 
        model, 
        tokenizer, 
        device, 
        max_length=120
    )
    
    # Format response with emojis
    if result == "spam":
        final_response = (
            "**Result: SPAM**\n\n"
            "This message looks like spam!\n\n"
        )
    else:
        final_response = (
            "**Result: NOT SPAM**\n\n"
            "This message looks legitimate!\n\n"
        )

    # Update the message (replaces "Analyzing...")
    response_msg.content = final_response
    await response_msg.update()


if __name__ == "__main__":
    """
    Allows running with: python ui/app.py
    """
    import os
    print("🚀 Starting Chainlit server...")
    os.system("chainlit run ui/app.py")