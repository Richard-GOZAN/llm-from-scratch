# 🤖 GPT-2 From Scratch

> Complete implementation of a GPT-style Large Language Model from scratch, including pretraining, fine-tuning, and a web interface for spam classification.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 📚 About

This project implements a complete GPT-2 architecture (124M parameters) from the ground up, following modern ML engineering best practices. It includes:

- ✅ **Full GPT-2 implementation** - Tokenization, attention, transformer blocks
- ✅ **Pretraining** - Train from scratch on custom datasets  
- ✅ **Fine-tuning** - Binary classification (spam detection)
- ✅ **Web Interface** - Interactive Chainlit UI for spam classification
- ✅ **Production-ready** - Modular architecture, comprehensive tests, CLI tools

## 🎯 Key Features

### Core Implementation
- **Tokenization**: BPE tokenization with tiktoken (GPT-2 compatible)
- **Attention**: Self-attention with causal masking and multi-head attention
- **Architecture**: Complete GPT-2 Small (124M parameters)
- **Training**: Efficient training loop with validation and checkpointing
- **Generation**: Text generation with temperature and top-k sampling

### Fine-tuning & Applications  
- **Spam Classifier**: Fine-tuned GPT-2 achieving 97% accuracy on SMS spam detection
- **Transfer Learning**: Efficient fine-tuning with frozen layers (only 5.7% trainable params)
- **CLI Tools**: Command-line scripts for training, generation, and classification
- **Web Interface**: Interactive Chainlit app for real-time spam classification

## 🏗️ Project Structure

```
llm-from-scratch/
├── src/llm_core/              # Main package
│   ├── tokenization/          # BPE tokenization, embeddings
│   ├── attention/             # Self-attention mechanisms
│   ├── architecture/          # GPT model architecture
│   ├── training/              # Training loops and evaluation
│   ├── generation/            # Text generation strategies
│   ├── pretrained/            # Loading GPT-2 pretrained weights
│   ├── classification/        # Classification datasets and metrics
│   ├── finetuning/            # Fine-tuning utilities
│   ├── inference/             # Centralized inference module
│   └── utils/                 # Helper functions
│
├── scripts/                   # CLI tools
│   ├── train.py              # Train GPT from scratch
│   ├── generate.py           # Generate text
│   ├── finetune_spam.py      # Fine-tune spam classifier
│   └── classify_text.py      # Classify text (CLI)
│
├── ui/                        # Web interface
│   └── app.py                # Chainlit spam classifier UI
│
├── configs/                   # YAML configurations
│   ├── gpt_small.yaml        # Model config (124M params)
│   └── training.yaml         # Training hyperparameters
│
├── tests/                     # Unit tests (pytest)
└── data/                      # Training data (auto-downloaded)
```

## 🚀 Quick Start

```bash
# Clone repository
git clone https://github.com/Richard-GOZAN/llm-from-scratch.git
cd llm-from-scratch
```

### Installation

#### Prerequisites
- Python 3.11+
- 4GB+ RAM (8GB recommended)
- (Optional) CUDA-capable GPU for faster training

#### Using Poetry (Recommended)


```bash
# Install dependencies
poetry install

# Activate environment
poetry shell
```

#### Using pip

```bash
# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Usage

#### 1. Fine-tune Spam Classifier (Recommended First Step)

```bash
# Fine-tune GPT-2 on spam dataset
poetry run python scripts/finetune_spam.py
```

#### 2. Classify Text (CLI)

```bash
# Test the classifier
poetry run python scripts/classify_text.py --text "Win $1000 now!"
# Result: SPAM ⚠️

poetry run python scripts/classify_text.py --text "Hey, dinner tonight?"
# Result: NOT SPAM ✅
```

#### 3. Launch Web Interface

```bash
# Start interactive web UI
poetry run chainlit run ui/app.py

# Open http://localhost:8000 in your browser
```

#### 4. Train from Scratch (Advanced)

```bash
# Train GPT-2 on custom dataset
poetry run python scripts/train.py --config configs/gpt_small.yaml

# Generate text
poetry run python scripts/generate.py \
    --checkpoint checkpoints/model.pth \
    --prompt "Once upon a time" \
    --max-tokens 100
```



## 🛠️ Technology Stack

- **PyTorch** - Deep learning framework
- **tiktoken** - BPE tokenization (OpenAI)
- **Chainlit** - Web UI framework
- **Poetry** - Dependency management
- **pytest** - Testing framework
- **NumPy**, **Matplotlib** - Data processing and visualization


## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Sebastian Raschka** - [Build a Large Language Model From Scratch](https://www.manning.com/books/build-a-large-language-model-from-scratch)
- **OpenAI** - GPT-2 architecture and pretrained weights
- **UCI ML Repository** - SMS Spam Collection dataset

## 📧 Contact

**Richard GOZAN**

Project Link: [https://github.com/Richard-GOZAN/llm-from-scratch](https://github.com/Richard-GOZAN/llm-from-scratch)

---
