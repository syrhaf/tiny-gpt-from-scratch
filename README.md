# Tiny GPT From Scratch

An educational, PyTorch-based GPT-style transformer implementation built for learning LLM engineering fundamentals from the ground up.

This repository starts with the core ideas behind language models: tokenization, vocabulary building, tensors, embeddings, logits, causal attention, transformer blocks, training loops, checkpointing, and text generation. The code is intentionally small and readable, but organized like a professional AI engineering project.

## Why This Project Exists

The goal is to show that transformer architecture can be understood by building it piece by piece. Instead of hiding everything behind a large framework, this project keeps the important concepts visible:

- Text is converted into tokens.
- Tokens are mapped into integer IDs.
- Token IDs become learned embedding vectors.
- Causal self-attention lets each token read previous context.
- Transformer blocks refine token representations.
- A language-model head produces logits for next-token prediction.
- Cross-entropy loss trains the model to predict the next token.
- A generation loop feeds predictions back into the model.

That makes the project useful as a LinkedIn portfolio piece, an AI engineering internship/job artifact, and a foundation for later AI security engineering experiments.

## Implemented Concepts

- GPT-style transformer implementation
- PyTorch-based language model
- Tokenization and embedding systems
- Vocabulary building and unknown-token handling
- Causal attention mechanism implementation
- Transformer block organization
- Next-token prediction training loop
- Checkpoint saving and loading
- Text generation with temperature and top-k sampling
- Beginner-friendly demos for tensors, embeddings, logits, tokenization, and attention
- Clean architecture for future AI systems engineering work

## Project Structure

```text
tiny-gpt-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train.txt
│   └── val.txt
├── checkpoints/
│   └── .gitkeep
├── docs/
│   └── examples/
│       ├── tensors_demo.py
│       ├── embeddings_demo.py
│       ├── logits_demo.py
│       ├── tokenizer_demo.py
│       └── attention_demo.py
├── src/
│   ├── tokenizer/
│   ├── models/
│   ├── training/
│   ├── inference/
│   ├── api/
│   └── utils/
└── tests/
```

## Architecture

The repository separates learning examples from reusable implementation code.

`docs/examples/` contains small scripts that teach one idea at a time. This preserves the beginner-friendly learning path.

`src/tokenizer/` contains the tokenization pipeline and vocabulary handling. This makes text preprocessing reusable across training, demos, inference, and future security experiments.

`src/models/` contains attention, transformer block, and TinyGPT model code. This makes the model easier to inspect, test, and extend.

`src/training/` contains dataset and trainer code. This keeps optimization logic separate from model architecture.

`src/inference/` contains generation code. This separates training-time behavior from model use.

`src/api/` is a lightweight placeholder for future serving work. It is intentionally minimal so the project does not become overengineered.

`src/utils/` contains checkpointing and reproducibility helpers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Learning Demos

```bash
python3 docs/examples/tensors_demo.py
python3 docs/examples/embeddings_demo.py
python3 docs/examples/logits_demo.py
python3 docs/examples/tokenizer_demo.py
python3 docs/examples/attention_demo.py
```

## Train The Tiny GPT Model

```bash
python3 -m src.training.train
```

This trains on `data/train.txt`, evaluates on `data/val.txt`, and saves a checkpoint to:

```text
checkpoints/tiny_gpt.pt
```

## Generate Text

After training:

```bash
python3 -m src.inference.generate
```

You can also call generation from Python:

```python
from src.inference.generate import generate_text

text = generate_text(
    checkpoint_path="checkpoints/tiny_gpt.pt",
    prompt="AI systems",
    max_new_tokens=20,
)
print(text)
```

## Run Tests

```bash
pytest
```

## Learning Goals

By studying this repository, you should understand:

- How raw text becomes model-ready tensors
- Why vocabularies and token IDs are needed
- How embeddings represent tokens as vectors
- What logits are and how they become probabilities
- How causal attention prevents future-token leakage
- How transformer blocks combine attention and feed-forward layers
- How next-token prediction trains GPT-style models
- How checkpoints connect training and inference

## Professional Positioning

This project demonstrates LLM engineering fundamentals through a readable GPT-style transformer implementation. It shows hands-on experience with PyTorch, tokenization and embedding systems, attention mechanism implementation, transformer architecture experimentation, training loops, checkpoint management, and AI systems engineering structure.

## Future Improvements

- Add multi-head attention
- Add byte-pair encoding or a character tokenizer
- Add experiment configs for different model sizes
- Add loss curves and training metrics
- Add a small FastAPI inference server
- Add simple model cards for trained checkpoints
- Add GitHub Actions for tests

## AI Security Roadmap

This architecture is prepared for future AI security engineering work:

- Prompt injection testing against local generation pipelines
- Adversarial prompt datasets
- Secure RAG experiments with retrieval-time filtering
- AI red teaming tools for prompt and output analysis
- Jailbreak pattern evaluation
- Model behavior logging for security review
- Safety-focused evaluation harnesses

The important design choice is separation: tokenizer, model, training, inference, and future API/security layers live in different modules. That makes it easier to add security experiments without mixing them into the core educational transformer code.
