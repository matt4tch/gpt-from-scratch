# Build an LLM From Scratch Notes

This repo is my working code while following Sebastian Raschka's
*Build a Large Language Model (From Scratch)*. It is intentionally a little rough:
most files are small chapter-style scripts, not a polished Python package.

The code walks from tokenization and embeddings through attention, a GPT-style
model, simple pretraining, and small fine-tuning examples.

## Setup

The repo uses Python with PyTorch and tiktoken. I used the local virtual
environment already in the project:

```bash
source venv/bin/activate
```

If setting this up from scratch, install the main dependencies:

```bash
pip install torch tiktoken
```

The first `tiktoken.get_encoding("gpt2")` call may download the GPT-2 tokenizer
files if they are not already cached.

## File Map

- `simple_tokenizers.py`, `tokenizer_client.py`: early tokenizer experiments
- `Dataset.py`, `DataLoader.py`: sliding-window GPT dataset and dataloader
- `embeddings.py`, `larger_embeddings.py`: token and positional embedding demos
- `simplified_attention.py`, `self_attention.py`: self-attention, causal
  attention, and multi-head attention modules
- `architecture.py`: layer norm, GELU, feed-forward block, transformer block,
  and GPT model
- `generate.py`: greedy, temperature, and top-k text generation helpers
- `gpt_client.py`: chapter 4 style GPT architecture and generation demo
- `pretraining.py`: train/validation loss, toy pretraining loop, and checkpoint
  save/load
- `classification.py`, `spam.csv`: small spam classifier fine-tuning example
- `instruction_tuning.py`, `instruction_data.json`: small instruction
  fine-tuning example
- `the-verdict.txt`: tiny text corpus used for the book-style language model
  demos

## Running The Demos

Use the project virtual environment, then run scripts directly:

```bash
venv/bin/python gpt_client.py
venv/bin/python pretraining.py
venv/bin/python classification.py
venv/bin/python instruction_tuning.py
```

The examples are intentionally tiny so they run on a laptop. The generated text
will not be good after these short runs; the goal is to exercise the full LLM
pipeline from data loading to generation and fine-tuning.

## Current Progress

The repo now covers the book's main build path:

1. Tokenizing text and creating token IDs
2. Sampling text with a sliding context window
3. Token and positional embeddings
4. Self-attention, causal attention, and multi-head attention
5. GPT-style transformer blocks and model wiring
6. Text generation with greedy decoding, temperature, and top-k sampling
7. Toy pretraining on `the-verdict.txt`
8. Saving and loading model weights
9. Classification fine-tuning on a tiny spam dataset
10. Instruction fine-tuning on a tiny instruction dataset

## Notes

This is educational code. The datasets and model configs are deliberately small,
and the scripts favor showing the book concepts over clean abstractions. Local
model checkpoints are ignored by git.
