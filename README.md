# A from-scratch decoder-only Transformer in Cangjie

A minimal decoder-only Transformer implemented from scratch in the Cangjie programming language, **with no deep learning framework of any kind** — tensor operations, backpropagation, and the AdamW optimizer are all hand-written.

**Zero external dependencies; compiles directly to a standalone executable.** Ideal for understanding the underlying math of LLMs.

## Requirements

- Cangjie compiler: `cjc` 1.0.6 (cjnative), installed at `D:\Program\Cangjie`
- No third-party libraries — only the standard library: `std.math`, `std.random`, `std.fs`, `std.collection`, `std.convert`

## Model Architecture

| Component | Implementation |
|------|------|
| Tokenization | Byte-level (equivalent to character-level on ASCII corpora), vocabulary size 58 |
| Embedding | Token embedding + learned positional encoding |
| Attention | Single-head causal self-attention (with causal mask) |
| Normalization | RMSNorm (hand-written forward + backward) |
| Feed-forward network | Linear → ReLU → Linear (4× hidden dimension) |
| Output | Linear projection to vocabulary + softmax |
| Optimization | Hand-written backpropagation + AdamW with warmup / cosine decay |
| Generation | Autoregressive generation with temperature sampling |

**Scale**: a single Transformer layer, D=48, context length T=24, ~**32K parameters**.

## Project Structure

```
mini-llm-cj/
├── tensor.cj        # Tensor ops (matmul / transpose / softmax / RMSNorm / ReLU, etc.)
├── model.cj         # Model definition, forward pass, backpropagation, AdamW
├── data.cj          # Byte-level tokenizer + corpus loader
├── main.cj          # Training loop, generation, CLI arguments
├── data.txt         # Training corpus (TinyStories-style)
├── params.txt       # Trained model parameters (one float per line)
├── train_log.txt    # Training log
├── test_e2e.py      # End-to-end test (train → save → load → generate)
└── mini_llm.exe     # Compiled binary
```

## Build and Run

```bash
cd mini-llm-cj

# Build (no warnings, no errors)
cjc tensor.cj model.cj data.cj main.cj -o mini_llm.exe

# Train (1500 steps by default)
mini_llm.exe

# Specify the number of steps
mini_llm.exe --steps 3000

# Adjust the learning rate
mini_llm.exe --steps 1000 --lr 0.002

# Load trained parameters and generate
mini_llm.exe --generate
```

## Training Results

Loss decreases steadily during training (measured):

| Steps | Loss |
|------|------|
| 1 | 4.10 |
| 100 | 2.99 |
| 200 | 2.17 |
| 300 | 1.86 |
| 1200 | see train_log.txt |

As training progresses, the model gradually picks up English spelling, common words, and TinyStories-style sentence patterns, and can generate mostly grammatical children's story snippets.

## Key Implementation Notes

- **Backpropagation**: Hand-written gradients for softmax, RMSNorm, ReLU, and matrix multiplication, propagated layer by layer and accumulated into each parameter's gradient.
- **RMSNorm gradient**: Two paths — the gradient with respect to `weight`, plus the normalized input gradient with the mean-term correction.
- **Causal mask**: The upper triangle of the attention scores is set to `-1e9`, becoming approximately 0 after softmax, which enforces the autoregressive property.
- **Parameter persistence**: A plain text file with one `Float64` per line, saved and loaded in a fixed order.
