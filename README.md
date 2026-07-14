# Neural ODE Transformer for Long-Sequence NLP

<p align="center">
  <strong>An experimental language-modeling architecture that replaces parts of the discrete Transformer stack with continuous-depth Neural ODE dynamics.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Neural%20Networks-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/torchdiffeq-Neural%20ODEs-6f42c1" alt="torchdiffeq">
  <img src="https://img.shields.io/badge/Dataset-WikiText--103-green" alt="WikiText-103">
  <img src="https://img.shields.io/badge/Task-Causal%20Language%20Modeling-orange" alt="Language Modeling">
</p>

## Overview

This repository explores a continuous-depth alternative to conventional Transformer layers for long-sequence natural language processing.

Instead of representing every transformation as a fixed stack of discrete feed-forward blocks, the model treats hidden representations—and, in one variant, attention states—as variables that evolve through an ordinary differential equation.

The project contains:

- A Neural ODE feed-forward block
- Multi-head continuous-attention components
- A joint hidden-state and attention ODE formulation
- Language-model training on WikiText
- GPT-2 tokenization
- Mixed-precision and gradient-accumulation support
- Checkpointing and perplexity-based evaluation
- Lightweight architecture tests

The repository is intended as a research prototype for studying continuous-depth sequence models, optimization behavior, memory efficiency, and long-context language modeling.

---

## Research Motivation

A standard Transformer applies a fixed sequence of discrete layers:

```text
h₀ → Layer₁ → h₁ → Layer₂ → h₂ → ... → hₙ
```

A Neural ODE model instead interprets representation depth as continuous time:

```text
dh(t) / dt = f(h(t), t)
```

The final representation is obtained by integrating the hidden state from an initial time to a final time.

This formulation provides a different perspective on network depth:

- Hidden states evolve through a continuous transformation.
- The ODE solver defines how the transformation is evaluated.
- Depth can be studied through integration dynamics rather than only layer count.
- Adjoint-based differentiation can reduce the memory required to backpropagate through the ODE solve.
- Attention dynamics can also be modeled as a continuously evolving state.

The central research question is:

> Can continuous hidden-state and attention dynamics provide a useful alternative to fixed-depth Transformer blocks for language modeling over longer sequences?

---

## Model Architecture

The primary model in this repository is `ODEAttnTransformer`.

```mermaid
flowchart TD
    A[Input Token IDs] --> B[Token Embeddings]
    B --> C[Sinusoidal Positional Encoding]
    C --> D[AttnODE Layer 1]
    D --> E[AttnODE Layer 2]
    E --> F[Additional AttnODE Layers]
    F --> G[Layer Normalization]
    G --> H[Linear Language-Model Head]
    H --> I[Next-Token Logits]
```

Each attention-ODE layer evolves two coupled states:

- Hidden representation: `h(t)`
- Attention matrix: `A(t)`

A simplified form of the dynamics is:

```text
dh/dt = FFN(h)
dA/dt = Softmax(QKᵀ / √d_head) − A
```

After integration, the evolved attention state is applied to the value projection:

```text
AttentionOutput = A(1)V(h(1))
```

Residual connections and layer normalization are then used before passing the representation to the next layer.

---

## Continuous Attention Formulation

The joint ODE block is implemented in:

```text
models/ode_attention_block.py
```

The block:

1. Projects the current hidden representation into query, key, and value tensors.
2. Computes an instantaneous attention distribution.
3. Evolves the attention state toward that distribution.
4. Evolves the hidden state through a continuous feed-forward network.
5. Returns the final hidden and attention states.

The default training model uses the Euler solver for computational efficiency. The underlying implementation also supports integration through `torchdiffeq`.

---

## Key Features

### Continuous-Depth Modeling

Feed-forward transformations are represented as ODE dynamics rather than only conventional discrete blocks.

### Joint Hidden and Attention Dynamics

The experimental attention architecture evolves both token representations and attention matrices.

### Adjoint-Based ODE Integration

`torchdiffeq.odeint_adjoint` is used in ODE components to support memory-conscious gradient computation.

### Long-Sequence Experiments

The repository contains configurations ranging from 256-token development runs to experimental 1,024-token training.

### Language-Model Training

Models are trained using causal next-token prediction and evaluated using cross-entropy loss and perplexity.

### Training Optimizations

The improved training pipeline includes:

- AdamW optimization
- Learning-rate warmup and linear scheduling
- Gradient accumulation
- Gradient clipping
- CUDA automatic mixed precision
- Best-checkpoint selection by validation perplexity
- Training and validation plots

---

## Repository Structure

```text
.
├── config.py
├── train.py
├── train_improved.py
├── train_real.py
├── eval.py
├── test.py
├── quick_test_attnode.py
├── requirements.txt
│
├── models/
│   ├── __init__.py
│   ├── continuous_attention.py
│   ├── ode_attention_block.py
│   ├── ode_block.py
│   ├── ode_func.py
│   ├── ode_transformer.py
│   ├── ode_transformer_attnnode.py
│   ├── ode_transformer_layer.py
│   └── ode_transformer_model.py
│
└── utils/
    ├── __init__.py
    ├── dataset.py
    ├── metrics.py
    └── train_utils.py
```

### Main Files

| File | Purpose |
|---|---|
| `models/ode_transformer_attnnode.py` | Main joint attention–Neural ODE language model |
| `models/ode_attention_block.py` | Coupled hidden-state and attention ODE dynamics |
| `models/ode_block.py` | Continuous feed-forward ODE block |
| `models/continuous_attention.py` | Multi-head attention implementation |
| `train_improved.py` | Main WikiText-103 training workflow |
| `train.py` | Lightweight development training workflow |
| `quick_test_attnode.py` | Fast shape and forward-pass test |
| `test.py` | Basic ODE-layer test |
| `eval.py` | Experimental checkpoint evaluation utilities |
| `config.py` | Small shared configuration prototype |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/mahnoortahir-cell/Neural-ODE-Transformer-for-Long-Sequence-NLP.git
cd Neural-ODE-Transformer-for-Long-Sequence-NLP
```

### 2. Create a virtual environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

The current repository contains an empty `requirements.txt`. Install the required packages directly:

```bash
python -m pip install --upgrade pip
pip install torch torchdiffeq transformers datasets tqdm matplotlib
```

A recommended `requirements.txt` is:

```text
torch
torchdiffeq
transformers
datasets
tqdm
matplotlib
```

For GPU training, install the PyTorch build that matches your CUDA version.

---

## Quick Architecture Test

Run a small forward pass before starting training:

```bash
python quick_test_attnode.py
```

The test creates a compact model and passes a random token sequence through it.

Expected output format:

```text
Output shape: torch.Size([1, 32, 2000])
```

A basic layer test is also available:

```bash
python test.py
```

---

## Training

## Recommended Training Workflow

The main training script is:

```bash
python train_improved.py
```

Its default experimental configuration includes:

| Parameter | Default |
|---|---:|
| Dataset | WikiText-103 |
| Tokenizer | GPT-2 |
| Sequence length | 256 |
| Model dimension | 256 |
| ODE-attention layers | 4 |
| Attention heads | 8 |
| Batch size | 4 |
| Gradient accumulation | 4 |
| Epochs | 2 |
| Learning rate | `5e-4` |
| Weight decay | `0.01` |
| Warmup steps | 200 |
| Max gradient norm | 1.0 |

The script:

1. Downloads WikiText-103 through Hugging Face Datasets.
2. Loads the GPT-2 tokenizer.
3. Tokenizes and groups text into fixed-length sequences.
4. Builds the `ODEAttnTransformer`.
5. Trains with AdamW and gradient accumulation.
6. Evaluates validation loss and perplexity.
7. Saves epoch checkpoints and the best model.
8. Plots training loss, validation loss, and perplexity.

Checkpoints are written to:

```text
checkpoints_improved/
```

Large checkpoint files are intentionally excluded from Git.

---

## Lightweight Development Run

For a smaller experiment:

```bash
python train.py
```

This script uses:

- WikiText-2
- 256-token sequences
- A smaller model dimension
- Two ODE-attention layers
- Two training epochs

It is useful for confirming that the data, tokenizer, model, and checkpoint pipeline work before running the larger configuration.

---

## Experimental Long-Sequence Workflow

`train_real.py` contains an experimental 1,024-token training configuration with:

- WikiText-103 raw text
- Model dimension 512
- Four layers
- Eight attention heads
- Gradient accumulation
- Mixed precision
- Periodic checkpoints

This path is a research draft and may require completion of the referenced model and utility modules before it can be treated as the primary reproducible training entry point.

---

## Evaluation

The training pipeline reports:

- Training cross-entropy loss
- Validation cross-entropy loss
- Validation perplexity
- Best validation checkpoint

Perplexity is computed as:

```text
Perplexity = exp(Average Cross-Entropy Loss)
```

The repository also contains `eval.py` for checkpoint-based evaluation experiments.

A typical evaluation workflow should:

1. Rebuild the model with the same architecture used during training.
2. Load the saved `model_state`.
3. Prepare the same tokenizer and sequence length.
4. Evaluate on a held-out validation or test split.
5. Report average loss and perplexity.

---

## Checkpoint Format

The improved training script saves:

```python
{
    "model_state": model.state_dict(),
    "optim_state": optimizer.state_dict(),
    "scheduler_state": scheduler.state_dict(),
    "epoch": epoch,
    "val_ppl": val_ppl
}
```

The best model is stored as:

```text
checkpoints_improved/best.pt
```

---

## Research Status

This repository is an experimental implementation rather than a finished production language model.

The codebase currently demonstrates:

- Neural ODE sequence transformations
- Coupled attention-state dynamics
- WikiText language-model training
- Perplexity-based validation
- Memory- and compute-aware training techniques

The repository does not yet include a committed benchmark table comparing the model against a parameter-matched standard Transformer. Performance claims should therefore be based on reproducible training logs and saved evaluation results rather than architecture alone.

---

## Recommended Experimental Comparison

For a rigorous study, compare the ODE Transformer with a standard Transformer under matched settings:

| Control Variable | Keep Consistent |
|---|---|
| Dataset | Same WikiText split |
| Tokenizer | GPT-2 tokenizer |
| Sequence length | Same number of tokens |
| Parameter count | Approximately matched |
| Optimizer | AdamW |
| Learning-rate schedule | Same schedule |
| Training tokens | Same total token budget |
| Random seeds | Multiple repeated runs |

Recommended metrics:

- Validation and test perplexity
- Training time per epoch
- Peak GPU memory
- Inference latency
- Number of model parameters
- Gradient stability
- Performance across increasing sequence lengths

---

## Known Limitations

- The repository is an evolving research prototype.
- `requirements.txt` is currently empty.
- Some experimental modules are incomplete or represent earlier design variants.
- The main attention calculation still has quadratic sequence-length complexity.
- Euler integration is fast but provides a coarse approximation of continuous dynamics.
- Long-sequence experiments require substantial GPU memory.
- Checkpoints and complete benchmark logs are not included in the repository.
- No production inference service is provided.
- The model has not been validated for safety-critical or high-stakes use.

---

## Future Work

- Add a complete parameter-matched Transformer baseline
- Add reproducible benchmark scripts and fixed random seeds
- Complete the 1,024-token training and evaluation path
- Support adaptive ODE solvers and compare solver trade-offs
- Add causal attention masking
- Reduce the quadratic memory cost of full attention
- Add gradient checkpointing across complete model layers
- Track experiments with Weights & Biases or MLflow
- Add automated tests and continuous integration
- Publish training curves and benchmark tables
- Evaluate on PG-19 and additional long-document datasets
- Study stability of continuous attention dynamics
- Add text-generation and checkpoint-loading scripts

---

## Research Contribution

The repository investigates a hybrid design in which:

1. Token representations are embedded and positionally encoded.
2. Hidden states evolve through continuous feed-forward dynamics.
3. Attention matrices are treated as evolving state variables.
4. The final attention state is applied to value representations.
5. Residual connections and normalization retain Transformer-style optimization structure.
6. The architecture is trained as a causal language model.

The project is useful for studying the relationship between:

- Neural ODEs
- Continuous-depth networks
- Transformer attention
- Long-sequence modeling
- Memory-efficient backpropagation
- Language-model perplexity

---

## Author

**Mahnoor Tahir**

- GitHub: [mahnoortahir-cell](https://github.com/mahnoortahir-cell)
- LinkedIn: [mahnoor-tahir0](https://www.linkedin.com/in/mahnoor-tahir0/)

---

## Citation

```bibtex
@software{tahir_neural_ode_transformer_2026,
  author = {Mahnoor Tahir},
  title = {Neural ODE Transformer for Long-Sequence NLP},
  year = {2026},
  url = {https://github.com/mahnoortahir-cell/Neural-ODE-Transformer-for-Long-Sequence-NLP}
}
```

## License

No license file is currently included. Add a license before allowing reuse or redistribution of the project.
