# NVIDIA NeMo Aligner - DPO Training

> Align language models to human preferences using Direct Preference Optimization (DPO), without training a separate reward model.

## Overview

### What is this?

This repository implements the **Direct Preference Optimization (DPO)** training workflow using [NVIDIA NeMo Aligner](https://github.com/NVIDIA/NeMo-Aligner). DPO is a method for aligning language models with human preferences by directly optimizing the model on pairs of preferred and dispreferred responses, bypassing the need for a separate reward model or reinforcement learning loop.

### Why use this?

Traditional RLHF (Reinforcement Learning from Human Feedback) requires training a reward model, then running a complex multi-process PPO optimization loop with actor, critic, and reward model servers. DPO simplifies this to a single supervised training step:

- **No reward model needed** - preferences are learned directly from chosen/rejected pairs
- **No RL infrastructure** - no actor-critic servers, no PPO hyperparameter tuning
- **Simpler pipeline** - goes from SFT model + preference data to aligned model in one step
- **Stable training** - avoids the instability common in PPO-based RLHF

### When to use this?

DPO is the right choice when you:

- Have a **preference dataset** with chosen and rejected response pairs
- Want to align a model that has already been fine-tuned (SFT)
- Prefer a **simpler training pipeline** over PPO-based RLHF
- Have **high-quality preference data** where the preferred responses are clearly better

**Example use cases:**
- Aligning a chat model to prefer helpful, harmless responses over toxic ones
- Teaching a model to follow instructions more precisely based on human rankings
- Fine-tuning a model on domain-specific quality preferences (e.g., code quality, medical accuracy)

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (A100 80GB recommended for large models)
- NeMo Toolkit and NeMo Aligner installed (for production training)
- A pretrained `.nemo` model checkpoint (typically from SFT training)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-aligner-dpo-training.git
cd workflow-nvidia-nemo-aligner-dpo-training
pip install -r requirements.txt
```

### Prepare Your Data

Create a JSONL file where each line contains a prompt with chosen and rejected responses:

```json
{"prompt": "What is the capital of France?", "chosen_response": "The capital of France is Paris.", "rejected_response": "France is in Europe."}
{"prompt": "Explain gravity.", "chosen_response": "Gravity is a fundamental force that attracts objects with mass toward each other.", "rejected_response": "Things fall down."}
```

Validate your dataset:

```bash
python scripts/prepare_data.py validate --input /path/to/train.jsonl
```

### Run Training

**With NeMo Aligner (production, multi-GPU):**

```bash
python scripts/train.py --config config/default.yaml \
    model.restore_from_path=/path/to/sft_model.nemo \
    model.data.train_ds.file_path=/path/to/train.jsonl \
    model.data.validation_ds.file_path=/path/to/val.jsonl
```

**Standalone mode (development/testing, no NeMo required):**

```bash
python scripts/train.py --standalone --config config/default.yaml \
    model.data.train_ds.file_path=/path/to/train.jsonl \
    model.data.validation_ds.file_path=/path/to/val.jsonl
```

---

## Project Structure

```
workflow-nvidia-nemo-aligner-dpo-training/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── default.yaml                    # Default training configuration
│   └── experiments/
│       ├── lora_dpo.yaml               # LoRA-based DPO (lower memory)
│       └── large_scale_dpo.yaml        # Multi-node production config
├── src/
│   ├── data/
│   │   ├── dataset.py                  # DPO dataset loading & preprocessing
│   │   ├── collate.py                  # Batch collation with padding & masks
│   │   └── packing.py                  # Sequence packing for GPU efficiency
│   ├── models/
│   │   ├── dpo_model.py                # DPO model wrapper & reference policy
│   │   └── loss.py                     # DPO, IPO, and RPO loss functions
│   ├── training/
│   │   └── trainer.py                  # DPO training loop implementation
│   └── utils/
│       ├── config.py                   # YAML config loading & CLI overrides
│       └── helpers.py                  # Seed, logging, parameter counting
├── scripts/
│   ├── train.py                        # Main training entry point
│   ├── prepare_data.py                 # Data conversion, validation, packing
│   └── evaluate.py                     # Model evaluation on test data
└── tests/
    ├── test_data.py                    # Dataset and collation tests
    └── test_loss.py                    # Loss function tests
```

**Why this structure?** DPO training is an ML training workflow with distinct concerns: data processing, model definition (with loss variants), and training orchestration. The structure separates these into `src/data/`, `src/models/`, and `src/training/` respectively, following standard ML project conventions. The `scripts/` directory provides clear entry points, and `config/` keeps hyperparameters separate from code.

---

## Configuration

All training parameters are controlled via YAML configuration files in `config/`. Override any parameter via CLI:

```bash
python scripts/train.py --config config/default.yaml \
    model.dpo.ref_policy_kl_penalty=0.5 \
    model.global_batch_size=128 \
    trainer.dpo.max_epochs=2
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.dpo.ref_policy_kl_penalty` | Beta: KL divergence penalty weight. Controls how far the model can deviate from the reference policy. | `0.2` |
| `model.dpo.preference_loss` | Loss function variant: `dpo`, `ipo`, `rpo_sq`, `rpo_bwd_kl`, `rpo_fwd_kl` | `dpo` |
| `model.dpo.sft_loss_weight` | Weight for auxiliary SFT loss on chosen responses. 0 disables it. | `0.0` |
| `model.global_batch_size` | Global batch size across all GPUs. 256 or 512 recommended. | `64` |
| `model.micro_batch_size` | Per-GPU micro batch size. | `1` |
| `model.peft.peft_scheme` | `"none"` for full-parameter, `"lora"` for LoRA training. | `"none"` |
| `model.data.data_impl` | Dataset format: `jsonl` or `packed_jsonl`. | `jsonl` |
| `trainer.dpo.max_epochs` | Maximum training epochs (rarely need more than 3). | `1` |
| `trainer.dpo.gradient_clip_val` | Maximum gradient norm for clipping. | `1.0` |

### DPO Loss Variants

| Variant | Description | When to Use |
|---------|-------------|-------------|
| `dpo` | Standard DPO with logistic loss. | General-purpose alignment. Default choice. |
| `ipo` | Identity Preference Optimization with squared loss. | When DPO training is unstable. |
| `rpo_sq` | Reward-aware PO with squared error. | When you have calibrated reward scores. |
| `rpo_bwd_kl` | RPO with backward KL divergence. | When reward distribution matching matters. |
| `rpo_fwd_kl` | RPO with forward KL divergence. | Alternative reward distribution matching. |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare Preference Dataset

Format your data as JSONL with chosen/rejected response pairs:

```json
{
    "prompt": "Explain quantum computing in simple terms.",
    "chosen_response": "Quantum computing uses quantum bits (qubits) that can exist in multiple states simultaneously...",
    "rejected_response": "Quantum computing is complicated."
}
```

For RPO variants, include reward scores:

```json
{
    "prompt": "Write a haiku about coding.",
    "chosen_response": "Lines of logic flow\nBugs hide in the semicolons\nStack overflow saves",
    "rejected_response": "Code is fun to write",
    "chosen_reward": 0.95,
    "rejected_reward": 0.3
}
```

Convert from other formats:

```bash
python scripts/prepare_data.py convert \
    --input /path/to/anthropic_hh.jsonl \
    --output /path/to/dpo_train.jsonl \
    --format anthropic_hh
```

#### Step 2: (Optional) Pack Sequences

For large-scale training, pack multiple preference pairs into longer sequences to minimize padding:

```bash
python scripts/prepare_data.py pack \
    --input /path/to/dpo_train.jsonl \
    --output-dir /path/to/packed/ \
    --pack-sizes 4096 8192 \
    --algorithm first_fit_decreasing
```

Then set `model.data.data_impl=packed_jsonl` in your config.

#### Step 3: Configure Training

Choose a configuration:

```bash
# Default (single-node)
python scripts/train.py --config config/default.yaml ...

# LoRA DPO (lower memory, no separate reference model needed)
python scripts/train.py --config config/experiments/lora_dpo.yaml ...

# Large-scale multi-node
python scripts/train.py --config config/experiments/large_scale_dpo.yaml ...
```

Validate your configuration before launching:

```bash
python scripts/train.py --dry-run --config config/default.yaml \
    model.restore_from_path=/path/to/model.nemo \
    model.data.train_ds.file_path=/path/to/train.jsonl
```

#### Step 4: Launch Training

```bash
python scripts/train.py --config config/default.yaml \
    model.restore_from_path=/path/to/sft_model.nemo \
    model.data.train_ds.file_path=/path/to/train.jsonl \
    model.data.validation_ds.file_path=/path/to/val.jsonl \
    model.dpo.ref_policy_kl_penalty=0.2 \
    model.global_batch_size=256
```

#### Step 5: Evaluate and Export

```bash
python scripts/evaluate.py \
    --checkpoint /path/to/checkpoint.pt \
    --test-data /path/to/test.jsonl \
    --config config/default.yaml \
    --output results/eval_metrics.json
```

Key metrics to monitor:
- **accuracy**: Fraction of pairs where the model assigns higher reward to chosen vs rejected. Should increase during training.
- **rewards_chosen_mean** vs **rewards_rejected_mean**: The gap should widen during training.
- **loss**: Should decrease over training steps.

### Advanced Options

**Full-parameter vs LoRA training:**
- Full-parameter: Saves a complete copy of the reference model on CPU. Requires ~2x the GPU memory of inference. Better alignment quality.
- LoRA: The base model (without adapters) serves as the reference policy. Much lower memory. Set `model.peft.peft_scheme=lora`.

**Auxiliary SFT loss:**
Adding a small SFT loss on the chosen responses can stabilize training:
```bash
model.dpo.sft_loss_weight=0.1
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints on all public functions and follows standard Python conventions. Source files include module and function docstrings referencing the corresponding NeMo Aligner implementation.

---

## References

- [NeMo-Aligner Repository](https://github.com/NVIDIA/NeMo-Aligner) - Source implementation
- [NeMo Aligner DPO Guide](https://docs.nvidia.com/nemo-framework/user-guide/latest/modelalignment/dpo.html) - Official documentation
- [DPO Paper](https://arxiv.org/abs/2305.18290) - Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model" (2023)
- [NeMo-Aligner Paper](https://arxiv.org/abs/2405.01481) - NeMo-Aligner: Scalable Toolkit for Efficient Model Alignment

---

## License

This project is for educational and reference purposes. The underlying NeMo Aligner framework is licensed under the [Apache License 2.0](https://github.com/NVIDIA/NeMo-Aligner/blob/main/LICENSE).
