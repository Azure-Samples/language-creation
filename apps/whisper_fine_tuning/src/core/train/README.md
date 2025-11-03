# Whisper Training Module

This package contains the training entry points and supporting utilities for fine-tuning Whisper models after the audio corpora have been promoted to the "silver" stage.

## Contents

```
core/train/
├── README.md               # This file
├── main_train.py           # Primary CLI for LoRA-based Whisper fine-tuning
├── main_train_nemo.py      # Alternative CLI for NeMo RNNT experiments
└── core/                   # Training configs, helpers, and Trainer implementation
```

## Prerequisites
- Python 3.11+
- Dataset prepared with `src/core/data_prep/main_silver_data_prep.py` and stored under `data/silver/dataset`
- GPU-enabled environment (CUDA required for full training loop)
- Dependencies installed via `poetry install` or `pip install -e .`
- Azure credentials configured if you plan to log to a remote MLflow tracking server

## Quick Start

1. Ensure the silver dataset exists:
   ```bash
   python src/core/data_prep/main_silver_data_prep.py \
     --train_datasets data/raw/training \
     --eval_datasets data/raw/evaluation \
     --test_datasets data/raw/testing
   ```
2. Launch training with the primary CLI:
   ```bash
   python apps/whisper_fine_tuning/src/core/train/main_train.py \
     --model_name openai/whisper-large-v2 \
     --dataset apps/whisper_fine_tuning/data/silver/dataset \
     --output_dir output_model_dir \
     --apply_lora True
   ```
3. Monitor MLflow for run metadata, metrics, and artifacts.


- All console and logging output will be saved as an MLflow artifact (`training_console.log`).

## CLI Overview (`main_train.py`)
- `--model_name`: Hugging Face identifier for the base Whisper model.
- `--dataset`: Path to the on-disk Hugging Face dataset produced during data prep.
- `--language`: Friendly label used in the auto-generated MLflow experiment name.
- `--apply_lora`: Toggle LoRA adapters (defaults to `True`).
- `--train_strategy`: Accepts `steps` or `epoch`; controls scheduler setup.
- `--experiment_name`: Optional MLflow experiment override; otherwise auto-generated.
- Additional arguments mirror those in the existing training scripts (e.g., sampling rate, num_proc, output_dir).

## Configuration Notes
- LoRA hyperparameters and trainer defaults live under `core/train/core/config.py`.
- Adjust training behaviors by modifying `ModelLoraConfig` or `TrainingArgsConfig`.
- Update `core/train/core/train.py` if you need custom callbacks, evaluation loops, or logging tweaks.

## Logging and Artifacts
- Each run logs arguments and environment info via the Python logger.
- MLflow captures metrics, parameters, and checkpoints saved to `output_model_dir`.
- GPU diagnostics (device count, CUDA version) are emitted at startup to help verify hardware availability.

## Troubleshooting
- **CUDA not available**: Confirm drivers and the correct device are visible (`nvidia-smi`).
- **Dataset schema issues**: Re-run the silver data prep CLI to ensure audio and transcripts align.
- **Import errors** from nested packages: The scripts programmatically extend `sys.path`; verify you execute them from the repository root.

## Next Steps
- For Azure ML execution, wire `python deployment/training/job_train.py` into your job definition.
- Use `main_train_nemo.py` when experimenting with NeMo RNNT models or alternative architectures.
