# Whisper Fine-Tuning Pipeline

This project provides an end-to-end workflow for preparing custom audio datasets, fine-tuning OpenAI’s Whisper models with LoRA/PEFT, and operationalizing the resulting checkpoints on Azure ML.

## Highlights
- LoRA-based fine-tuning scripts that minimize GPU memory requirements.
- Data ingestion utilities that convert raw audio into Hugging Face `datasets` format.
- MLflow integration for experiment tracking and artifact storage.
- Azure ML job definitions for cloud-scale training and evaluation.

## Project Layout
```
apps/whisper_fine_tuning/
├── deployment/                # Azure ML job specs and training entrypoints
├── docs/                      # Diagrams and supporting documentation
├── infra/                     # Infrastructure-as-code templates
├── notebooks/                 # Exploratory analysis and inference notebooks
├── src/core/                  # Data prep, training, and evaluation modules
└── data/                      # Example datasets (raw/silver) – ignored in git
```

## Quick Start
1. **Install dependencies**
   ```bash
   poetry env use 3.12
   poetry install
   ```
   Activate the environment with `poetry shell` or your preferred virtualenv tool.

2. **Prepare raw audio**
   ```bash
   python src/core/data_prep/main_data_prep.py \
     --source_data_dir data/raw/audios/matis \
     --output_data_dir data/raw/training \
     --domain train
   ```
   Repeat for `--domain evaluation` and `--domain test`. See `src/core/data_prep/README.md` for more options.

3. **Generate silver dataset**
   ```bash
   python src/core/data_prep/main_silver_data_prep.py \
     --train_datasets data/raw/training \
     --eval_datasets data/raw/evaluation \
     --test_datasets data/raw/testing
   ```

4. **Train Whisper with LoRA**
   ```bash
   python src/core/train/main_train.py \
     --model_name openai/whisper-large-v2 \
     --dataset data/silver/dataset \
     --language Matis \
     --output_dir output_model_dir \
     --apply_lora True
   ```

## Running on Azure ML
Submit the packaged job using the provided YAML spec:
```bash
az ml job create --file deployment/training_job.yaml
```
Customize compute, environment, and inputs inside the YAML before submission.

## Evaluation & Inference
- Offline evaluation: `python src/core/evaluation/evaluation_process.py --eval_datasets data/raw/testing ...`
- NeMo experiments: `python src/core/train/main_train_nemo.py --dataset_path data/silver/dataset ...`
- Inference notebook: `notebooks/fine_tuned_usage.ipynb`

## Key CLI Arguments
| Script | Argument | Description |
| --- | --- | --- |
| `main_data_prep.py` | `--source_data_dir` | Folder with `audio_paths` and `text` mappings |
|                     | `--domain` | `train`, `test`, `evaluation`, or `all` |
| `main_silver_data_prep.py` | `--train_datasets`/`--eval_datasets` | Hugging Face datasets produced by the raw prep stage |
| `main_train.py` | `--model_name` | Base Whisper checkpoint (default `openai/whisper-small`) |
|                  | `--apply_lora` | Enable/disable LoRA adapters |
|                  | `--experiment_name` | MLflow experiment name; auto-generated if omitted |

Full option lists live in each script’s `--help` output.

## MLflow & Logging
- Runs log configuration, metrics, and console output (see `training_console.log`).
- Checkpoints are written to `output_model_dir/` and can be registered with MLflow or uploaded to Azure.

## Pre-Commit Hooks
Install dependencies once, then run the hook suite locally before committing:
```
pip install pre-commit
pre-commit install

# Format/lint only the files staged for commit
pre-commit run

# (Optional) check the entire tree
pre-commit run --all-files
```
Hooks enforce formatting and linting before changes land in version control.

## Troubleshooting
- Verify `environment.yml` or `pyproject.toml` dependencies are installed.
- Ensure datasets follow the expected directory structure (`data/raw/audios/...`).
- For Azure ML issues, confirm workspace credentials and compute targets.

## Fine-Tuning Tips
| Parameter | Recommended | Why |
| --- | --- | --- |
| `per_device_train_batch_size` | 4–8 | Small datasets benefit from smaller batches |
| `num_train_epochs` | 10–30 | Compensate for limited data with more passes |
| `warmup_steps` | 50–100 | Faster ramp-up than large fixed counts |
| `eval_strategy` | `epoch` | Evaluate once per epoch to avoid noise |
| `save_strategy` | `epoch` | Align checkpointing with evaluation |
| `load_best_model_at_end` | `True` | Automatically keep the best-performing checkpoint |

Additional guidance on data augmentation, freezing layers, early stopping, and MLflow logging is summarized in `src/core/train/README.md`.

## License
Licensed under the MIT License. Contributions and issues are welcome.
