import os

os.environ.setdefault("LIGHTNING_DISABLE_ADLFS_IMPORT", "1")
os.environ.setdefault("NUMBA_CUDA_ARCH_LIST", "70")  # use "75" if you prefer
os.environ.setdefault("NUMBA_CUDA_USE_NVIDIA_BINDING", "1")

import argparse
import logging

import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import mlflow
import pytorch_lightning as pl
import torch

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
from datasets import load_from_disk
from huggingface_hub import hf_hub_download

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from apps.whisper_fine_tuning.src.core.train.core.train_nemo import (
    RNNTDataConfig,
    RNNTLoraConfig,
    RNNTOptimConfig,
    RNNTTrainerConfig,
    train_nemo_from_datasets,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import faulthandler

faulthandler.enable()


def resolve_checkpoint_path(
    checkpoint_path: Optional[str],
    repo_id: str,
    filename: str,
    token: Optional[str],
) -> str:
    if checkpoint_path:
        path = Path(checkpoint_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {path}")
        return str(path)
    logger.info("Downloading %s (%s) from Hugging Face Hub...", repo_id, filename)
    return hf_hub_download(repo_id=repo_id, filename=filename, token=token)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune NVIDIA Parakeet RNNT with NeMo + LoRA."
    )
    parser.add_argument("--dataset_path", type=str, default="data/silver/dataset")
    parser.add_argument("--audio_column", type=str, default="audio")
    parser.add_argument("--text_column", type=str, default="sentence")
    parser.add_argument("--output_dir", type=str, default="output_model_dir/nemo_rnnt")
    parser.add_argument("--manifest_dir", type=str, default=None)
    parser.add_argument("--validation_split", type=float, default=0.02)

    parser.add_argument("--max_epochs", type=int, default=500)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=4)
    parser.add_argument("--grad_accumulation", type=int, default=4)
    parser.add_argument("--gradient_clip_val", type=float, default=1.0)
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--accelerator", type=str, default=None)
    parser.add_argument("--devices", type=int, default=None)
    parser.add_argument("--strategy", type=str, default=None)
    parser.add_argument("--limit_train_batches", type=float, default=None)
    parser.add_argument("--limit_val_batches", type=float, default=None)
    parser.add_argument("--log_every_n_steps", type=int, default=10)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--disable_checkpointing", action="store_true")

    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--sample_rate", type=int, default=16000)

    parser.add_argument(
        "--apply_lora", dest="apply_lora", action="store_true", default=True
    )
    parser.add_argument("--no_lora", dest="apply_lora", action="store_false")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_target_modules", type=str, default=None)
    parser.add_argument("--lora_adapter_name", type=str, default="rnnt_lora")
    parser.add_argument("--use_dora", action="store_true")

    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument(
        "--checkpoint_repo",
        type=str,
        default="nvidia/parakeet-rnnt-110m-da-dk",
    )
    parser.add_argument(
        "--checkpoint_filename",
        type=str,
        default="parakeet-rnnt-110m-da-dk.nemo",
    )
    parser.add_argument("--hf_token", type=str, default=None)

    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--mlflow_tracking_uri", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)

    if args.seed is not None:
        pl.seed_everything(args.seed, workers=True)

    if args.experiment_name is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        args.experiment_name = f"nemo-rnnt-{timestamp}"
    mlflow.set_experiment(args.experiment_name)
    logger.info("Using MLflow experiment: %s", args.experiment_name)

    logger.info("Arguments: %s", vars(args))

    gpu_available = torch.cuda.is_available()
    logger.info("CUDA available: %s", gpu_available)
    if gpu_available:
        logger.info("CUDA devices: %d", torch.cuda.device_count())
        logger.info(
            "Current device: %s",
            torch.cuda.get_device_name(torch.cuda.current_device()),
        )
    else:
        logger.warning("GPU not detected; training will fall back to CPU.")

    dataset = load_from_disk(args.dataset_path)
    train_dataset = dataset["train"]
    val_dataset = None
    for split in ("eval", "validation", "dev", "test"):
        if split in dataset:
            val_dataset = dataset[split]
            break

    checkpoint_path = resolve_checkpoint_path(
        args.checkpoint_path,
        repo_id=args.checkpoint_repo,
        filename=args.checkpoint_filename,
        token=args.hf_token,
    )

    trainer_config = RNNTTrainerConfig(
        max_epochs=args.max_epochs,
        accumulate_grad_batches=args.grad_accumulation,
        gradient_clip_val=args.gradient_clip_val,
        precision=args.precision,
        accelerator=args.accelerator,
        devices=args.devices,
        strategy=args.strategy,
        log_every_n_steps=args.log_every_n_steps,
        enable_checkpointing=not args.disable_checkpointing,
        deterministic=args.deterministic,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
    )

    data_config = RNNTDataConfig(
        train_batch_size=args.train_batch_size,
        val_batch_size=args.eval_batch_size,
        num_workers=args.num_workers,
        sample_rate=args.sample_rate,
    )

    optim_config = RNNTOptimConfig(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay or None,
        warmup_steps=args.warmup_steps if args.warmup_steps > 0 else None,
    )

    target_modules = (
        [
            module.strip()
            for module in args.lora_target_modules.split(",")
            if module.strip()
        ]
        if args.lora_target_modules
        else None
    )
    lora_config = RNNTLoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        use_dora=args.use_dora,
        adapter_name=args.lora_adapter_name,
    )

    artifact_path = train_nemo_from_datasets(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        base_checkpoint_path=checkpoint_path,
        output_dir=args.output_dir,
        audio_column=args.audio_column,
        text_column=args.text_column,
        trainer_config=trainer_config,
        data_config=data_config,
        optim_config=optim_config,
        lora_config=lora_config,
        apply_lora=args.apply_lora,
        manifest_dir=args.manifest_dir,
        validation_split=args.validation_split,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        track_experiment=True,
    )

    logger.info("Fine-tuned model saved to %s", artifact_path)


if __name__ == "__main__":
    main()
