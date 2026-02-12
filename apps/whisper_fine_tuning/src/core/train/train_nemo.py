import json
import logging
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import mlflow
import pytorch_lightning as pl
import torch
from datasets import Dataset
from nemo.collections.asr.models import EncDecRNNTBPEModel
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

try:
    from nemo.collections.common.parts.mixins.adapter_mixins import LoraConfig as NemoLoraConfig
except ImportError:
    NemoLoraConfig = None


@dataclass
class RNNTTrainerConfig:
    max_epochs: int = 3
    accumulate_grad_batches: int = 1
    gradient_clip_val: float = 1.0
    precision: str = "16-mixed"
    accelerator: Optional[str] = None
    devices: Optional[int] = None
    strategy: Optional[str] = None
    log_every_n_steps: int = 10
    enable_checkpointing: bool = True
    deterministic: bool = False
    limit_train_batches: Optional[float] = None
    limit_val_batches: Optional[float] = None


@dataclass
class RNNTDataConfig:
    train_batch_size: int = 8
    val_batch_size: int = 4
    num_workers: int = 4
    sample_rate: int = 16000
    max_duration: Optional[float] = None
    min_duration: Optional[float] = None
    pin_memory: bool = True
    augmentor: Optional[Dict[str, Any]] = None


@dataclass
class RNNTOptimConfig:
    learning_rate: float = 1e-4
    weight_decay: Optional[float] = None
    warmup_steps: Optional[int] = None


@dataclass
class RNNTLoraConfig:
    r: int = 8
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: Optional[Sequence[str]] = None
    use_dora: bool = False
    adapter_name: str = "rnnt_lora"


def create_manifest_from_dataset(
    dataset: Dataset,
    manifest_path: str,
    audio_column: str,
    text_column: str,
    sample_rate: int,
) -> str:
    """Write a NeMo-compatible JSONL manifest from a Hugging Face dataset."""
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    print("*********")

    with manifest_file.open("w", encoding="utf-8") as handle:
        for row in dataset:
            audio_path = row["audio_path"]
            if not audio_path:
                raise ValueError(
                    "Each row must include an audio path for NeMo manifests."
                )

            duration = None
            # Prefer explicit columns produced during data prep
            if "duration" in row and row["duration"] is not None:
                duration = float(row["duration"])
            elif "input_length" in row and row["input_length"] is not None:
                duration = float(row["input_length"])

            # Fall back to metadata from decoded Audio features, if present
            audio = row.get(audio_column)
            if duration is None and isinstance(audio, dict):
                meta = audio
                if meta.get("duration"):
                    duration = float(meta["duration"])
                elif meta.get("array") is not None and meta.get("sampling_rate"):
                    duration = len(meta["array"]) / float(meta["sampling_rate"])

            if duration is None:
                raise ValueError(
                    f"Could not determine duration for {audio_path}. "
                    "Add a 'duration' or 'input_length' column when preparing the dataset."
                )

            entry = {
                "audio_filepath": str(Path(audio_path).expanduser().resolve()),
                "text": row[text_column],
                "duration": duration,
            }
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    logger.info("Wrote %d rows to %s", len(dataset), manifest_file)
    return str(manifest_file.resolve())


class NemoRNNTTrainer:
    """Fine-tune a NeMo RNNT model with optional LoRA and MLflow logging."""

    def __init__(
        self,
        base_checkpoint_path: str,
        output_dir: str,
        trainer_config: RNNTTrainerConfig,
        data_config: RNNTDataConfig,
        optim_config: RNNTOptimConfig,
        apply_lora: bool = True,
        lora_config: Optional[RNNTLoraConfig] = None,
        track_experiment: bool = True,
    ) -> None:
        self.base_checkpoint_path = base_checkpoint_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.trainer_config = trainer_config
        self.data_config = data_config
        self.optim_config = optim_config
        self.apply_lora = apply_lora
        self.lora_config = lora_config or RNNTLoraConfig()
        self.track_experiment = track_experiment

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = Path(base_checkpoint_path).stem
        self._adapter_name: Optional[str] = None

    def train(
        self,
        train_manifest: str,
        val_manifest: str,
        experiment_name: Optional[str] = None,
        run_name: Optional[str] = None,
    ) -> str:
        if self.track_experiment and experiment_name:
            mlflow.set_experiment(experiment_name)

        trainer = pl.Trainer(**self._build_trainer_kwargs())
        model = EncDecRNNTBPEModel.restore_from(
            self.base_checkpoint_path, map_location=self.device
        )
        model.to(self.device)

        self._configure_model(model, train_manifest, val_manifest)
        self._maybe_enable_lora(model)

        run_ctx = (
            mlflow.start_run(run_name=run_name or self._default_run_name())
            if self.track_experiment
            else nullcontext()
        )

        with run_ctx:
            start = datetime.utcnow()
            logger.info("Starting NeMo RNNT fine-tune at %s", start.isoformat())

            if self.track_experiment:
                self._log_params()

            trainer.fit(model)

            metrics = self._extract_metrics(trainer)
            if self.track_experiment and metrics:
                mlflow.log_metrics(metrics)

            artifact_path = self.output_dir / f"{self.model_name}-finetuned.nemo"
            model.save_to(str(artifact_path))
            logger.info("Saved fine-tuned NeMo bundle to %s", artifact_path)

            if self.track_experiment:
                mlflow.log_artifact(str(artifact_path), artifact_path="model")

            if (
                self.apply_lora
                and self._adapter_name
                and hasattr(model, "save_adapters")
            ):
                adapters_dir = self.output_dir / "adapters"
                adapters_dir.mkdir(exist_ok=True)
                adapter_path = adapters_dir / f"{self._adapter_name}.nemo"
                try:
                    model.save_adapters(str(adapter_path), [self._adapter_name])
                except TypeError:
                    model.save_adapters(str(adapter_path))
                if self.track_experiment:
                    mlflow.log_artifact(str(adapter_path), artifact_path="adapters")
                logger.info("Saved LoRA adapters to %s", adapter_path)

            end = datetime.utcnow()
            logger.info(
                "Finished fine-tune at %s (duration %s)", end.isoformat(), end - start
            )

        torch.cuda.empty_cache()
        return str(artifact_path)

    def _log_params(self) -> None:
        self.log_params_from_dict(asdict(self.trainer_config), parent_key="trainer")
        self.log_params_from_dict(asdict(self.data_config), parent_key="data")
        self.log_params_from_dict(asdict(self.optim_config), parent_key="optim")
        if self.apply_lora:
            self.log_params_from_dict(asdict(self.lora_config), parent_key="lora")

    def _configure_model(
        self,
        model: EncDecRNNTBPEModel,
        train_manifest: str,
        val_manifest: str,
    ) -> None:
        cfg = model.cfg

        train_cfg = cfg.train_ds
        train_cfg.manifest_filepath = train_manifest
        train_cfg.sample_rate = self.data_config.sample_rate
        train_cfg.shuffle = True
        train_cfg.is_tarred = False
        train_cfg.tarred_audio_filepaths = None
        train_cfg.use_lhotse = False
        train_cfg.input_cfg = None
        if hasattr(train_cfg, "dataloader_params"):
            train_cfg.dataloader_params.batch_size = self.data_config.train_batch_size
            train_cfg.dataloader_params.num_workers = self.data_config.num_workers
            train_cfg.dataloader_params.pin_memory = self.data_config.pin_memory
        else:
            train_cfg.batch_size = self.data_config.train_batch_size
            train_cfg.num_workers = self.data_config.num_workers
            train_cfg.pin_memory = self.data_config.pin_memory
        if self.data_config.max_duration is not None:
            train_cfg.max_duration = self.data_config.max_duration
        if self.data_config.min_duration is not None:
            train_cfg.min_duration = self.data_config.min_duration
        if self.data_config.augmentor is not None:
            train_cfg.augmentor = OmegaConf.create(self.data_config.augmentor)

        model.setup_training_data(train_cfg)

        val_cfg = (
            cfg.validation_ds[0]
            if isinstance(cfg.validation_ds, (list, tuple))
            else cfg.validation_ds
        )
        val_cfg.manifest_filepath = val_manifest
        val_cfg.sample_rate = self.data_config.sample_rate
        val_cfg.shuffle = False
        val_cfg.is_tarred = False
        val_cfg.tarred_audio_filepaths = None
        val_cfg.use_lhotse = False
        val_cfg.input_cfg = None
        if hasattr(val_cfg, "dataloader_params"):
            val_cfg.dataloader_params.batch_size = self.data_config.val_batch_size
            val_cfg.dataloader_params.num_workers = self.data_config.num_workers
            val_cfg.dataloader_params.pin_memory = self.data_config.pin_memory
        else:
            val_cfg.batch_size = self.data_config.val_batch_size
            val_cfg.num_workers = self.data_config.num_workers
            val_cfg.pin_memory = self.data_config.pin_memory

        logger.debug("Setting up validation data with configured parameters")
        model.setup_validation_data(val_cfg)

    def _maybe_enable_lora(self, model: EncDecRNNTBPEModel) -> None:
        if not self.apply_lora:
            return
        if NemoLoraConfig is None or not hasattr(model, "enable_lora"):
            logger.warning(
                "LoRA support is unavailable in this NeMo build; continuing without adapters."
            )
            self.apply_lora = False
            return

        lora_kwargs = dict(
            r=self.lora_config.r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
        )
        if self.lora_config.target_modules:
            lora_kwargs["target_modules"] = list(self.lora_config.target_modules)
        if self.lora_config.use_dora:
            lora_kwargs["use_dora"] = True

        nemo_lora_cfg = NemoLoraConfig(**lora_kwargs)
        try:
            model.enable_lora(
                config=nemo_lora_cfg, adapter_name=self.lora_config.adapter_name
            )
        except TypeError:
            model.enable_lora(nemo_lora_cfg)
        self._adapter_name = self.lora_config.adapter_name
        if hasattr(model, "set_enabled_adapters"):
            model.set_enabled_adapters([self._adapter_name])
        logger.info("Enabled LoRA adapters: %s", lora_kwargs)

    def _build_trainer_kwargs(self) -> Dict[str, Any]:
        accelerator = self.trainer_config.accelerator or (
            "gpu" if torch.cuda.is_available() else "cpu"
        )
        devices = self.trainer_config.devices or (
            torch.cuda.device_count() if accelerator == "gpu" else 1
        )
        kwargs: Dict[str, Any] = {
            "accelerator": accelerator,
            "devices": devices,
            "max_epochs": self.trainer_config.max_epochs,
            "accumulate_grad_batches": self.trainer_config.accumulate_grad_batches,
            "gradient_clip_val": self.trainer_config.gradient_clip_val,
            "precision": self.trainer_config.precision,
            "log_every_n_steps": self.trainer_config.log_every_n_steps,
            "enable_checkpointing": self.trainer_config.enable_checkpointing,
            "deterministic": self.trainer_config.deterministic,
            "default_root_dir": str(self.output_dir),
        }
        if self.trainer_config.strategy:
            kwargs["strategy"] = self.trainer_config.strategy
        if self.trainer_config.limit_train_batches is not None:
            kwargs["limit_train_batches"] = self.trainer_config.limit_train_batches
        if self.trainer_config.limit_val_batches is not None:
            kwargs["limit_val_batches"] = self.trainer_config.limit_val_batches
        return kwargs

    @staticmethod
    def _extract_metrics(trainer: pl.Trainer) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for key, value in trainer.callback_metrics.items():
            if value is None:
                continue
            if isinstance(value, (int, float)):
                metrics[key] = float(value)
            elif hasattr(value, "item"):
                try:
                    metrics[key] = float(value.item())
                except (TypeError, ValueError):
                    continue
        return metrics

    @staticmethod
    def log_params_from_dict(config: Dict[str, Any], parent_key: str = "") -> None:
        if not mlflow.active_run():
            return
        max_length = 199
        for key, value in config.items():
            if isinstance(value, dict):
                continue
            full_key = f"{parent_key}.{key}" if parent_key else key
            if isinstance(value, list):
                mlflow.log_param(full_key, ",".join(map(str, value))[:max_length])
            else:
                mlflow.log_param(full_key, str(value)[:max_length])

    def _default_run_name(self) -> str:
        return (
            f"{self.model_name}-finetune-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"
        )


def train_nemo_from_datasets(
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    base_checkpoint_path: str,
    output_dir: str,
    audio_column: str,
    text_column: str,
    trainer_config: RNNTTrainerConfig,
    data_config: RNNTDataConfig,
    optim_config: RNNTOptimConfig,
    lora_config: Optional[RNNTLoraConfig] = None,
    apply_lora: bool = True,
    manifest_dir: Optional[str] = None,
    validation_split: float = 0.02,
    experiment_name: Optional[str] = None,
    run_name: Optional[str] = None,
    track_experiment: bool = True,
) -> str:
    """Convenience wrapper to fine-tune NeMo RNNT models from Hugging Face datasets."""
    if val_dataset is None:
        if not 0 < validation_split < 1:
            raise ValueError(
                "validation_split must be between 0 and 1 when no validation dataset is provided."
            )
        split = train_dataset.train_test_split(test_size=validation_split, seed=42)
        train_dataset, val_dataset = split["train"], split["test"]

    manifest_root = Path(manifest_dir or Path(output_dir) / "manifests")
    manifest_root.mkdir(parents=True, exist_ok=True)

    train_manifest = manifest_root / "train_manifest.json"
    val_manifest = manifest_root / "val_manifest.json"

    train_manifest = create_manifest_from_dataset(
        train_dataset,
        str(train_manifest),
        audio_column,
        text_column,
        data_config.sample_rate,
    )
    val_manifest = create_manifest_from_dataset(
        val_dataset,
        str(val_manifest),
        audio_column,
        text_column,
        data_config.sample_rate,
    )

    trainer = NemoRNNTTrainer(
        base_checkpoint_path=base_checkpoint_path,
        output_dir=output_dir,
        trainer_config=trainer_config,
        data_config=data_config,
        optim_config=optim_config,
        apply_lora=apply_lora,
        lora_config=lora_config,
        track_experiment=track_experiment,
    )

    return trainer.train(
        train_manifest=str(train_manifest),
        val_manifest=str(val_manifest),
        experiment_name=experiment_name,
        run_name=run_name,
    )
