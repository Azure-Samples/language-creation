from typing import Any, Dict

import yaml
from pydantic import Field
from pydantic.dataclasses import dataclass


@dataclass
class RootConfig:
    """Base class for managing configurations."""

    @classmethod
    def load_from_yaml(cls, filepath: str):
        """Load configuration from a YAML file."""
        with open(filepath, "r") as yaml_file:
            yaml_data = yaml.safe_load(yaml_file)

        return cls(**yaml_data)

    @classmethod
    def to_dict(self) -> Dict[str, Any]:
        """Convert the TrainingArgsConfig to a dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }


@dataclass
class ModelingConfig(RootConfig):
    """Configuration for the Modeling Process."""

    model_name: str = ""
    evaluation_metric: str = ""
    track_experiment: bool = False
    experiment_name: str = ""
    run_name: str = ""
    task: str = "transcribe"


@dataclass
class DeploymentConfig(ModelingConfig):
    metric_order: str = ""
    mode: str = "last"
    environment: str = "sandbox"


@dataclass
class DeepSpeedConfig(RootConfig):
    fp16: Dict[str, Any] = Field(
        default_factory=lambda: {
            "enabled": "auto",
            "loss_scale": 0,
            "loss_scale_window": 1000,
            "initial_scale_power": 16,
            "hysteresis": 2,
            "min_loss_scale": 1,
        }
    )

    optimizer: Dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "betas": "auto",
                "eps": "auto",
                "weight_decay": "auto",
            },
        }
    )

    scheduler: Dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": "auto",
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto",
            },
        }
    )

    zero_optimization: Dict[str, Any] = Field(
        default_factory=lambda: {
            "stage": 2,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "contiguous_gradients": True,
        }
    )

    # gradient_accumulation_steps: str = "auto"
    gradient_clipping: str = "auto"
    steps_per_print: int = 1000
    train_batch_size: int = 1
    # train_micro_batch_size_per_gpu: str = "auto"
    wall_clock_breakdown: bool = False


@dataclass
class TrainingArgsConfig(RootConfig):
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    per_device_eval_batch_size: int = 4
    eval_accumulation_steps: int = -1
    gradient_checkpointing: bool = True
    warmmup_ratio: float = 0.1
    optim: str = "adamw_bnb_8bit"
    fp16: bool = True
    learning_rate: float = 5e-6
    lr_scheduler_type: str = "linear"
    # Remove max_steps so that the number of steps is calculated based on epochs and dataset length.
    max_steps: int = -1  # Total training steps. Overrides epochs if positive.
    logging_steps: int = 10
    warmup_steps: int = 50
    ddp_find_unused_parameters: bool = False
    eval_strategy: str = "epoch"  # Calculate metrics per epoch.
    save_strategy: str = "epoch"
    logging_strategy: str = "epoch"  # Log training stats per steps.
    load_best_model_at_end: bool = (
        True  # Requires saving steps to be a round multiple of evaluation steps.
    )
    num_train_epochs: int = 500
    predict_with_generate: bool = True
    greater_is_better = False

    # deepspeed: DeepSpeedConfig = DeepSpeedConfig()


@dataclass
class ModelLoraConfig:
    task_type: str = "CAUSAL_LM"
    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    target_modules: list = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
        ]
    )
    bias: str = "none"
