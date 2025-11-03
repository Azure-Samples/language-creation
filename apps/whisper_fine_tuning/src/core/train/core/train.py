import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import logging
from dataclasses import asdict
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import evaluate
import mlflow
import torch
import transformers
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from apps.whisper_fine_tuning.src.core.train.core.config import ModelLoraConfig, TrainingArgsConfig

log_file = "training_console.log"
# Redirect stdout and stderr
sys.stdout = open(log_file, "w")
sys.stderr = sys.stdout

# Set up logging to file as well as console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.__stdout__),  # still print to console
    ],
)

logger = logging.getLogger(__name__)


class Trainer:
    def __init__(
        self,
        model_name: str,
        model: transformers.PreTrainedModel,
        tokenizer: transformers.PreTrainedTokenizer,
        processor,  # external processor containing feature extraction logic
        output_dir: str,
        # signature: str,
        prompt_template: str,
        apply_lora: bool = True,
        config: Optional[TrainingArgsConfig] = None,
        lora_config: Optional[ModelLoraConfig] = None,
        use_conda_yaml: bool = False,
    ):
        torch.cuda.empty_cache()
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        self._model_name = model_name
        self.model_original = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.output_dir = output_dir
        # self.signature = signature
        self.prompt_template = prompt_template
        self.apply_lora = apply_lora
        self.config = config.__dict__ if config else {}
        self.lora_config = lora_config.__dict__ if lora_config else {}
        self._use_conda_yaml = use_conda_yaml

    def compute_metrics(
        self,
        pred,
        do_normalize_eval: bool = False,
        normalizer: Optional[Callable] = None,
    ) -> Dict:
        """Compute evaluation metrics (WER)."""
        metric = evaluate.load("wer")

        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # Replace -100 with pad_token_id
        label_ids[label_ids == -100] = self.tokenizer.pad_token_id

        pred_str = self.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = self.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        if do_normalize_eval and normalizer:
            pred_str = [normalizer(s) for s in pred_str]
            label_str = [normalizer(s) for s in label_str]

        wer = 100 * metric.compute(predictions=pred_str, references=label_str)
        return {"wer": wer}

    def train_model(
        self,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        data_collator: DataCollatorForSeq2Seq,
    ) -> None:
        """
        Train the model using the given train and eval datasets.
        """

        # Prepare model for training with PEFT
        model = prepare_model_for_kbit_training(self.model_original)

        # Apply LoRA modifications if enabled
        if self.apply_lora:
            lora_cfg = LoraConfig(
                r=self.lora_config.get("r", 64),
                lora_alpha=self.lora_config.get("lora_alpha", 128),
                target_modules=self.lora_config.get(
                    "target_modules",
                    ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
                ),
                lora_dropout=self.lora_config.get("lora_dropout", 0.05),
                bias=self.lora_config.get("bias", "none"),
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

        # Set up training arguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=self.config.get("output_dir", self.output_dir),
            per_device_train_batch_size=self.config.get(
                "per_device_train_batch_size", 8
            ),
            gradient_accumulation_steps=self.config.get(
                "gradient_accumulation_steps", 1
            ),
            learning_rate=self.config.get("learning_rate", 1.75e-5),
            warmup_steps=self.config.get("warmup_steps", 50),
            num_train_epochs=self.config.get("num_train_epochs", 3),
            fp16=self.config.get("fp16", True),
            per_device_eval_batch_size=self.config.get("per_device_eval_batch_size", 8),
            generation_max_length=self.config.get("generation_max_length", 128),
            logging_strategy="epoch",
            logging_steps=self.config.get("logging_steps", 25),
            remove_unused_columns=False,
            label_names=["labels"],
            report_to="none",
            max_steps=self.config.get("max_steps", -1),
        )

        logger.info("training started")

        trainer = Seq2SeqTrainer(
            args=training_args,
            model=model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.processor.feature_extractor,
            compute_metrics=self.compute_metrics,
        )

        num_epochs = training_args.num_train_epochs
        batch_size = training_args.per_device_train_batch_size
        grad_accum = training_args.gradient_accumulation_steps

        steps_per_epoch = (len(train_dataset) + (batch_size * grad_accum) - 1) // (
            batch_size * grad_accum
        )
        total_steps = num_epochs * steps_per_epoch

        logger.info(
            f"training will run for {num_epochs} epochs and approximately {total_steps} total training steps (around {steps_per_epoch} steps per epoch)."
        )

        mlflow.start_run()
        start_time = datetime.now()
        logger.info(f"training started at {start_time}")
        logger.info(f"run id: {mlflow.active_run().info.run_id}")

        trainer_stats = trainer.train()

        end_time = datetime.now()
        logger.info(f"training finished at {end_time}")
        logger.info(f"total training time: {end_time - start_time}")

        self.log_params_from_dict(self.config)
        self.log_params_from_dict(asdict(lora_cfg))

        metrics = trainer_stats.metrics
        mlflow.log_metrics(metrics)

        logger.info("saving the fine-tuned model locally...")
        model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        self.processor.save_pretrained(self.output_dir)
        logger.info(
            f"model, tokenizer, and processor successfully saved to {self.output_dir}."
        )

        if self.apply_lora:
            # Define the directory to save artifacts
            adaptor_dir = "/tmp/model-output-peft"
            os.makedirs(adaptor_dir, exist_ok=True)

            trainer.save_model(adaptor_dir)

            # Adaptor directory on your local filesystem
            merged_model = PeftModel.from_pretrained(self.model_original, adaptor_dir)
            merged_model = merged_model.merge_and_unload()

            logger.info(self.model_original)
            logger.info(merged_model)

            if self._use_conda_yaml:
                mlflow.transformers.log_model(
                    transformers_model={
                        "model": merged_model,
                        "tokenizer": self.tokenizer,
                        "feature_extractor": self.processor.feature_extractor,
                    },
                    # signature=self.signature,
                    artifact_path="model",
                    conda_env="conda.yaml",
                )
            else:
                mlflow.transformers.log_model(
                    transformers_model={
                        "model": merged_model,
                        "tokenizer": self.tokenizer,
                        "feature_extractor": self.processor.feature_extractor,
                    },
                    artifact_path="model",
                )

            # Saving the adapter
            mlflow.transformers.log_model(
                transformers_model={
                    "model": trainer.model,
                    "tokenizer": self.tokenizer,
                    "feature_extractor": self.processor.feature_extractor,
                },
                artifact_path="adapter_peft",
            )

        else:
            mlflow.transformers.log_model(
                transformers_model={
                    "model": trainer.model,
                    "tokenizer": self.tokenizer,
                },
                artifact_path="model",
            )

        mlflow.log_artifact(log_file)

        mlflow.end_run()

    def log_params_from_dict(
        self, config: Dict[str, Any], parent_key: str = ""
    ) -> None:
        """
        Given a dictionary of parameters, logs non-dictionary values to MLflow.
        Ignores nested dictionaries.

        Args:
            config (Dict[str, any]): The dictionary of parameters to log.
            parent_key (str): Used to prefix keys (for nested logging).
        """
        max_length = 199  # max length of a parameter value to log
        for key, value in config.items():
            if isinstance(value, dict):
                continue
            elif isinstance(value, list):
                full_key = f"{parent_key}.{key}" if parent_key else key
                value = (
                    value if len(str(value)) < max_length else str(value)[:max_length]
                )
                mlflow.log_param(full_key, ",".join(map(str, value)))
            else:
                full_key = f"{parent_key}.{key}" if parent_key else key
                value = (
                    value if len(str(value)) < max_length else str(value)[:max_length]
                )
                mlflow.log_param(full_key, value)
