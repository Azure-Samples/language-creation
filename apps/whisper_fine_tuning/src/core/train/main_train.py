import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import argparse
import logging
from datetime import datetime

import mlflow
import torch
from datasets import load_from_disk
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
)

# Fix the path to point to the repository root where 'src' directory is located
from pathlib import Path

APP_ROOT = (
    Path(__file__).resolve().parents[3]
)  # …/language-creation/apps/whisper_fine_tuning
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
print(sys.path)

from config import ModelLoraConfig, TrainingArgsConfig
from src.core.data_prep.load_data import DataCollatorSpeechSeq2SeqWithPadding
from train import Trainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    print("Starting main training script...")
    parser = argparse.ArgumentParser(
        description="fine-tuning script for whisper models of various sizes."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="openai/whisper-large-v2",
        help="huggingface model name to fine-tune. eg: openai/whisper-small",
    )

    parser.add_argument(
        "--apply_lora",
        type=bool,
        default=True,
    )

    parser.add_argument(
        "--language",
        type=str,
        default="",
        help="language the model is being adapted to in camel case.",
    )
    parser.add_argument(
        "--sampling_rate", type=int, default=16000, help="sampling rate of audios."
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=2,
        help="number of parallel jobs to run. helps parallelize the dataset prep stage.",
    )
    parser.add_argument(
        "--train_strategy",
        type=str,
        default="steps",
        help="training strategy. choose between steps and epoch.",
    )

    parser.add_argument(
        "--resume_from_ckpt",
        type=str,
        default=None,
        help="path to a trained checkpoint to resume training from.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_model_dir",
        help="output directory for the checkpoints generated.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="steps",
        help="list of datasets to be used for training.",
    )

    # Add experiment name argument
    parser.add_argument(
        "--experiment_name",
        type=str,
        default=None,
        help="MLflow experiment name for tracking runs. If not provided, will be auto-generated.",
    )

    args = parser.parse_args()

    if args.train_strategy not in ["steps", "epoch"]:
        raise ValueError('the train strategy should be either "steps" or "epoch".')

    # Generate experiment name if not provided
    if args.experiment_name is None:
        model_short = args.model_name.split("/")[-1]  # e.g., "whisper-large-v2"
        language_short = args.language.lower()
        lora_suffix = "-lora" if args.apply_lora else ""
        timestamp = datetime.now().strftime("%Y%m%d")
        args.experiment_name = (
            f"whisper-{language_short}-{model_short}{lora_suffix}-{timestamp}"
        )

    # Set MLflow experiment
    mlflow.set_experiment(args.experiment_name)
    logger.info(f"Using MLflow experiment: {args.experiment_name}")

    # Log arguments for transparency
    logger.info("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")
    logger.info("arguments of interest:")
    logger.info(vars(args))
    logger.info("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")

    gradient_checkpointing = True
    freeze_feature_encoder = False
    freeze_encoder = False

    gpu_available = torch.cuda.is_available()
    torch.cuda.device(0)
    logger.info(f"cuda available: {gpu_available}")
    if gpu_available:
        logger.info(f"cuda version: {torch.version.cuda}")
        logger.info(f"number of cuda devices: {torch.cuda.device_count()}")
        current_device = torch.cuda.current_device()
        logger.info(f"current cuda device: {current_device}")
        logger.info(f"cuda device name: {torch.cuda.get_device_name(current_device)}")
    else:
        logger.info("cuda is not available. please check your gpu configuration.")

    # Load models and processors.
    tokenizer = WhisperTokenizer.from_pretrained(args.model_name, task="transcribe")
    processor = WhisperProcessor.from_pretrained(args.model_name, task="transcribe")

    logger.info("loading model...")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model_name
    )  # , load_in_8bit=True, device_map="auto")

    if model.config.decoder_start_token_id is None:
        raise ValueError(
            "ensure that `config.decoder_start_token_id` is correctly defined"
        )

    if freeze_feature_encoder:
        model.freeze_feature_encoder()

    if freeze_encoder:
        model.freeze_encoder()
        model.model.encoder.gradient_checkpointing = False

    if gradient_checkpointing:
        model.config.use_cache = False

    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    # Load again the dataset to ensure it's in the correct format
    raw_dataset = load_from_disk(args.dataset)
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # Debug: Log details of the first sample from the training set
    sample = raw_dataset["train"][0]
    logger.info("sample sentence: %s", sample["sentence"])

    # After data_collator is created and dataset is prepared
    training_args_config = TrainingArgsConfig()  # or load from file/args
    lora_config = ModelLoraConfig()  # or load from file/args

    trainer = Trainer(
        model_name=args.model_name,
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        output_dir=args.output_dir,
        prompt_template="",
        apply_lora=args.apply_lora,
        config=training_args_config,
        lora_config=lora_config,
    )

    try:
        trainer.train_model(
            train_dataset=raw_dataset["train"],
            eval_dataset=raw_dataset["eval"] if "eval" in raw_dataset else None,
            data_collator=data_collator,
        )
    except Exception as e:
        logger.error(f"erro durante o treinamento: {e}", exc_info=True)


if __name__ == "__main__":
    main()
