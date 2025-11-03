import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import argparse
import logging

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

# Fix the path to point to the repository root where 'src' directory is located
repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, repo_root)

from load_data import DataPreparer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tuning script for Whisper Models of various sizes."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="openai/whisper-small",
        help="Huggingface model name to fine-tune. Eg: openai/whisper-small",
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
        help="Language the model is being adapted to in Camel case.",
    )
    parser.add_argument(
        "--sampling_rate", type=int, default=16000, help="Sampling rate of audios."
    )
    parser.add_argument(
        "--num_proc",
        type=int,
        default=2,
        help="Number of parallel jobs to run. Helps parallelize the dataset prep stage.",
    )
    parser.add_argument(
        "--train_strategy",
        type=str,
        default="steps",
        help="Training strategy. Choose between steps and epoch.",
    )

    parser.add_argument(
        "--resume_from_ckpt",
        type=str,
        default=None,
        help="Path to a trained checkpoint to resume training from.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_model_dir",
        help="Output directory for the checkpoints generated.",
    )
    parser.add_argument(
        "--train_datasets",
        type=str,
        nargs="+",
        required=True,
        help="List of datasets to be used for training.",
    )
    parser.add_argument(
        "--eval_datasets",
        type=str,
        nargs="+",
        required=False,
        help="List of datasets to be used for evaluation.",
    )

    parser.add_argument(
        "--test_datasets",
        type=str,
        nargs="+",
        required=False,
        help="List of datasets to be used for testing.",
    )
    args = parser.parse_args()

    if args.train_strategy not in ["steps", "epoch"]:
        raise ValueError('The train strategy should be either "steps" or "epoch".')

    # Log arguments for transparency
    logger.info("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")
    logger.info("ARGUMENTS OF INTEREST:")
    logger.info(vars(args))
    logger.info("\n\n+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n\n")

    gradient_checkpointing = True
    freeze_feature_encoder = False
    freeze_encoder = False

    do_lower_case = False
    do_remove_punctuation = False
    normalizer = BasicTextNormalizer()

    gpu_available = torch.cuda.is_available()
    torch.cuda.device(0)
    logger.info(f"CUDA Available: {gpu_available}")
    if gpu_available:
        logger.info(f"CUDA Version: {torch.version.cuda}")
        logger.info(f"Number of CUDA Devices: {torch.cuda.device_count()}")
        current_device = torch.cuda.current_device()
        logger.info(f"Current CUDA Device: {current_device}")
        logger.info(f"CUDA Device Name: {torch.cuda.get_device_name(current_device)}")
    else:
        logger.error("CUDA is not available. Please check your GPU configuration.")

    # Load models and processors.
    processor = WhisperProcessor.from_pretrained(args.model_name, task="transcribe")

    logger.info("LOADING MODEL...")
    model = WhisperForConditionalGeneration.from_pretrained(args.model_name)

    if model.config.decoder_start_token_id is None:
        raise ValueError(
            "Ensure that `config.decoder_start_token_id` is correctly defined"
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

    # Initialize DataPreparer and set max label length from model
    data_prep = DataPreparer(
        args, processor, normalizer, do_lower_case, do_remove_punctuation
    )
    data_prep.set_max_label_length(model.config.max_length)

    logger.info("DATASET PREPARATION IN PROGRESS...")
    raw_dataset = data_prep.prepare()

    save_path = "apps/whisper_fine_tuning/data/silver/dataset"
    raw_dataset.save_to_disk(save_path)
    logger.info(f"Dataset saved locally at {save_path}.")

    logger.info("DATASET PREPARATION COMPLETED")


if __name__ == "__main__":
    main()
