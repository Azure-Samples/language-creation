from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
from datasets import Audio, DatasetDict, concatenate_datasets, load_from_disk
from transformers.models.whisper.english_normalizer import BasicTextNormalizer


class DataPreparer:
    """
    A class that encapsulates dataset loading, preparation, and filtering.
    """

    def __init__(
        self,
        args,
        processor,
        normalizer: BasicTextNormalizer,
        do_lower_case: bool = False,
        do_remove_punctuation: bool = False,
    ):
        self.args = args
        self.processor = processor
        self.normalizer = normalizer
        self.do_lower_case = do_lower_case
        self.do_remove_punctuation = do_remove_punctuation
        self.max_label_length = 100  # will be set later from model config if necessary
        self.min_input_length = 0.0
        self.max_input_length = 30.0

    def set_max_label_length(self, max_length: int):
        """Set maximum label length from model configuration."""
        self.max_label_length = max_length

    def load_custom_dataset(self, split: str) -> Any:
        """Load and prepare a concatenated dataset from disk for a given split."""
        datasets = []
        if split == "train":
            for dset in self.args.train_datasets:
                datasets.append(load_from_disk(dset))
        elif split == "eval":
            for dset in self.args.eval_datasets:
                datasets.append(load_from_disk(dset))
        elif split == "test":
            for dset in self.args.test_datasets:
                datasets.append(load_from_disk(dset))
        else:
            raise ValueError("Split must be either 'train' or 'eval'.")
        ds = concatenate_datasets(datasets)
        return ds.shuffle(seed=22)

    def prepare_dataset(self, batch: Dict) -> Dict:
        """
        Process a single example: resample audio, extract features, normalize
        transcription text, and encode the transcription.
        """
        audio = batch["audio"]
        # Extract log-Mel input features from audio array
        batch["input_features"] = self.processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        batch["input_length"] = len(audio["array"]) / audio["sampling_rate"]

        transcription = batch["sentence"]
        if self.do_lower_case:
            transcription = transcription.lower()
        if self.do_remove_punctuation:
            transcription = self.normalizer(transcription).strip()

        batch["labels"] = self.processor.tokenizer(transcription).input_ids
        return batch

    def is_in_length_range(self, length, labels):
        return (
            self.min_input_length < length < self.max_input_length
            and 0 < len(labels) < self.max_label_length
        )

    def prepare(self) -> DatasetDict:
        """Load, cast, process and filter datasets."""
        dataset = DatasetDict()
        dataset["train"] = self.load_custom_dataset("train")
        dataset["eval"] = self.load_custom_dataset("eval")
        dataset["test"] = self.load_custom_dataset("test")

        print("Dataset loaded so far:")
        print(dataset)

        dataset = dataset.cast_column(
            "audio", Audio(sampling_rate=self.args.sampling_rate)
        )
        dataset = dataset.map(self.prepare_dataset, num_proc=self.args.num_proc)
        dataset = dataset.filter(
            self.is_in_length_range,
            input_columns=["input_length", "labels"],
            num_proc=self.args.num_proc,
        )
        return dataset


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths and need different padding methods
        # first treat the audio inputs by simply returning torch tensors
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # get the tokenized label sequences
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        # pad the labels to max length
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch
