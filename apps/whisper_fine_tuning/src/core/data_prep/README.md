# Create Data Feature

This module provides data preparation functionality for Whisper fine-tuning, converting raw audio files and transcriptions into a format suitable for training, testing, and evaluation.

## Overview

The `data_prep` feature is designed to prepare audio datasets for Whisper model fine-tuning by:
- Processing audio files and their corresponding transcriptions
- Organizing data into training, testing, and evaluation sets
- Converting data into HuggingFace datasets format
- Handling audio resampling to 16kHz (Whisper's expected format)

## Directory Structure

The data preparation entry point remains `src/core/create_data/data_prep.py`. The raw speech corpora now live in `data/raw/audios/<language>`, where each language pack contains the artifacts required by the data preparation script:

```
data/raw/audios/<language>/
├── audio_paths       # File mapping audio IDs to file paths
├── text              # File containing transcriptions
├── train_data/       # Training audio files (.opus format)
├── test_data/        # Testing audio files (.opus format)
└── evaluation_data/  # Evaluation audio files (.opus format)
```

Examples include `data/raw/audios/matis` and `data/raw/audios/mayoruna`.

## File Formats

### audio_paths
Maps audio IDs to their corresponding file paths within the selected language pack:
```
audio1 data/raw/audios/matis/evaluation_data/audio1.opus
audio2 data/raw/audios/matis/evaluation_data/audio2.opus
audio6 data/raw/audios/matis/train_data/audio6.opus
...
```

### text
Contains transcriptions paired with audio IDs:
```
audio1 min cartão bëdambo iquec
audio2 min cpf dada ua
audio6 ada min conta iste bune?
...
```

## Usage

### Data Preparation Pipeline

Run the data preparation pipeline from the project root to create domain-specific datasets. Point `--source_data_dir` to the language pack in `data/raw/audios` that you want to process.

**Training Data:**
```bash
python apps/whisper_fine_tuning/src/core/data_prep/main_data_prep.py \
    --source_data_dir apps/whisper_fine_tuning/data/raw/audios/matis \
    --output_data_dir apps/whisper_fine_tuning/data/raw/samples/training \
    --domain train
```

**Testing Data:**
```bash
python apps/whisper_fine_tuning/src/core/data_prep/main_data_prep.py \
    --source_data_dir apps/whisper_fine_tuning/data/raw/audios/matis \
    --output_data_dir apps/whisper_fine_tuning/data/raw/samples/testing \
    --domain test
```

**Evaluation Data:**
```bash
python apps/whisper_fine_tuning/src/core/data_prep/main_data_prep.py \
    --source_data_dir apps/whisper_fine_tuning/data/raw/audios/matis \
    --output_data_dir apps/whisper_fine_tuning/data/raw/samples/evaluation \
    --domain evaluation
```


### Integration with Training Pipeline

After preparing your datasets, run the complete pipeline locally:

```bash
python apps/whisper_fine_tuning/src/core/data_prep/main_silver_data_prep.py --train_datasets apps/whisper_fine_tuning/data/raw/samples/training --eval_datasets apps/whisper_fine_tuning/data/raw/samples/evaluation --test_datasets apps/whisper_fine_tuning/data/raw/samples/testing
```

This command will use the prepared datasets for the complete Whisper fine-tuning workflow.

### Command Line Arguments

- `--source_data_dir` (required): Path to the directory containing `audio_paths` and `text` files
- `--output_data_dir` (optional): Output directory path (default: "op_data_dir")
- `--domain` (optional): Specify which domain to process - choices: ["train", "test", "evaluation", "all"] (default: "all")

## Data Processing Pipeline

1. **File Validation**: Checks for existence of `audio_paths` and `text` files
2. **Data Loading**: Reads audio paths and transcriptions from input files
3. **Domain Filtering**: Optionally filters data by domain (train/test/evaluation)
4. **Data Matching**: Matches audio files with their transcriptions using audio IDs
5. **Dataset Creation**: Creates HuggingFace dataset with:
   - Audio column: Audio files resampled to 16kHz
   - Sentence column: Corresponding transcriptions
6. **Output**: Saves processed dataset to disk in HuggingFace format

## Data Validation

The script performs several validation steps:
- Ensures input files exist
- Validates audio_paths file format
- Matches audio IDs between `audio_paths` and `text` files
- Reports statistics on matched and skipped entries
- Provides sample output for verification

## Output Format

The processed dataset is saved as a HuggingFace Dataset with:
- **audio**: Audio arrays resampled to 16kHz sampling rate
- **sentence**: String transcriptions

## Example Output

When running the training data preparation:
```bash
$ python src/core/create_data/data_prep.py --source_data_dir data/raw/audios/matis --output_data_dir data/raw/training --domain train
```

Expected output:
```
INFO:__main__:Total audio_paths lines: 57, total text lines: 57
INFO:__main__:After domain filter 'train': audio entries = 49
INFO:__main__:Matched transcript entries: 49; skipped (no audio): 0
INFO:__main__:Data preparation done. Saved to data/raw/training
INFO:__main__:Sample data:
Dataset({
    features: ['audio', 'sentence'],
    num_rows: 5
})
```

**Current Dataset Statistics:**
- **Training**: 49 audio files (audio1-audio30, audio32-audio55)
- **Testing**: 3 audio files (audio31, audio42, audio57)
- **Evaluation**: 5 audio files (audio1-audio5)
- **Total**: 57 audio files

## Audio Format Support

- Supports `.opus` audio files
- Automatically resamples audio to 16kHz for Whisper compatibility
- Preserves audio quality during processing

## Error Handling

The script handles common issues gracefully:
- Missing input files
- Malformed lines in `audio_paths`
- Unmatched audio IDs
- Empty datasets after filtering

## Integration with Whisper Fine-tuning

This prepared dataset integrates seamlessly with the Whisper fine-tuning pipeline:

1. **Data Preparation**: Use the commands above to create domain-specific datasets
2. **Pipeline Integration**: The prepared datasets are automatically consumed by `deployment/job_data.py`
3. **Training Flow**: The datasets feed into the training configuration and model fine-tuning process

### Typical Workflow:
```bash
# Step 1: Prepare training data
python src/core/create_data/data_prep.py \
    --source_data_dir data/raw/audios/matis \
    --output_data_dir data/raw/training \
    --domain train

# Step 2: Prepare evaluation data
python src/core/create_data/data_prep.py \
    --source_data_dir data/raw/audios/matis \
    --output_data_dir data/raw/evaluation \
    --domain evaluation

# Step 3: Prepare testing data
python src/core/create_data/data_prep.py \
    --source_data_dir data/raw/audios/matis \
    --output_data_dir data/raw/testing \
    --domain test

# Step 4: Run the complete pipeline
python deployment/training/job_data.py --train_datasets data/raw/training --eval_datasets data/raw/evaluation --test_datasets data/raw/testing
```

## Sample Data

The current dataset contains audio samples in what appears to be a indigenous or regional language, with transcriptions that may be used for:
- Speech recognition model training
- Language preservation efforts
- Multi-lingual ASR development

## Requirements

- Python 3.8+
- HuggingFace `datasets` library
- Audio processing capabilities for `.opus` files

## Troubleshooting

**No matching audio+text pairs found:**
- Verify audio IDs in `text` file match those in `audio_paths`
- Check domain selection matches available data folders

**Missing input files:**
- Ensure both `audio_paths` and `text` files exist in source directory
- Verify file permissions and accessibility

**Audio loading issues:**
- Confirm audio files exist at specified paths
- Check audio file format compatibility
