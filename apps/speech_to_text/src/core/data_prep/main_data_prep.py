import argparse
import logging
from pathlib import Path

from datasets import Audio, Dataset, Value

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Preliminary data preparation script before Whisper Fine-tuning."
    )
    parser.add_argument(
        "--source_data_dir",
        type=str,
        required=True,
        help="Path to the directory containing the audio_paths and text files.",
    )
    parser.add_argument(
        "--output_data_dir",
        type=str,
        required=False,
        default="op_data_dir",
        help="Output data directory path.",
    )
    parser.add_argument(
        "--domain",
        type=str,
        required=False,
        default="all",
        choices=["train", "test", "evaluation", "all"],
        help="Specify which domain to process (train, test, evaluation, all). Default is all.",
    )

    args = parser.parse_args()

    src_dir = Path(args.source_data_dir).resolve()

    repo_root = None
    for candidate in [src_dir] + list(src_dir.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / ".git").exists():
            repo_root = candidate
            break
    if repo_root is None:
        repo_root = src_dir

    audio_paths_file = src_dir / "audio_paths"
    text_file = src_dir / "text"

    if not audio_paths_file.exists() or not text_file.exists():
        logger.error(
            "Missing input files: ensure 'audio_paths' and 'text' exist in %s", src_dir
        )
        return

    with open(audio_paths_file, "r", encoding="utf-8") as scp_file:
        scp_lines = [line.strip() for line in scp_file if line.strip()]

    with open(text_file, "r", encoding="utf-8") as txt_file:
        txt_lines = [line.strip() for line in txt_file if line.strip()]

    logger.info(
        "Total audio_paths lines: %d, total text lines: %d",
        len(scp_lines),
        len(txt_lines),
    )

    scp_entries = []
    for line in scp_lines:
        tokens = line.split()
        if len(tokens) < 2:
            logger.warning("Skipping malformed audio_paths line: %s", line)
            continue
        audio_id = tokens[0]
        path = tokens[1]
        scp_entries.append((audio_id, path))

    domain = args.domain.lower()
    if domain != "all":
        domain_folder = f"{domain}_data"
        scp_entries = [(aid, p) for (aid, p) in scp_entries if domain_folder in p]
        logger.info(
            "After domain filter '%s': audio entries = %d", domain, len(scp_entries)
        )
        if not scp_entries:
            logger.error("No audio entries found for domain: %s", domain)
            return

    scp_map = {}
    for aid, path in scp_entries:
        if aid not in scp_map:
            scp_map[aid] = path

    raw_audio_paths = []
    sentences = []
    skipped_txt = 0
    for line in txt_lines:
        tokens = line.split()
        if not tokens:
            continue
        audio_id = tokens[0]
        sentence = " ".join(tokens[1:]).strip()
        if audio_id in scp_map:
            raw_audio_paths.append(scp_map[audio_id])
            sentences.append(sentence)
        else:
            skipped_txt += 1

    logger.info(
        "Matched transcript entries: %d; skipped (no audio): %d",
        len(sentences),
        skipped_txt,
    )

    if not raw_audio_paths:
        logger.error(
            "No matching audio+text pairs found. Check that audio IDs in 'text' match those in 'audio_paths' and domain selection."
        )
        return

    resolved_audio_paths = []
    for raw_path in raw_audio_paths:
        candidates = []

        candidate = Path(raw_path).expanduser()
        candidates.append(candidate)

        if not candidate.is_absolute():
            candidates.append((src_dir / raw_path).expanduser())
            candidates.append((repo_root / raw_path).expanduser())

        resolved = None
        for cand in candidates:
            cand_resolved = cand.resolve()
            if cand_resolved.exists():
                resolved = cand_resolved
                break

        if resolved is None:
            logger.error("Could not resolve audio file: %s", raw_path)
            return

        resolved_audio_paths.append(str(resolved))

    audio_dataset = Dataset.from_dict(
        {
            "audio": resolved_audio_paths,
            "audio_path": resolved_audio_paths,
            "sentence": sentences,
        }
    )
    audio_dataset = audio_dataset.cast_column(
        "audio", Audio(sampling_rate=16_000, decode=False)
    )
    audio_dataset = audio_dataset.cast_column("audio_path", Value("string"))
    audio_dataset = audio_dataset.cast_column("sentence", Value("string"))
    audio_dataset.save_to_disk(args.output_data_dir)
    logger.info("Data preparation done. Saved to %s", args.output_data_dir)

    sample = audio_dataset.select(range(min(5, len(audio_dataset))))
    logger.info("Sample data:\n%s", sample)
    first_row = audio_dataset[0]
    logger.info("First row data:\n%s", first_row)
    logger.info("Printing all sentences in the dataset:")
    for sentence in audio_dataset["sentence"]:
        logger.info(sentence)


if __name__ == "__main__":
    main()
