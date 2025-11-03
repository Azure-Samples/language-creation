"""Manual driver for the two-stage indexing pipeline."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Iterable

from dotenv import find_dotenv, load_dotenv

from src.config.settings import AppSettings, load_settings  # type: ignore
from src.ingest_data.indexer import run_two_stage_indexer
from src.ingest_data.vector_indexer import SearchIndexService

load_dotenv(find_dotenv())

INGEST_DIR = Path(__file__).parent.parent.parent / ".data"


def _collect_pdf_paths(limit: int | None, language: str) -> Iterable[str]:
    normalized = language.lower()
    files = sorted(p for p in INGEST_DIR.glob("*.pdf") if normalized in p.name.lower())
    if limit is not None:
        if limit <= 0:
            return []
        files = files[:limit]
    return [str(path.resolve()) for path in files]


def _validate_env(settings: AppSettings) -> list[str]:
    missing: list[str] = []
    if not settings.azure_foundry_key:
        missing.append("AZURE_FOUNDRY_KEY")
    if not settings.foundry.foundry_endpoint and not settings.foundry.openai_endpoint:
        missing.append("AZURE_FOUNDRY_URL/AZURE_OPENAI_ENDPOINT")
    if not settings.search.endpoint:
        missing.append("AZURE_SEARCH_ENDPOINT")
    if not settings.foundry.chat_model:
        missing.append("AZURE_OPENAI_CHAT_MODEL")
    return missing


async def run(language: str, limit: int | None) -> None:
    settings = load_settings()
    missing = _validate_env(settings)
    if missing:
        print(f"[ERROR] Missing required environment variables: {', '.join(missing)}")
        return

    paths = list(_collect_pdf_paths(limit=limit, language=language))
    if not paths:
        print("[WARN] No PDFs discovered for indexing.")
        return

    # Ensure the Azure AI Search index exists before processing to avoid runtime 404s.
    SearchIndexService(settings).create_or_update_index()

    print(f"[INFO] Indexing {len(paths)} PDFs...")
    chunks = await asyncio.to_thread(
        run_two_stage_indexer,
        settings,
        paths,
        language=language,
    )  # type: ignore[arg-type]
    print(f"[INFO] Generated {len(chunks)} aggregated chunks.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the two-stage indexer over sample PDFs."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of files (debug)."
    )
    parser.add_argument(
        "--language", default="matis", help="Filter PDFs by language token in filename."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run(language=args.language, limit=args.limit))
    except KeyboardInterrupt:  # pragma: no cover
        print("\n[INFO] Interrupted by user.")


if __name__ == "__main__":
    main()
