"""Ad-hoc client script to exercise the AgenticIndexer over ingest_data source files.

Usage (PowerShell):
    poetry run python -m ingest_data.run_agent_indexation \
        --objective "Avaliar e indexar os utilitários de chunking" \
        --include-content

Features:
  * Discovers all .py files under this ingest_data package (excluding this client itself and __init__).
  * Optional inclusion of full file contents in the agent prompt (--include-content). When omitted only
    the filenames are referenced (smaller prompt, less context).
  * Graceful handling of missing Azure environment variables (warn & exit).
  * Prints structured response (JSON) or raw text from the agent.

Environment variables required (typical):
  AZURE_FOUNDRY_KEY
  AZURE_FOUNDRY_URL (or AZURE_OPENAI_ENDPOINT)
  AZURE_SEARCH_ENDPOINT
  AZURE_OPENAI_CHAT_MODEL

These are already modelled inside AppSettings / nested settings. Ensure they are exported or present
in a .env file at repo root.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv, find_dotenv

from src.config.settings import load_settings, AppSettings  # type: ignore
from src.ingest_data.indexer import AgenticIndexer  # type: ignore

load_dotenv(find_dotenv())

INGEST_DIR = Path(__file__).parent.parent.parent / '.data'


def _collect_files(include_content: bool, limit: int | None, language: str = 'matis') -> Dict[str, Any]:
    files: Dict[str, Any] = {}
    pdf_files = sorted(p for p in INGEST_DIR.glob('*.pdf') if language in p.name)
    if limit is not None:
        pdf_files = pdf_files[:limit]
    for path in pdf_files:
        files[path.name] = path.read_text(encoding='utf-8') if include_content else str(path.resolve())
    return files


def _validate_env(settings: AppSettings) -> list[str]:
    missing: list[str] = []
    if not settings.azure_foundry_key:
        missing.append('AZURE_FOUNDRY_KEY')
    if not settings.foundry.foundry_endpoint and not settings.foundry.openai_endpoint:
        missing.append('AZURE_FOUNDRY_URL/AZURE_OPENAI_ENDPOINT')
    if not settings.search.endpoint:
        missing.append('AZURE_SEARCH_ENDPOINT')
    if not settings.foundry.chat_model:
        missing.append('AZURE_OPENAI_CHAT_MODEL')
    return missing


async def run(objective: str, include_content: bool, limit: int | None) -> None:
    settings = load_settings()
    missing = _validate_env(settings)
    if missing:
        print(f"[ERROR] Missing required environment variables: {', '.join(missing)}")
        return

    files = _collect_files(include_content=include_content, limit=limit)
    if not files:
        print('[WARN] No .pdf files discovered in ingest_data directory.')
        return

    print(f"[INFO] Collected {len(files)} files for annotation. Sending to agent...")
    indexer = AgenticIndexer(settings)
    results = []
    for file_name, file_path in files.items():
        result = await indexer.annotate(objective=objective, files={file_name: file_path})
        results.append(result)

    if not results:
        print('[INFO] Agent returned no content.')
        return

    for result in results:
        if isinstance(result, dict) and 'raw' not in result:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            if isinstance(result, dict) and 'raw' in result:
                raw = result['raw']
            else:
                raw = str(result)
            print('\n----- AGENT RAW OUTPUT (truncated to 4000 chars) -----')
            print(raw[:4000])
            if len(raw) > 4000:
                print('... [truncated]')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Test agent indexation over ingest_data source files.')
    parser.add_argument('--objective', '-o', default='avaliar e indexar os componentes de ingestão', help='High-level objective for the agent.')
    parser.add_argument('--include-content', action='store_true', help='Include full file contents instead of only filenames in the prompt.')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of files (debug).')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(run(objective=args.objective, include_content=args.include_content, limit=args.limit))
    except KeyboardInterrupt:  # pragma: no cover
        print('\n[INFO] Interrupted by user.')


if __name__ == '__main__':
    main()
