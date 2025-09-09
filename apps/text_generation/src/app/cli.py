"""Thin CLI wrapper (initial scaffolding)."""
from __future__ import annotations
import argparse
from pipelines.indexer.runner import run_indexer  # type: ignore


def main():  # pragma: no cover - will be covered by future integration test
    parser = argparse.ArgumentParser("text-generation app")
    parser.add_argument("command", choices=["index"], help="Command to run")
    parser.add_argument("--pdf", action="append", dest="pdfs", help="PDF path(s)")
    args = parser.parse_args()

    if args.command == "index":
        result = run_indexer(pdf_paths=args.pdfs or [])
        print(f"Indexed docs={result.documents_indexed} chunks={result.chunks_indexed}")


if __name__ == "__main__":  # pragma: no cover
    main()
