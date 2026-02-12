"""Utilities to build chat fine-tuning datasets from static translation prompts."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from src.pipelines.translate.runner import TRANSLATIONS_OUTPUT_DIR, _load_translation_prompts


@dataclass(frozen=True)
class LanguageSpec:
    canonical: str
    display_name: str
    target_key: str


LANGUAGE_SPECS: Dict[str, LanguageSpec] = {
    "matis": LanguageSpec(canonical="matis", display_name="Matis", target_key="matis"),
    "matses": LanguageSpec(
        canonical="matses", display_name="Matses", target_key="matses"
    ),
}


ALIAS_TO_LANGUAGE: Dict[str, str] = {
    "matis": "matis",
    "mtq": "matis",
    "matses": "matses",
    "mtr": "matses",
}


def _resolve_language_spec(language: str) -> LanguageSpec:
    token = (language or "").strip().lower()
    canonical = ALIAS_TO_LANGUAGE.get(token)
    if not canonical:
        raise ValueError("Supported languages are 'matis' (mtq) and 'matses' (mtr).")
    return LANGUAGE_SPECS[canonical]


def _render_system_prompt(
    base: Template, spec: LanguageSpec, knowledge_block: str
) -> str:
    rendered = base.safe_substitute(language=spec.display_name)
    rendered = rendered.replace("{{lingua}}", spec.display_name)
    appendix = knowledge_block.strip()
    if appendix:
        return f"{rendered.rstrip()}\n\n{appendix}\n"
    return rendered


def _parse_pairs(payload: str, target_key: str) -> List[Tuple[str, str]]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive guard
        raise ValueError("Prompt payload is not valid JSON.") from exc

    pairs: List[Tuple[str, str]] = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        portuguese = str(item.get("portugues", "")).strip()
        target = str(item.get(target_key, "")).strip()
        if portuguese and target:
            pairs.append((portuguese, target))
    return pairs


def _build_examples(
    system_prompt: str, pairs: Sequence[Tuple[str, str]]
) -> Iterable[Dict[str, Any]]:
    system_content = _normalize_text(system_prompt)
    for portuguese, indigenous in pairs:
        portuguese_clean = _normalize_text(portuguese)
        indigenous_clean = _normalize_text(indigenous)
        yield {
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": portuguese_clean},
                {"role": "assistant", "content": indigenous_clean},
            ]
        }
        yield {
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": indigenous_clean},
                {"role": "assistant", "content": portuguese_clean},
            ]
        }


def _normalize_text(value: str) -> str:
    text = (value or "").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def create_fine_tuning_dataset(language: str, output_path: Path | None = None) -> Path:
    spec = _resolve_language_spec(language)
    base_prompt, prompt_matses, prompt_matis = _load_translation_prompts()
    knowledge_raw = prompt_matis if spec.canonical == "matis" else prompt_matses
    system_prompt = _render_system_prompt(base_prompt, spec, knowledge_raw)
    pairs = _parse_pairs(knowledge_raw, spec.target_key)
    if not pairs:
        raise ValueError(f"No translation pairs available for {spec.display_name}.")

    rows = list(_build_examples(system_prompt, pairs))
    if not rows:
        raise ValueError("No dataset rows were generated.")

    destination = output_path or TRANSLATIONS_OUTPUT_DIR / f"ft_{spec.canonical}.jsonl"
    destination = destination if isinstance(destination, Path) else Path(destination)
    _write_jsonl(destination, rows)
    return destination


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a chat fine-tuning dataset for Matis or Matses translations.",
    )
    parser.add_argument(
        "language",
        help="Target language identifier (matis/mtq or matses/mtr).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Path to the output .jsonl file (defaults to the pipeline artifacts directory).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Path:
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    try:
        output = create_fine_tuning_dataset(args.language, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    return output


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    path = main()
    print(f"Dataset written to {path}")
