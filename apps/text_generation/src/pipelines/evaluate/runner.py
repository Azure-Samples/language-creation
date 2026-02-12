"""Evaluation scoring placeholder.

Future: implement rule checks -> score (0-100) -> suggestions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class ScoreResult:
    score: int
    notes: List[str]


def run_evaluation(transliterations) -> ScoreResult:  # placeholder keeps signature
    _ = transliterations  # avoid unused lint
    return ScoreResult(score=0, notes=["not implemented"])
