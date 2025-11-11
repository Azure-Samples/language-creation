from __future__ import annotations
import hashlib
import re
from typing import Any

from pydantic import BaseModel, Field

__all__ = [
    "Document",
    "Chunk",
    "IndexRecord",
    "AggregatedChunk",
    "DialogueLine",
    "EvaluationNote",
    "EvaluationReport",
]


class Document(BaseModel):
    """Represents a full ingested source document.

    Attributes:
        id: Stable unique identifier (e.g. UUID or hash) for the document.
        file_name: Original file name (used for traceability only).
        content: Complete textual content extracted from the source (already cleaned/preprocessed).
        page_count: Number of pages in the original file if known.
        metadata: Arbitrary auxiliary properties (classification, source path, etc.).
    """

    id: str = Field(..., description="Stable unique identifier of the document")
    file_name: str = Field(..., description="Original file name")
    content: str = Field(..., description="Full extracted text content")
    page_count: int | None = Field(None, description="Total page count, if available")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata map")


class Chunk(BaseModel):
    """Represents a contiguous window of pages (or text span) extracted from a document.

    Attributes:
        id: Unique chunk identifier.
        document_id: Reference to the parent document.
        page_start: First (1-based) page number included in the chunk.
        page_end: Last (inclusive) page number included in the chunk.
        text: Cleaned textual content of the chunk.
        explanation: Optional model-generated explanation or classification of the chunk.
    """

    id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Parent document id")
    page_start: int = Field(..., ge=1, description="Starting page number (1-based)")
    page_end: int = Field(..., ge=1, description="Ending page number (inclusive)")
    text: str = Field(..., description="Chunk textual content")
    explanation: str | None = Field(None, description="Optional explanation or annotation")

    @property
    def page_span(self) -> tuple[int, int]:  # convenience helper
        """Return the (start, end) page span for quick access."""
        return self.page_start, self.page_end


class AggregatedChunk(BaseModel):
    """Instructive aggregation produced in stage one of the index pipeline."""

    chunk_id: str = Field(..., description="Stable identifier (uuid4 hex string)")
    chunk_topic: list[str] = Field(..., description="Instructional taxonomy labels")
    chunk_files: list[str] = Field(..., description="Source files kept in the aggregation")
    chunk_summary: str = Field(..., description="Declarative summary of the instruction")
    chunk_content: str = Field(..., description="Instructional narrative for the language")
    language: str = Field(..., description="Language identifier to keep rules separated")

    def ensure_topic_invariants(self) -> None:
        """Normalize topic labels to uppercase tokens from the allowed taxonomy."""
        allowed = {"SINTAXE", "SEMANTICA", "ORTOGRAFIA", "MORFOLOGIA", "MORFOSINTAXE", "LEXICO", "LEXICOGRAFICA"}
        normalized: list[str] = []
        for label in self.chunk_topic:
            token = label.strip().upper()
            if token not in allowed:
                token = "SEMANTICA"
            normalized.append(token)
        self.chunk_topic = normalized

    def to_cosmos_document(self) -> dict[str, Any]:
        """Serialize to a Cosmos DB friendly payload."""
        self.ensure_topic_invariants()
        return {
            "id": self.chunk_id,
            "type": "aggregated_chunk",
            "chunkId": self.chunk_id,
            "chunkTopic": list(self.chunk_topic),
            "chunkFiles": list(self.chunk_files),
            "chunkSummary": self.chunk_summary,
            "chunkContent": self.chunk_content,
            "language": self.language,
        }

    def to_search_document(self, embedding: list[float], index_name: str) -> dict[str, Any]:
        """Serialize to Azure AI Search document format."""
        self.ensure_topic_invariants()
        safe_chunk_id = _normalize_search_key(self.chunk_id)
        return {
            "chunk_id": safe_chunk_id,
            "chunk_reference": self.chunk_id,
            "chunk_topic": list(self.chunk_topic),
            "chunk_files": list(self.chunk_files),
            "chunk_summary": self.chunk_summary,
            "chunk_content": self.chunk_content,
            "vector": embedding,
            "language": self.language,
        }


_SEARCH_KEY_PATTERN = re.compile(r"[^0-9A-Za-z_.-]+")
_SEARCH_KEY_SUFFIX_LENGTH = 8
_SEARCH_KEY_MAX_LENGTH = 128


def _normalize_search_key(raw: str) -> str:
    """Transform arbitrary chunk identifiers into Azure AI Search compliant keys."""
    token = (raw or "").strip()
    digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
    if not token:
        return digest[:_SEARCH_KEY_MAX_LENGTH]

    sanitized = _SEARCH_KEY_PATTERN.sub("_", token).strip("_")
    if not sanitized:
        return digest[:_SEARCH_KEY_MAX_LENGTH]

    if sanitized == token and len(sanitized) <= _SEARCH_KEY_MAX_LENGTH:
        return sanitized

    prefix_budget = max(1, _SEARCH_KEY_MAX_LENGTH - _SEARCH_KEY_SUFFIX_LENGTH - 1)
    truncated = sanitized[:prefix_budget].rstrip("_")
    if not truncated:
        truncated = digest[:prefix_budget]
    suffix = digest[:_SEARCH_KEY_SUFFIX_LENGTH]
    return f"{truncated}-{suffix}"


class IndexRecord(BaseModel):
    """Vector index entry for a chunk.

    Attributes:
        id: Unique id of the index record (may differ from chunk id if multiple embeddings per chunk).
        chunk_id: Associated chunk identifier.
        vector: Embedding vector (None if not yet embedded).
        text: Text stored alongside the vector (can be a cleaned or truncated variant of the chunk text).
        metadata: Additional searchable/filterable properties to store in the index.
    """

    id: str = Field(..., description="Index record identifier")
    chunk_id: str = Field(..., description="Associated chunk id")
    vector: list[float] | None = Field(None, description="Embedding vector")
    text: str = Field(..., description="Text content stored with the vector")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class DialogueLine(BaseModel):
    """Single line of role-based dialogue used for translation or evaluation.

    Attributes:
        id: Unique identifier of the line.
        actor: Speaker / role (e.g. 'user', 'assistant', or a named participant).
        text: Utterance content.
    """

    id: str = Field(..., description="Dialogue line id")
    actor: str = Field(..., description="Speaker or role")
    text: str = Field(..., description="Utterance text")


class EvaluationNote(BaseModel):
    """Reviewer note capturing qualitative + numeric assessment of a transliteration.

    Attributes:
        id: Unique evaluation id.
        status: Current status / disposition (e.g. 'approved', 'revisar', etc.).
        comment: Free-form reviewer feedback.
        adjustments: List of suggested improvements or applied changes.
        consistencia_fonte: Consistency score relative to the source text (0-100 or domain defined).
        confianca_fonetica: Phonetic confidence score (0-100 or domain defined).
    """

    id: str = Field(..., description="Evaluation identifier")
    status: str = Field(..., description="Evaluation status or category")
    comment: str = Field(..., description="Reviewer comment")
    adjustments: list[str] = Field(default_factory=list, description="Suggested adjustments")
    consistencia_fonte: int | None = Field(None, description="Consistency score (optional)")
    confianca_fonetica: int | None = Field(None, description="Phonetic confidence score (optional)")


class EvaluationReport(BaseModel):
    """Aggregate evaluation report summarizing multiple notes for a transliteration batch.

    Attributes:
        notes: Individual evaluation notes.
        recommended_action: Consolidated recommendation derived from notes.
        global_score: Overall numeric score / rating.
        risks: Identified risks or concerns.
    """

    notes: list[EvaluationNote] = Field(..., description="List of evaluation notes")
    recommended_action: str = Field(..., description="Recommended next action")
    global_score: int = Field(..., description="Aggregate numeric score")
    risks: list[str] = Field(default_factory=list, description="List of identified risks")

    @property
    def average_scores(self) -> dict[str, float]:  # helper for quick analytics
        """Compute average of numeric optional fields across notes (ignoring None).

        Returns:
            A mapping of metric name to average value (only metrics with >=1 numeric value).
        """
        metrics: dict[str, list[int]] = {"consistencia_fonte": [], "confianca_fonetica": []}
        for note in self.notes:
            if note.consistencia_fonte is not None:
                metrics["consistencia_fonte"].append(note.consistencia_fonte)
            if note.confianca_fonetica is not None:
                metrics["confianca_fonetica"].append(note.confianca_fonetica)
        return {
            name: (sum(values) / len(values))
            for name, values in metrics.items()
            if values
        }

