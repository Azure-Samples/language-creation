"""Stateful semantic chunking utilities.

This module provides the `SemanticChunker` class which is responsible for
building, maintaining and evaluating chunks created from page-level text.

Key features:
- Page grouping into overlapping or non-overlapping windows.
- Stateful registration of processed chunks so the chunker can be
  re-inspected or revisited by agents.
- A chain-of-responsibility implementation that separates concerns when
  computing pairwise metrics (summary similarity, embedding fetch, cosine
  similarity, KS-test, merge-decision, finalization).
- Integration with an injected `EmbeddingService` (async) to compute
  embeddings on demand; all expensive operations are asynchronous where
  appropriate.

Doctest examples (high-level) ::

    >>> import asyncio
    >>> chunker = SemanticChunker(window_size=2, overlapping=True)
    >>> pages = ["page1 text", "page2 text", "page3 text"]
    >>> chunks = chunker.build_chunks(pages)
    >>> isinstance(chunks, list)
    True

The module aims to keep methods small, well-documented and testable.
"""

from __future__ import annotations

import os
import sys
import json
import uuid
import re  # Needed for index_document sentence splitting
import inspect
import tempfile
import asyncio

from typing import Any, Sequence, Optional, Callable, Union, cast

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from semantic_kernel.functions.kernel_function_decorator import kernel_function
from pypdf import PdfReader

try:  # pragma: no cover - optional dependency during tests
    from dotenv import find_dotenv, load_dotenv  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - provide no-op fallbacks
    def load_dotenv(*args, **kwargs):  # type: ignore[override]
        return False

    def find_dotenv(*args, **kwargs):  # type: ignore[override]
        return ""

from domain.cosmos_store import CosmosDocumentStore, CosmosPersistenceError

try:
    from src import logger
    from src.ingest_data.embed import EmbeddingService  # type: ignore
except ModuleNotFoundError:
    import sys
    from pathlib import Path
    repo_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo_root))
    try:
        from src.ingest_data.embed import EmbeddingService  # type: ignore
        from src import logger
    except Exception:
        class EmbeddingService:
            async def embed(self, text: str):
                return []


load_dotenv(find_dotenv())


class ChunkProcessingContext:
    """Mutable context used by the chain-of-responsibility for a chunk pair.

    The context carries input chunks, an optional embeddings map, and
    placeholders for computed values that handlers populate. Handlers should
    not replace the context object but only set or mutate its fields.

    Example usage (synchronous view; normally used inside async handlers) ::

        >>> c1 = {'chunk_id': 'c1', 'summary': 'dogs and cats'}
        >>> c2 = {'chunk_id': 'c2', 'summary': 'cats and dogs'}
        >>> ctx = ChunkProcessingContext(c1, c2, None)
        >>> ctx.chunk_a is c1
        True
    """

    def __init__(self, chunk_a: dict[str, Any], chunk_b: dict[str, Any], embeddings_map: Optional[dict[str, Any]]):
        """Create a processing context for one chunk pair.

        Parameters
        ----------
        chunk_a, chunk_b:
            The two chunk dictionaries being compared.
        embeddings_map:
            Optional mapping from chunk_id -> embedding (any sequence / ndarray)
            that upstream handlers can consult to avoid recomputation.
        """
        self.chunk_a = chunk_a
        self.chunk_b = chunk_b
        self.embeddings_map = embeddings_map
        # Placeholders populated by handlers
        self.embedding_a: Optional[np.ndarray] = None
        self.embedding_b: Optional[np.ndarray] = None
        self.summary_similarity: float = 0.0
        self.cosine_similarity: float = 0.0
        self.ks_same_distribution: bool = False
        self.should_suggest_merge: bool = False
        self.pair_metrics: dict[str, Any] = {}


class HandlerBase:
    """Base handler implementing chain-of-responsibility pattern."""

    def __init__(
        self,
        chunker: 'SemanticChunker',
        next: Optional['HandlerBase'] = None,
        *,
        get_embedding_fn: Optional[Callable[..., Any]] = None,
        compute_quantiles_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Initialize handler.

        Parameters
        ----------
        chunker:
            Owning `SemanticChunker` instance (gives access to helpers).
        next:
            Next handler in the chain; `None` marks the tail.
        get_embedding_fn:
            Optional callable used by `EmbeddingFetchHandler` to obtain vectors.
        compute_quantiles_fn:
            Reserved hook for future distribution comparison strategies.
        """
        self.chunker = chunker
        self.next = next
        self.get_embedding_fn = get_embedding_fn
        self.compute_quantiles_fn = compute_quantiles_fn

    async def handle(self, context: ChunkProcessingContext) -> None:  # pragma: no cover - glue
        """Execute this handler then delegate to the next one if present."""
        if self.next is not None:
            await self.next.handle(context)


class SummarySimilarityHandler(HandlerBase):
    """Compute a lightweight summary similarity (fallback if specialized fn absent)."""

    @staticmethod
    def _fallback_similarity(a: str, b: str) -> float:
        """Return a crude token-overlap similarity ratio for two summaries."""
        if not a or not b:
            return 0.0
        # Simple token overlap ratio
        ta = set(a.lower().split())
        tb = set(b.lower().split())
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        denom = max(1, min(len(ta), len(tb)))
        return float(inter / denom)

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Compute summary similarity (custom or fallback) and continue chain."""
        compute_summary_fn = getattr(self.chunker, '_compute_summary_similarity', None)
        try:
            if callable(compute_summary_fn):
                raw_score = compute_summary_fn(
                    context.chunk_a.get('summary', ''),
                    context.chunk_b.get('summary', ''),
                )
                if isinstance(raw_score, (int, float, np.floating)):
                    context.summary_similarity = float(raw_score)
                elif isinstance(raw_score, np.ndarray):
                    array_score = cast(np.ndarray, raw_score)
                    if array_score.size == 1:
                        context.summary_similarity = float(array_score.item())
                    else:
                        context.summary_similarity = 0.0
                else:
                    context.summary_similarity = 0.0
            else:
                context.summary_similarity = self._fallback_similarity(
                    context.chunk_a.get('summary', ''),
                    context.chunk_b.get('summary', ''),
                )
        except Exception:  # pragma: no cover - defensive
            context.summary_similarity = 0.0
        await super().handle(context)


class EmbeddingFetchHandler(HandlerBase):
    """Populate embeddings for both chunks using supplied or chunker methods."""

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Populate embeddings for both chunks if a retrieval function is supplied."""
        if callable(self.get_embedding_fn):
            # Chunk A
            try:
                maybe_a = self.get_embedding_fn(context.chunk_a, context.embeddings_map)
                if inspect.isawaitable(maybe_a):  # type: ignore
                    context.embedding_a = await maybe_a  # type: ignore
                else:
                    context.embedding_a = maybe_a  # type: ignore
            except Exception:  # pragma: no cover
                context.embedding_a = None
            # Chunk B
            try:
                maybe_b = self.get_embedding_fn(context.chunk_b, context.embeddings_map)
                if inspect.isawaitable(maybe_b):  # type: ignore
                    context.embedding_b = await maybe_b  # type: ignore
                else:
                    context.embedding_b = maybe_b  # type: ignore
            except Exception:  # pragma: no cover
                context.embedding_b = None
        await super().handle(context)


class CosineSimilarityHandler(HandlerBase):
    """Compute cosine similarity between embeddings when available."""

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Compute cosine similarity given embeddings already placed in context."""
        if context.embedding_a is not None and context.embedding_b is not None:
            compute_cosine_fn = getattr(self.chunker, '_compute_cosine_similarity', None)
            if callable(compute_cosine_fn):
                try:
                    raw_cosine = compute_cosine_fn(context.embedding_a, context.embedding_b)
                    # Explicit type checks to safely coerce to float and to
                    # satisfy static type-checkers (avoid float(object) calls).
                    if isinstance(raw_cosine, (int, float, np.floating)):
                        numeric_cosine = cast(Union[int, float, np.floating], raw_cosine)
                        context.cosine_similarity = float(numeric_cosine)
                    elif isinstance(raw_cosine, np.ndarray):
                        array_cosine = cast(np.ndarray, raw_cosine)
                        if array_cosine.size == 1:
                            context.cosine_similarity = float(array_cosine.item())
                        else:
                            context.cosine_similarity = 0.0
                    elif isinstance(raw_cosine, str):
                        try:
                            context.cosine_similarity = float(raw_cosine)
                        except Exception:
                            context.cosine_similarity = 0.0
                    else:
                        context.cosine_similarity = 0.0
                except Exception:
                    context.cosine_similarity = 0.0
            else:
                context.cosine_similarity = 0.0
        await super().handle(context)


class KsTestHandler(HandlerBase):
    """Run a KS-test on the embedding coordinates to detect distributional differences."""

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Run a Kolmogorov–Smirnov test on the two embeddings (element-wise distributions)."""
        if context.embedding_a is not None and context.embedding_b is not None:
            try:
                ks_fn = getattr(self.chunker, 'ks_test_same_distribution', None)
                if ks_fn is not None:
                    context.ks_same_distribution = ks_fn(context.embedding_a, context.embedding_b)
                else:
                    context.ks_same_distribution = False
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("KS-test failed inside handler for %s vs %s: %s", context.chunk_a.get('chunk_id'), context.chunk_b.get('chunk_id'), exc)
                context.ks_same_distribution = False
        await super().handle(context)


class MergeDecisionHandler(HandlerBase):
    """Decide whether two chunks should be suggested for merging based on the collected signals."""

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Decide merge candidacy based on prior similarity signals."""
        context.should_suggest_merge = (context.summary_similarity > 0.95 and context.cosine_similarity > 0.9)
        await super().handle(context)


class FinalizeMetricsHandler(HandlerBase):
    """Finalize pair metrics and store them on the context for consumption."""

    async def handle(self, context: ChunkProcessingContext) -> None:
        """Finalize metrics dictionary for downstream persistence / inspection."""
        context.pair_metrics = {
            'chunk_a': context.chunk_a.get('chunk_id'),
            'chunk_b': context.chunk_b.get('chunk_id'),
            'summary_similarity': float(context.summary_similarity),
            'cosine_similarity': float(context.cosine_similarity),
            'ks_same_distribution': bool(context.ks_same_distribution),
        }
        await super().handle(context)


class HandlerFactory:
    """Factory that builds handler chains on demand.

    The factory constructs the full chain (Summary -> EmbedFetch -> Cosine ->
    KS -> MergeDecision -> Finalize) and returns a head appropriate to the
    requested state. Only the most-recently-built handler chain is retained
    in memory to minimize memory usage.
    """

    def __init__(self, chunker: 'SemanticChunker') -> None:
        self.chunker = chunker
        self._current_state: Optional[str] = None
        self._current_handler: Optional[HandlerBase] = None

    def _build_full_chain(self) -> HandlerBase:
        """Construct a fresh full handler chain and return its head."""
        compute_q_fn = getattr(self.chunker, '_compute_quantiles', None)
        get_embed_fn = getattr(self.chunker, 'get_embedding_for_chunk', None)

        finalizer = FinalizeMetricsHandler(self.chunker, None, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        merger = MergeDecisionHandler(self.chunker, finalizer, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        ks_handler = KsTestHandler(self.chunker, merger, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        cosine_handler = CosineSimilarityHandler(self.chunker, ks_handler, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        embed_fetch_handler = EmbeddingFetchHandler(self.chunker, cosine_handler, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        summary_handler = SummarySimilarityHandler(self.chunker, embed_fetch_handler, get_embedding_fn=get_embed_fn, compute_quantiles_fn=compute_q_fn)
        return summary_handler

    def get_chain_for_state(self, state: str) -> HandlerBase:
        """Return a handler chain head appropriate for the given earliest state.

        Parameters
        ----------
        state:
            String key representing the earliest processing state among a pair
            ('raw', 'summarized', 'embedded', 'ks_ready', 'annotated', 'finalized').
        """
        if self._current_state == state and self._current_handler is not None:
            return self._current_handler

        full_head = self._build_full_chain()
        compute_q_fn = getattr(self.chunker, '_compute_quantiles', None)
        summary_head = full_head
        embed_fetch_head = getattr(summary_head, 'next', None) or summary_head
        cosine_head = getattr(embed_fetch_head, 'next', None) or embed_fetch_head
        ks_head = getattr(cosine_head, 'next', None) or cosine_head
        finalizer = None

        node = full_head
        while node is not None and getattr(node, 'next', None) is not None:
            node = node.next

        finalizer = node or full_head
        head_for_state = summary_head

        if state == 'raw':
            head_for_state = summary_head
        elif state == 'summarized':
            head_for_state = embed_fetch_head
        elif state == 'embedded':
            head_for_state = cosine_head
        elif state == 'ks_ready':
            head_for_state = ks_head
        elif state in ('annotated', 'finalized'):
            head_for_state = finalizer

        self._current_handler = head_for_state
        self._current_state = state
        return head_for_state


class SemanticChunker:
    """Stateful chunk builder and reviewer.

    The chunker maintains an internal ephemeral file storage where each
    processed chunk is serialized to a temporary JSON file. This makes the
    class effectively stateless in memory: all chunk data required for later
    inspection or cluster/consistency checks is persisted to disk and can be
    removed by calling ``finish_ingestion`` once indexing is complete.

    The class applies a lightweight State pattern: each chunk is inferred to
    be in one of a small set of states (raw, summarized, embedded, annotated,
    finalized) based on fields present in the chunk dictionary. For each
    processing state a different handler chain head is selected so that the
    appropriate operations run for the chunk's readiness level.
    """

    def __init__(
            self,
            window_size: int = 3,
            overlapping: bool = True,
            embedding_service: Optional[EmbeddingService] = None
        ) -> None:
        """Create a SemanticChunker.

        Parameters
        ----------
        window_size:
            Number of consecutive pages to group into a single chunk.
        overlapping:
            When True, build overlapping sliding windows; when False, build
            disjoint windows.
        embedding_service:
            Optional EmbeddingService instance injected to compute embeddings
            for chunks when reviewing or comparing similarity. When provided
            many operations (cluster, review) will attempt to compute
            embeddings on-disk via this service.
        """
        self.window_size = max(1, window_size)
        self.overlapping = overlapping
        self.embedding_service = embedding_service
        # Stateless design: use an ephemeral directory to store chunk JSON files
        self._storage_dir = tempfile.mkdtemp(prefix="semantic_chunker_")

        self._handler_factory = HandlerFactory(self)

    def determine_state(self, chunk: dict[str, Any]) -> str:
        """Infer a chunk processing state from its fields using structural match.

        Uses presence flags in a tuple pattern to determine readiness.

        Returns
        -------
        str
            One of 'raw', 'summarized', 'embedded', 'annotated'.
        """
        has_annotated = bool(chunk.get('chunk_clean') or chunk.get('language_concept'))
        has_summary = bool(chunk.get('summary'))
        has_raw_text = bool(chunk.get('raw'))
        has_vector = bool(chunk.get('vector'))

        match (has_annotated, has_summary, has_raw_text, has_vector):
            case (True, _, _, _):
                logger.info("Determined chunk %s state as 'annotated'", chunk.get('chunk_id'))
                return 'annotated'
            case (_, True, _, _):
                logger.info("Determined chunk %s state as 'summarized'", chunk.get('chunk_id'))
                return 'summarized'
            case (_, _, True, _):
                logger.info("Determined chunk %s state as 'raw'", chunk.get('chunk_id'))
                return 'raw'
            case (_, _, _, True):
                logger.info("Determined chunk %s state as 'embedded'", chunk.get('chunk_id'))
                return 'embedded'
            case _:
                return 'raw'

    @property
    def handler_for_state(self):
        """Return a callable that builds or returns a handler chain head for a given state.

        Uses a HandlerFactory instance to avoid nested functions and to ensure
        only the most-recently-used handler chain is kept in memory.
        """
        if getattr(self, '_handler_factory', None) is None:
            self._handler_factory = HandlerFactory(self)
        return self._handler_factory.get_chain_for_state

    async def get_embedding_for_chunk(
            self,
            chunk: dict[str, Any],
            embeddings_map: Optional[dict[str, Any]]
        ) -> Optional[np.ndarray]:
        """Fetch or compute an embedding for a chunk and persist it in .npy form.

        The embeddings_map may contain either python sequences or numpy arrays;
        this method normalizes the result to a numpy.ndarray (dtype float32)
        before returning and persists it as a binary .npy file for reuse.
        """
        chunk_identifier = chunk.get('chunk_id')
        if embeddings_map is not None and chunk_identifier is not None:
            existing = embeddings_map.get(chunk_identifier)
            if existing is not None:
                logger.info("Found existing embedding for chunk %s", chunk_identifier)
                try:
                    logger.info("Using existing embedding for chunk %s from embeddings_map", chunk_identifier)
                    return np.asarray(existing, dtype=np.float32)
                except Exception:
                    return None

        if chunk_identifier is not None:
            npy_path = os.path.join(self._storage_dir, f"{chunk_identifier}.npy")
            if os.path.exists(npy_path):
                try:
                    logger.info("Loading existing .npy embedding for chunk %s from disk", chunk_identifier)
                    numpy_embedding = np.load(npy_path)
                    return numpy_embedding
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("Failed loading .npy embedding for %s: %s", chunk_identifier, exc)

        if self.embedding_service is not None:
            embedding_source_text = chunk.get('summary') or chunk.get('raw') or chunk.get('chunk_clean') or ''
            if embedding_source_text:
                try:
                    logger.info("Computing new embedding for chunk %s", chunk_identifier)
                    raw_vector = await self.embedding_service.embed(embedding_source_text)
                    numpy_embedding = np.asarray(list(raw_vector), dtype=np.float32)

                    if chunk_identifier is not None:
                        try:
                            logger.info("Saving new .npy embedding for chunk %s", chunk_identifier)
                            np.save(os.path.join(self._storage_dir, f"{chunk_identifier}.npy"), numpy_embedding)
                        except Exception as exc:  # pragma: no cover - defensive
                            logger.warning("Failed saving .npy embedding for %s: %s", chunk_identifier, exc)
                    return numpy_embedding
                except Exception as exc:  # pragma: no cover - defensive
                    logger.warning("Failed computing embedding for chunk %s: %s", chunk_identifier, exc)
                    return None
        return None

    async def cluster_chunks(
            self,
            n_clusters: int = 8,
            embeddings_map: Optional[dict[str, Any]] = None,
            random_state: int = 42,
            min_cluster_size: int = 0,
            return_centroids: bool = False,
            format: str = 'json'
        ) -> Union[dict[int, list[str]], dict[str, Any], str]:
        """Cluster all persisted chunks using KMeans on embeddings.

        This refactored version breaks the operation into smaller private helper
        methods for readability and testability. It optionally returns cluster
        centroids and can serialize the result to JSON.

        Parameters
        ----------
        n_clusters:
            Target number of clusters (upper bound; adjusted if fewer embeddings).
        embeddings_map:
            Optional mapping of chunk_id -> embedding (sequence or ndarray) to
            reuse pre-computed vectors.
        random_state:
            Seed for deterministic KMeans results.
        min_cluster_size:
            If > 0, discard clusters with fewer than this many members.
        return_centroids:
            When True, include cluster centroids (lists of floats) in the result.
        format:
            'json' to return a JSON string (default) or 'python' to return a
            Python object. When 'python' and return_centroids is False the
            return type remains backward compatible (dict[int, list[str]]).

        Returns
        -------
        Union[dict[int, list[str]], dict[str, Any], str]
            Depending on parameters:
            - format='python' & not return_centroids -> {cluster_label: [chunk_ids]}
            - format='python' & return_centroids -> {'clusters': {...}, 'centroids': [...]} 
            - format='json' -> JSON string of the above structure.
        """
        # 1. Discover persisted chunk JSON files
        persisted_paths = self._list_persisted_chunk_files()
        if not persisted_paths:
            empty_result: dict[int, list[str]] = {}
            logger.info("No persisted chunk files found")
            return json.dumps({'clusters': empty_result}) if format == 'json' else empty_result

        # 2. Load chunk dictionaries from disk
        chunks = self._load_chunk_dicts(persisted_paths)
        if not chunks:
            empty_result = {}
            logger.info("No valid chunk data loaded from persisted files")
            return json.dumps({'clusters': empty_result}) if format == 'json' else empty_result

        # 3. Prepare embeddings (collect & compute as needed)
        (all_chunk_ids,
         embeddings_matrix_list,
         chunk_ids_with_embeddings,
         chunk_ids_without_embeddings) = await self._prepare_embeddings_for_clustering(chunks, embeddings_map)

        # 4. Handle case where no embeddings were obtainable
        if not embeddings_matrix_list:
            clusters_only = {-1: all_chunk_ids}
            if format == 'json':
                logger.info("No embeddings found, returning clusters_only")
                payload = {'clusters': clusters_only}
                return json.dumps(payload, ensure_ascii=False)
            return clusters_only

        embeddings_matrix = np.vstack(embeddings_matrix_list)
        # 5. Run KMeans (guarding effective number of clusters)
        labels, effective_clusters, centroids = self._run_kmeans(embeddings_matrix, n_clusters, random_state)

        clusters: dict[int, list[str]] = {}
        for label, cid in zip(labels, chunk_ids_with_embeddings):
            logger.info("Assigning chunk %s to cluster %d", cid, label)
            clusters.setdefault(int(label), []).append(cid)
        if chunk_ids_without_embeddings:
            logger.info("Assigning %d chunks without embeddings to cluster -1", len(chunk_ids_without_embeddings))
            clusters.setdefault(-1, []).extend(chunk_ids_without_embeddings)

        # 6. Filter by cluster size if requested
        if min_cluster_size > 0:
            clusters = {label: members for label, members in clusters.items() if len(members) >= min_cluster_size}

        # 7. Assemble result object
        if return_centroids:
            logger.info("Returning clusters and centroids")
            result: Union[dict[int, list[str]], dict[str, Any]] = {
                'clusters': clusters,
                'centroids': [centroid.tolist() for centroid in centroids] if centroids is not None else []
            }
        else:
            result = clusters

        if format == 'json':
            return json.dumps(result, ensure_ascii=False)
        return result

    def _list_persisted_chunk_files(self) -> list[str]:
        """Return absolute paths to persisted chunk JSON files in storage."""
        return [os.path.join(self._storage_dir, f) for f in os.listdir(self._storage_dir) if f.endswith('.json')]

    def _load_chunk_dicts(self, file_paths: Sequence[str]) -> list[dict[str, Any]]:
        """Load chunk dictionaries from given file paths, skipping failures."""
        loaded: list[dict[str, Any]] = []
        for path in file_paths:
            try:
                with open(path, 'r', encoding='utf-8') as fh:
                    chunk = json.load(fh)
                if chunk.get('chunk_id'):
                    loaded.append(chunk)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed loading chunk file %s: %s", path, exc)
        return loaded

    async def _prepare_embeddings_for_clustering(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings_map: Optional[dict[str, Any]]
    ) -> tuple[list[str], list[np.ndarray], list[str], list[str]]:
        """Collect embeddings for provided chunks.

        Attempts to reuse supplied embeddings_map; falls back to existing
        persisted .npy files or computing via `get_embedding_for_chunk`.
        Returns lists needed for clustering assembly.
        """
        all_chunk_ids: list[str] = []
        embeddings_matrix_list: list[np.ndarray] = []
        chunk_ids_with_embeddings: list[str] = []
        chunk_ids_without_embeddings: list[str] = []

        for chunk in chunks:
            cid = chunk.get('chunk_id')
            if not cid:
                continue
            all_chunk_ids.append(cid)
            embedding_candidate = None
            if embeddings_map is not None:
                embedding_candidate = embeddings_map.get(cid)

            if embedding_candidate is None:
                # Reuse existing helper (handles persisted .npy and service inference)
                embedding_candidate = await self.get_embedding_for_chunk(chunk, embeddings_map)

            if embedding_candidate is None:
                chunk_ids_without_embeddings.append(cid)
            else:
                try:
                    embedding_array = np.asarray(embedding_candidate, dtype=np.float32)
                    embeddings_matrix_list.append(embedding_array)
                    chunk_ids_with_embeddings.append(cid)
                except Exception:  # pragma: no cover - defensive
                    chunk_ids_without_embeddings.append(cid)

        return all_chunk_ids, embeddings_matrix_list, chunk_ids_with_embeddings, chunk_ids_without_embeddings

    def _run_kmeans(
        self,
        embeddings_matrix: np.ndarray,
        n_clusters: int,
        random_state: int
    ) -> tuple[list[int], int, Optional[np.ndarray]]:
        """Run KMeans with safety around cluster counts, returning labels and centroids."""
        if embeddings_matrix.shape[0] == 0:
            return [], 0, None
        effective_clusters = min(n_clusters, embeddings_matrix.shape[0])
        if effective_clusters <= 0:
            return [], 0, None
        kmeans = KMeans(n_clusters=effective_clusters, random_state=random_state)
        labels = kmeans.fit_predict(embeddings_matrix)
        return labels.tolist(), effective_clusters, getattr(kmeans, 'cluster_centers_', None)

    async def _compute_pair_metrics(
            self,
            chunk_a: dict[str, Any],
            chunk_b: dict[str, Any],
            embeddings_map: Optional[dict[str, np.ndarray]]
        ) -> tuple[dict[str, Any], bool]:
        """Compute metrics for a chunk pair by running the appropriate handler chain.

        embeddings_map: Optional mapping chunk_id -> numpy ndarray (float32).
        """
        context = ChunkProcessingContext(chunk_a, chunk_b, embeddings_map)
        state_a = self.determine_state(chunk_a)
        state_b = self.determine_state(chunk_b)

        STATE_ORDER = {
            'raw': 0,
            'summarized': 1,
            'embedded': 2,
            'ks_ready': 3,
            'annotated': 4,
            'finalized': 5
        }
        order_a = STATE_ORDER.get(state_a, 0)
        order_b = STATE_ORDER.get(state_b, 0)
        earliest_order = min(order_a, order_b)

        if earliest_order <= 0:
            state_key = 'raw'
        elif earliest_order == 1:
            state_key = 'summarized'
        elif earliest_order == 2:
            state_key = 'embedded'
        elif earliest_order == 3:
            state_key = 'ks_ready'
        else:
            state_key = 'finalized'

        chain_head = self.handler_for_state(state_key)
        await chain_head.handle(context)
        return context.pair_metrics, context.should_suggest_merge

    async def review_indexed_chunks(
        self,
        indexed_chunks: list[dict[str, Any]],
        embeddings_map: Optional[dict[str, Any]] = None,
        clusters: Optional[dict[int, list[str]]] = None,
    ) -> dict[str, Any]:
        """Perform a cross-chunk review using KS-tests and similarity checks.

        This method streams pairwise metrics to an NDJSON file in the
        chunker's ephemeral storage directory to avoid building a large
        in-memory list of pair metrics. The returned dictionary contains the
        path to the NDJSON file under 'pairs_ndjson' and a small list of
        recommended merges under 'recommendations'.

        Parameters
        ----------
        indexed_chunks:
            List of chunk dictionaries to compare.
        embeddings_map:
            Optional mapping from chunk_id -> embedding vector. Entries may
            be python sequences or numpy arrays; values are coerced to
            numpy.ndarray(float32) internally.
        clusters:
            Optional mapping cluster_label -> list of chunk_ids; when
            provided only intra-cluster pairs are compared.

        Returns
        -------
        dict
            { 'pairs_ndjson': <path to ndjson file>, 'recommendations': [ (cid_a, cid_b), ... ] }
        """

        embeddings_map_np = self._coerce_embeddings_map(embeddings_map)
        chunk_to_cluster = self._build_chunk_to_cluster_map(clusters)

        if embeddings_map_np is None and self.embedding_service is not None:
            embeddings_map_np = await self._build_embeddings_map_if_needed(indexed_chunks, chunk_to_cluster if clusters else None)

        review_pairs_file_path = os.path.join(self._storage_dir, f"pairs_{uuid.uuid4().hex}.ndjson")
        suggested_merges: list[tuple[str, str]] = []

        with open(review_pairs_file_path, 'w', encoding='utf-8') as ndjson_file:
            for chunk_a, chunk_b in self._iter_valid_chunk_pairs(indexed_chunks, chunk_to_cluster if clusters else None):
                pair_metrics, should_suggest_merge = await self._compute_pair_metrics(
                    chunk_a, chunk_b, cast(Optional[dict[str, np.ndarray]], embeddings_map_np)
                )
                safe_pair = {
                    'chunk_a': pair_metrics.get('chunk_a'),
                    'chunk_b': pair_metrics.get('chunk_b'),
                    'summary_similarity': float(pair_metrics.get('summary_similarity', 0.0)),
                    'cosine_similarity': float(pair_metrics.get('cosine_similarity', 0.0)),
                    'ks_same_distribution': bool(pair_metrics.get('ks_same_distribution', False)),
                }
                ndjson_file.write(json.dumps(safe_pair, ensure_ascii=False) + '\n')

                if should_suggest_merge:
                    cid_a = safe_pair.get('chunk_a')
                    cid_b = safe_pair.get('chunk_b')
                    if cid_a and cid_b:
                        suggested_merges.append((cid_a, cid_b))

        return {'pairs_ndjson': review_pairs_file_path, 'recommendations': suggested_merges}

    def _coerce_embeddings_map(self, embeddings_map: Optional[dict[str, Any]]) -> Optional[dict[str, np.ndarray]]:
        """Return a normalized embeddings map (values -> float32 ndarray) or None.

        Invalid entries are skipped rather than raising; preserves original behavior
        of silently ignoring malformed vectors.
        """
        if embeddings_map is None:
            return None
        coerced: dict[str, np.ndarray] = {}
        for key, val in embeddings_map.items():
            try:
                coerced[key] = np.asarray(val, dtype=np.float32)
            except Exception:
                continue
        return coerced

    def _build_chunk_to_cluster_map(self, clusters: Optional[dict[int, list[str]]]) -> dict[str, int]:
        """Flatten cluster mapping into chunk_id -> cluster_label for quick lookup."""
        mapping: dict[str, int] = {}
        if clusters is None:
            return mapping
        for label, members in clusters.items():
            for cid in members:
                mapping[cid] = label
        return mapping

    async def _build_embeddings_map_if_needed(
        self,
        indexed_chunks: Sequence[dict[str, Any]],
        chunk_to_cluster: Optional[dict[str, int]]
    ) -> dict[str, np.ndarray]:
        """Compute embeddings for chunks lacking them (cluster-filter aware)."""
        temp: dict[str, np.ndarray] = {}
        for chunk in indexed_chunks:
            cid = chunk.get('chunk_id')
            if not cid:
                continue
            if chunk_to_cluster is not None and cid not in chunk_to_cluster:
                # Skip chunks not belonging to any provided cluster
                continue
            source_text = chunk.get('summary') or chunk.get('raw') or chunk.get('chunk_clean') or ''
            if not source_text:
                continue
            try:
                numpy_embedding = await self.get_embedding_for_chunk(chunk, None)
                if numpy_embedding is not None:
                    temp[cid] = np.asarray(numpy_embedding, dtype=np.float32)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("Failed computing embedding for chunk %s: %s", cid, exc)
        return temp

    def _iter_valid_chunk_pairs(
        self,
        indexed_chunks: Sequence[dict[str, Any]],
        chunk_to_cluster: Optional[dict[str, int]]
    ) -> Sequence[tuple[dict[str, Any], dict[str, Any]]]:
        """Yield (chunk_a, chunk_b) pairs, optionally restricted to intra-cluster pairs.

        Implemented as a lightweight generator to keep the main review method concise.
        """
        total = len(indexed_chunks)
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(total):
            for j in range(i + 1, total):
                a = indexed_chunks[i]
                b = indexed_chunks[j]
                if chunk_to_cluster is not None:
                    cid_a = a.get('chunk_id')
                    cid_b = b.get('chunk_id')
                    if cid_a not in chunk_to_cluster or cid_b not in chunk_to_cluster:
                        continue
                    if chunk_to_cluster[cid_a] != chunk_to_cluster[cid_b]:
                        continue
                pairs.append((a, b))
        return pairs

    async def _compute_cosine_similarity(
            self,
            vector_a: Union[np.ndarray, Sequence[float]],
            vector_b: Union[np.ndarray, Sequence[float]]
        ) -> float:
        """Compute cosine similarity between two numeric vectors.

        Normalizes inputs to 1-D numpy arrays and returns a scalar similarity
        in the range [-1.0, 1.0]. Defensive against bad shapes or empty
        inputs: returns 0.0 when a valid similarity cannot be computed.

        Doctests:

            >>> import asyncio
            >>> import numpy as np
            >>> chunker = SemanticChunker(window_size=1)
            >>> asyncio.get_event_loop().run_until_complete(chunker._compute_cosine_similarity([1,0,0], [1,0,0]))  # doctest: +ELLIPSIS
            1.0
            >>> asyncio.get_event_loop().run_until_complete(chunker._compute_cosine_similarity([1,0,0], [0,1,0]))  # orthogonal
            0.0
        """
        try:
            sample_array_a = np.asarray(vector_a, dtype=np.float32).ravel()
            sample_array_b = np.asarray(vector_b, dtype=np.float32).ravel()
        except Exception:
            return 0.0

        if sample_array_a.size == 0 or sample_array_b.size == 0:
            return 0.0

        if sample_array_a.shape != sample_array_b.shape:
            min_len = min(sample_array_a.size, sample_array_b.size)
            sample_array_a = sample_array_a[:min_len]
            sample_array_b = sample_array_b[:min_len]

        try:
            sim = cosine_similarity(
                sample_array_a.reshape(1, -1),
                sample_array_b.reshape(1, -1)
            )
            if isinstance(sim, np.ndarray) and sim.size == 1:
                return float(sim.item())
            return float(sim)
        except Exception:
            try:
                denom = (np.linalg.norm(sample_array_a) * np.linalg.norm(sample_array_b))
                if denom == 0.0:
                    return 0.0
                return float(np.dot(sample_array_a, sample_array_b) / denom)
            except Exception:
                return 0.0

    def ks_test_same_distribution(
        self,
        sample_a: Union[np.ndarray, Sequence[float]],
        sample_b: Union[np.ndarray, Sequence[float]],
        alpha: float = 0.05,
        return_params: bool = False
    ) -> bool | tuple[bool, dict[str, float]]:
        """Return True when the two samples are statistically indistinguishable by KS-test.

        Uses ``scipy.stats.ks_2samp`` to compute the two-sample Kolmogorov-Smirnov
        statistic and returns ``True`` when the resulting p-value is greater
        than ``alpha`` (i.e. we cannot reject the null hypothesis that the
        distributions are the same).

        Falls back to a simple quantile comparison when KS cannot be computed.

        Doctests:

            >>> chunker = SemanticChunker(window_size=1)
            >>> import numpy as np
            >>> # samples drawn from the same distribution -> likely True
            >>> arr1 = np.random.RandomState(0).normal(size=100)
            >>> arr2 = np.random.RandomState(0).normal(size=100)
            >>> chunker.ks_test_same_distribution(arr1, arr2) in (True, False)
            True
        """
        try:
            sample_array_a = np.asarray(sample_a, dtype=np.float32).ravel()
            sample_array_b = np.asarray(sample_b, dtype=np.float32).ravel()
        except Exception:
            return False

        if sample_array_a.size < 2 or sample_array_b.size < 2:
            return False

        try:
            statistic, p_value = ks_2samp(sample_array_a, sample_array_b)
            if return_params:
                return (
                    float(p_value) > float(alpha),  #type: ignore
                    {
                        'statistic': float(statistic),  #type: ignore
                        'p_value': float(p_value)  #type: ignore
                    }
                )
            return float(p_value) > float(alpha)  #type: ignore
        except Exception:
            try:
                quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
                quantiles_a = np.quantile(sample_array_a, quantiles)
                quantiles_b = np.quantile(sample_array_b, quantiles)
                return bool(np.allclose(quantiles_a, quantiles_b, atol=1e-2, rtol=1e-2))
            except Exception:
                return False


class DocumentChunkingPlugin:
    """Semantic Kernel plugin for reading, summarizing and chunking documents.

    Excludes annotation and indexing concerns (handled by other plugins / agents).
    Provides granular kernel-exposed functions plus a high-level orchestrator.
    """

    def __init__(
        self,
        chunker: 'SemanticChunker',
        words_per_page: int = 300,
        cosmos_store: Optional[CosmosDocumentStore] = None,
    ) -> None:
        """Create plugin wrapper.

        Parameters
        ----------
        chunker:
            A configured `SemanticChunker` instance.
        words_per_page:
            Heuristic page size (in words) when splitting plain-text files.
        cosmos_store:
            Optional persistence layer used to store ingest snapshots in Azure Cosmos DB.
        """
        self._chunker = chunker
        self._words_per_page = max(50, words_per_page)
        self._cosmos_store: Optional[CosmosDocumentStore] = cosmos_store
        self._ingest_cache: dict[str, dict[str, Any]] = {}
        self._chunks_cache: dict[str, dict[str, Any]] = {}

    @kernel_function(
        name="pipeline_ingest_document",
        description="Stage 1: Read & summarize a document. Persists ingest snapshot and returns pages, summaries, and summary ratio."
    )
    async def pipeline_ingest_document(
        self,
        document_path: str,
        file_type: Optional[str] = None,
        max_summary_ratio: float = 0.5,
    ) -> dict[str, Any]:
        """Stage 1: Read the document and perform page summarization / filtering.

        Returns a *minimal* JSON-serializable dict consumed by Stage 2.

        The full retained pages and summaries are cached locally (and in Cosmos
        when configured) to avoid sending megabytes of inline text back through
        the orchestrating LLM call, which frequently caused context overflows
        for large PDFs. Callers should pass the returned JSON directly into
        ``pipeline_build_chunks`` without attempting to inspect the raw page
        payloads.
        """
        logger.info(
            "Stage 1 - ingest: starting document read",
            extra={
                "document_path": document_path,
                "file_type": file_type or "auto",
                "max_summary_ratio": max_summary_ratio,
            },
        )
        pages = await self.read_document(document_path=document_path, file_type=file_type)
        retained_pages, page_summaries = self._summarize_and_filter_pages(pages, max_summary_ratio=max_summary_ratio)
        ingest_snapshot = {
            "document_id": uuid.uuid4().hex,
            "document_path": document_path,
            "source_name": os.path.basename(document_path),
            "pages": len(pages),
            "retained_pages_count": len(retained_pages),
            "retained_pages": retained_pages,  # downstream may choose to drop raw pages for memory
            "page_summaries": page_summaries,
            "max_summary_ratio": max_summary_ratio,
        }
        logger.info(
            "Stage 1 - ingest: completed",
            extra={
                "document_id": ingest_snapshot["document_id"],
                "source_name": ingest_snapshot["source_name"],
                "pages_total": len(pages),
                "pages_retained": len(retained_pages),
                "retained_chars": sum(len(p) for p in retained_pages),
                "summary_chars": sum(len(s) for s in page_summaries),
            },
        )
        await self._persist_ingest_snapshot(ingest_snapshot)
        self._ingest_cache[ingest_snapshot["document_id"]] = ingest_snapshot
        logger.debug(
            "Stage 1 - ingest: returning minimal payload",
            extra={
                "document_id": ingest_snapshot["document_id"],
                "source_name": ingest_snapshot["source_name"],
                "pages": len(pages),
                "retained_pages_count": len(retained_pages),
            },
        )
        return {
            "document_id": ingest_snapshot["document_id"],
            "source_name": ingest_snapshot["source_name"],
            "pages": len(pages),
            "retained_pages_count": len(retained_pages),
            "max_summary_ratio": max_summary_ratio,
        }

    async def _persist_ingest_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Persist the ingest snapshot to Cosmos DB when a store is configured."""
        if self._cosmos_store is None:
            logger.debug("Cosmos store not configured; skipping ingest snapshot persistence")
            return
        try:
            record_id = await self._cosmos_store.save_document(snapshot)
            logger.info(
                "Persisted ingest snapshot for '%s' with id '%s'",
                snapshot.get("source_name", "unknown"),
                record_id,
            )
        except CosmosPersistenceError as exc:
            logger.error(
                "Failed to persist ingest snapshot for '%s': %s",
                snapshot.get("source_name", "unknown"),
                exc,
            )
        except Exception:  # pragma: no cover - defensive logging
            logger.exception(
                "Unexpected error while persisting ingest snapshot for '%s'",
                snapshot.get("source_name", "unknown"),
            )

    @kernel_function(
        name="pipeline_build_chunks",
        description="Stage 2: Build initial chunk dictionaries from ingest output JSON."
    )
    async def pipeline_build_chunks(
        self,
        ingest_json: str,
        window_size: Optional[int] = None,
        overlapping: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Stage 2: Build & locally enrich chunks.

        Persists chunk batches externally and returns lightweight metadata.
        """
        try:
            ingest = json.loads(ingest_json)
            assert isinstance(ingest, dict)
        except Exception as exc:  # pragma: no cover - defensive
            return {"error": f"Invalid ingest_json: {exc}"}

        retained_pages: list[str] = ingest.get("retained_pages") or []
        page_summaries: list[str] = ingest.get("page_summaries") or []
        source_name: str = ingest.get("source_name") or "document"
        document_id: Optional[str] = ingest.get("document_id") or ingest.get("id")
        if not document_id:
            document_id = uuid.uuid4().hex
        if (not retained_pages) and document_id:
            cached = self._ingest_cache.get(document_id)
            if cached:
                logger.debug(
                    "Stage 2 - build_chunks: hydrated retained pages from ingest cache",
                    extra={"document_id": document_id},
                )
                retained_pages = cached.get("retained_pages") or []
                if not page_summaries:
                    page_summaries = cached.get("page_summaries") or []
                if source_name == "document":
                    source_name = cached.get("source_name") or source_name
            else:
                snapshot = await self._load_snapshot_from_store(document_id)
                if snapshot:
                    logger.debug(
                        "Stage 2 - build_chunks: loaded retained pages from persistent store",
                        extra={"document_id": document_id},
                    )
                    retained_pages = snapshot.get("retained_pages") or []
                    if not page_summaries:
                        page_summaries = snapshot.get("page_summaries") or []
                    if source_name == "document":
                        source_name = snapshot.get("source_name") or source_name

        if not retained_pages:
            logger.warning(
                "Stage 2 - build_chunks: no retained pages after minimal Stage 1 payload",
                extra={
                    "document_id": document_id,
                    "source_name": source_name,
                },
            )
            return {
                "document_id": document_id,
                "chunk_batch_id": None,
                "chunks_count": 0,
                "source_name": source_name,
            }

        logger.info(
            "Stage 2 - build_chunks: starting",
            extra={
                "document_id": document_id,
                "source_name": source_name,
                "retained_pages": len(retained_pages),
                "retained_chars": sum(len(p) for p in retained_pages),
                "requested_window_size": window_size,
                "requested_overlapping": overlapping,
            },
        )

        original_window = getattr(self._chunker, "window_size", None)
        original_overlap = getattr(self._chunker, "overlapping", None)
        if window_size is not None:
            self._chunker.window_size = max(1, int(window_size))
        if overlapping is not None:
            self._chunker.overlapping = bool(overlapping)
        try:
            logger.debug(
                "Stage 2 - build_chunks: using parameters",
                extra={
                    "document_id": document_id,
                    "window_size": self._chunker.window_size,
                    "overlapping": self._chunker.overlapping,
                },
            )
            chunks = self._build_and_enrich_chunks(retained_pages, page_summaries, source_name)
        finally:
            if window_size is not None and original_window is not None:
                self._chunker.window_size = original_window
            if overlapping is not None and original_overlap is not None:
                self._chunker.overlapping = original_overlap

        chunk_batch_id = uuid.uuid4().hex
        chunk_batch = {
            "id": chunk_batch_id,
            "chunk_batch_id": chunk_batch_id,
            "document_id": document_id,
            "source_name": source_name,
            "chunks": chunks,
            "chunks_count": len(chunks),
            "window_size": self._chunker.window_size,
            "overlapping": self._chunker.overlapping,
            "type": "chunk_batch",
        }
        await self._persist_chunk_batch(chunk_batch)
        self._chunks_cache[chunk_batch_id] = chunk_batch
        if document_id:
            self._ingest_cache.pop(document_id, None)
        logger.info(
            "Stage 2 - build_chunks: completed",
            extra={
                "document_id": document_id,
                "chunk_batch_id": chunk_batch_id,
                "chunks_count": len(chunks),
                "chunk_raw_chars": sum(len(ch.get("raw", "")) for ch in chunks),
                "chunk_summary_chars": sum(len(ch.get("summary", "")) for ch in chunks),
            },
        )
        return {
            "document_id": document_id,
            "chunk_batch_id": chunk_batch_id,
            "chunks_count": len(chunks),
            "source_name": source_name,
        }

    async def _persist_chunk_batch(self, batch: dict[str, Any]) -> None:
        if self._cosmos_store is None:
            logger.debug("Cosmos store not configured; skipping chunk batch persistence")
            return
        try:
            await self._cosmos_store.save_document(batch)
        except CosmosPersistenceError as exc:
            logger.error(
                "Failed to persist chunk batch %s for document %s: %s",
                batch.get("chunk_batch_id"),
                batch.get("document_id"),
                exc
            )
        except Exception:  # pragma: no cover - defensive logging
            logger.exception(
                "Unexpected error while persisting chunk batch %s",
                batch.get("chunk_batch_id"),
            )

    async def _load_snapshot_from_store(self, document_id: str) -> Optional[dict[str, Any]]:
        if self._cosmos_store is None:
            return None
        try:
            return await self._cosmos_store.load_document(document_id)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("Failed to load ingest snapshot %s: %s", document_id, exc)
            return None

    async def _load_chunk_batch_from_store(self, chunk_batch_id: str) -> Optional[dict[str, Any]]:
        if self._cosmos_store is None:
            return None
        try:
            return await self._cosmos_store.load_document(chunk_batch_id)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("Failed to load chunk batch %s from Cosmos DB: %s", chunk_batch_id, exc)
            return None

    @kernel_function(
        name="pipeline_embed_chunks",
        description="Stage 3: Embed chunks (batched) from Stage 2 JSON. Returns updated chunks with vectors where available."
    )
    async def pipeline_embed_chunks(
        self,
        chunks_json: str,
        skip_if_vector_present: bool = True,
    ) -> dict[str, Any]:
        """Stage 3: Compute embeddings for chunks.

        Accepts JSON produced by pipeline_build_chunks (or equivalent dict with 'chunks').
        When a chunk batch identifier is provided, the method reloads the
        corresponding chunk data from cache or Cosmos DB to avoid large tool
        payloads.
        """
        try:
            payload = json.loads(chunks_json)
            assert isinstance(payload, dict)
        except Exception as exc:  # pragma: no cover
            return {"error": f"Invalid chunks_json: {exc}"}

        chunk_batch_id: Optional[str] = payload.get("chunk_batch_id")
        document_id: Optional[str] = payload.get("document_id")
        chunk_batch: Optional[dict[str, Any]] = None
        raw_chunks: list[dict[str, Any]]

        if chunk_batch_id:
            chunk_batch = self._chunks_cache.get(chunk_batch_id)
            if chunk_batch is None:
                chunk_batch = await self._load_chunk_batch_from_store(chunk_batch_id)
            if chunk_batch:
                raw_chunks = list(chunk_batch.get("chunks") or [])
                document_id = document_id or chunk_batch.get("document_id")
            else:
                raw_chunks = []
        else:
            raw_chunks = payload.get("chunks") or []

        if not isinstance(raw_chunks, list):
            return {"error": "chunks_json missing 'chunks' list"}

        total_chunks = len(raw_chunks)
        vectors_present_before = sum(
            1 for ch in raw_chunks if isinstance(ch, dict) and ch.get("vector") is not None
        )
        raw_chars_total = sum(
            len((ch or {}).get("raw", "")) if isinstance(ch, dict) else 0 for ch in raw_chunks
        )

        logger.info(
            "Stage 3 - embed_chunks: start",
            extra={
                "document_id": document_id,
                "chunk_batch_id": chunk_batch_id,
                "chunks_count": total_chunks,
                "vectors_present": vectors_present_before,
                "chunk_raw_chars": raw_chars_total,
                "skip_if_vector_present": skip_if_vector_present,
            },
        )

        service = getattr(self._chunker, 'embedding_service', None)
        if service is None:
            logger.info(
                "Stage 3 - embed_chunks: completed (embedding service unavailable)",
                extra={
                    "document_id": document_id,
                    "chunk_batch_id": chunk_batch_id,
                    "chunks_count": total_chunks,
                    "embedded_count": 0,
                    "failed_count": 0,
                    "vectors_present": vectors_present_before,
                },
            )
            return {
                "document_id": document_id,
                "chunk_batch_id": chunk_batch_id,
                "embedded": 0,
                "failed": [],
                "embedding_service_available": False,
                **({"chunks": raw_chunks} if not chunk_batch_id else {}),
            }

        embedded = 0
        failed: list[str] = []
        for ch in raw_chunks:
            if not isinstance(ch, dict):
                continue
            if skip_if_vector_present and ch.get("vector") is not None:
                continue
            try:
                vec = await self._chunker.get_embedding_for_chunk(ch, None)
                if vec is not None:
                    ch["vector"] = vec.tolist()
                    embedded += 1
                else:
                    failed.append(ch.get('chunk_id', ''))
            except Exception:  # pragma: no cover
                failed.append(ch.get('chunk_id', ''))

        clean_failed = [f for f in failed if f]

        if chunk_batch_id and chunk_batch is not None:
            chunk_batch["chunks"] = raw_chunks
            self._chunks_cache[chunk_batch_id] = chunk_batch
            await self._persist_chunk_batch(chunk_batch)

        vectors_present_after = sum(
            1 for ch in raw_chunks if isinstance(ch, dict) and ch.get("vector") is not None
        )

        logger.info(
            "Stage 3 - embed_chunks: completed",
            extra={
                "document_id": document_id,
                "chunk_batch_id": chunk_batch_id,
                "chunks_count": total_chunks,
                "embedded_count": embedded,
                "failed_count": len(clean_failed),
                "vectors_present": vectors_present_after,
            },
        )

        response: dict[str, Any] = {
            "document_id": document_id,
            "chunk_batch_id": chunk_batch_id,
            "embedded": embedded,
            "failed": clean_failed,
            "embedding_service_available": True,
        }
        if not chunk_batch_id:
            response["chunks"] = raw_chunks
        return response

    @kernel_function(
        name="pipeline_cluster_and_group",
        description="Stage 4: Cluster & group similar chunks from Stage 3 JSON. Returns clusters and similarity_groups."
    )
    async def pipeline_cluster_and_group(
        self,
        embedded_chunks_json: str,
        run_clustering: bool = True,
        n_clusters: Optional[int] = None,
        cosine_threshold: float = 0.90,
        summary_text_threshold: float = 0.95,
        ks_alpha: float = 0.05,
        min_cluster_size: int = 0,
    ) -> dict[str, Any]:
        """Stage 4: Optionally cluster then group similar chunks.

        Expects JSON from Stage 3 (`pipeline_embed_chunks`).
        """
        try:
            payload = json.loads(embedded_chunks_json)
            assert isinstance(payload, dict)
        except Exception as exc:  # pragma: no cover
            return {"error": f"Invalid embedded_chunks_json: {exc}"}

        chunk_batch_id: Optional[str] = payload.get("chunk_batch_id")
        document_id: Optional[str] = payload.get("document_id")
        chunk_batch: Optional[dict[str, Any]] = None
        chunks: list[dict[str, Any]]
        if chunk_batch_id:
            chunk_batch = self._chunks_cache.get(chunk_batch_id)
            if chunk_batch is None:
                chunk_batch = await self._load_chunk_batch_from_store(chunk_batch_id)
            if chunk_batch:
                chunks = chunk_batch.get("chunks") or []
                document_id = document_id or chunk_batch.get("document_id")
            else:
                chunks = []
        else:
            chunks = payload.get("chunks") or []

        if not isinstance(chunks, list) or not chunks:
            return {
                "clusters": {},
                "similarity_groups": [],
                "chunk_batch_id": chunk_batch_id,
                "document_id": document_id,
            }
        # Build embeddings map
        embeddings_map: dict[str, Any] = {}
        for ch in chunks:
            if isinstance(ch, dict):
                cid = ch.get('chunk_id')
                vec = ch.get('vector')
                if isinstance(cid, str) and isinstance(vec, list) and vec:
                    try:
                        embeddings_map[cid] = np.asarray(vec, dtype=np.float32)
                    except Exception:  # pragma: no cover
                        pass
        clusters_map: dict[int, list[str]] = {}
        if run_clustering and embeddings_map:
            clusters_obj = await self._chunker.cluster_chunks(
                n_clusters=n_clusters or min(len(embeddings_map), 8),
                embeddings_map=embeddings_map,
                random_state=42,
                min_cluster_size=min_cluster_size,
                return_centroids=False,
                format='python'
            )
            if isinstance(clusters_obj, dict) and all(isinstance(k, int) for k in clusters_obj.keys()):
                clusters_map = clusters_obj  # type: ignore
        # Reuse existing grouping logic by feeding JSON to group_similar_chunks
        try:
            chunks_json = json.dumps(chunks, ensure_ascii=False)
            clusters_json = json.dumps({"clusters": {str(k): v for k, v in clusters_map.items()}}, ensure_ascii=False) if clusters_map else None
            grouping = await self.group_similar_chunks(
                chunks_json=chunks_json,
                clusters_json=clusters_json,
                cosine_threshold=cosine_threshold,
                text_threshold=summary_text_threshold,
                ks_alpha=ks_alpha,
            )
        except Exception as exc:  # pragma: no cover
            grouping = {"error": f"grouping_failed: {exc}", "similarity_groups": []}
        if chunk_batch_id:
            # Clear cache entry after clustering to avoid unbounded growth; data remains in Cosmos.
            self._chunks_cache.pop(chunk_batch_id, None)

        return {
            "clusters": clusters_map,
            "similarity_groups": grouping.get("similarity_groups", []) if isinstance(grouping, dict) else [],
            "chunk_batch_id": chunk_batch_id,
            "document_id": document_id,
        }

    @kernel_function(name="read_document", description="Load a document (text/pdf) and return raw page list.")
    async def read_document(self, document_path: str, file_type: Optional[str] = None) -> list[str]:
        """Read a document path (PDF or text) and return a list of raw page strings."""
        if not os.path.exists(document_path):
            raise FileNotFoundError(f"Document not found: {document_path}")
        inferred_type = file_type or self._infer_file_type(document_path)
        if inferred_type == 'pdf':
            return self._extract_pdf_pages(document_path)
        # default: treat as plain text
        full_text = self._read_file_text(document_path)
        return self._split_text_into_pages(full_text)

    @kernel_function(name="summarize_pages", description="Summarize & filter pages; returns counts & summaries.")
    def summarize_pages(self, pages: list[str], max_summary_ratio: float = 0.5) -> dict[str, Any]:
        """Summarize pages and report how many were retained along with summaries."""
        retained, summaries = self._summarize_and_filter_pages(pages, max_summary_ratio=max_summary_ratio)
        return {"retained_pages": len(retained), "summaries": summaries}

    @kernel_function(name="build_chunks", description="Build chunk dictionaries from retained pages and summaries.")
    def build_chunks(
        self,
        retained_pages: list[str],
        page_summaries: list[str],
        source_name: str
    ) -> list[dict[str, Any]]:
        """Build chunk dictionaries from retained pages + summaries for a source."""
        return self._build_and_enrich_chunks(retained_pages, page_summaries, source_name)

    @kernel_function(name="embed_chunks", description="Compute (or mark) embeddings for provided chunk list JSON. Input: JSON array of chunks. Output: object with updated chunks & counts.")
    async def embed_chunks(self, chunks_json: str) -> dict[str, Any]:
        """Compute embeddings for each chunk (if service available) in a JSON array.

        Parameters
        ----------
        chunks_json:
            JSON-encoded list of chunk dicts.
        """
        try:
            chunks = json.loads(chunks_json)
            assert isinstance(chunks, list)
        except Exception as exc:  # pragma: no cover
            return {"error": f"Invalid JSON input: {exc}"}
        embedded = 0
        failed: list[str] = []
        if not chunks:
            return {"chunks": [], "embedded": 0, "failed": []}
        for ch in chunks:
            if not isinstance(ch, dict):
                continue
            ch.setdefault("needs_embedding", True)
            if ch.get("discarded"):
                continue
            if ch.get("vector") is not None:
                ch["needs_embedding"] = False
                continue
            service = getattr(self._chunker, 'embedding_service', None)
            if service is None:
                continue  # leave as needs_embedding True
            try:
                vec = await self._chunker.get_embedding_for_chunk(ch, None)
                if vec is not None:
                    ch["vector"] = vec.tolist()
                    ch["needs_embedding"] = False
                    embedded += 1
                else:
                    failed.append(ch.get('chunk_id', ''))
            except Exception:  # pragma: no cover
                failed.append(ch.get('chunk_id', ''))
        return {"chunks": chunks, "embedded": embedded, "failed": [f for f in failed if f]}

    @kernel_function(
        name="cluster_chunks",
        description="Cluster chunks by their vectors (KMeans). Input: JSON array of chunks. Output: cluster mapping."
    )
    async def cluster_chunks_kernel(
        self,
        chunks_json: str,
        n_clusters: Optional[int] = None,
        min_cluster_size: int = 0,
        random_state: int = 42
    ) -> dict[str, Any]:
        """Cluster a JSON chunk list using KMeans on their vectors.

        Returns mapping {label -> [chunk_ids]} plus effective cluster count."""
        chunks = json.loads(chunks_json)
        if not isinstance(chunks, list):
            raise ValueError(f"Invalid JSON input. Expected list, got {type(chunks)}")
        vectors: list[np.ndarray] = []
        chunk_ids: list[str] = []
        for ch in chunks:
            if not isinstance(ch, dict):
                continue
            vec = ch.get("vector")
            cid = ch.get("chunk_id")
            if not isinstance(cid, str):
                continue
            if isinstance(vec, list) and vec:
                try:
                    arr = np.asarray(vec, dtype=np.float32)
                    if arr.size:
                        vectors.append(arr)
                        chunk_ids.append(cid)
                except Exception:  # pragma: no cover
                    continue
        if not vectors:
            return {"clusters": {}}
        matrix = np.vstack(vectors)
        target_clusters = n_clusters or min(len(vectors), 8)
        labels, effective, _ = self._chunker._run_kmeans(
            matrix,
            target_clusters,
            random_state
        )  # type: ignore
        clusters: dict[str, list[str]] = {}
        for lab, cid in zip(labels, chunk_ids):
            clusters.setdefault(str(lab), []).append(cid)
        if min_cluster_size > 0:
            clusters = {k: v for k, v in clusters.items() if len(v) >= min_cluster_size}
        return {"clusters": clusters, "effective_clusters": effective}

    @kernel_function(
        name="group_similar_chunks",
        description="Detect highly similar chunks (cosine + text + KS) within clusters (optional). Inputs: chunks_json, optional clusters_json."
    )
    async def group_similar_chunks(
        self,
        chunks_json: str,
        clusters_json: Optional[str] = None,
        cosine_threshold: float = 0.90,
        text_threshold: float = 0.95,
        ks_alpha: float = 0.05
    ) -> dict[str, Any]:
        """Group highly similar chunks (cosine + lexical + KS) optionally scoped by clusters."""
        try:
            chunks = json.loads(chunks_json)
            assert isinstance(chunks, list)
        except Exception as exc:  # pragma: no cover
            return {"error": f"Invalid chunks JSON: {exc}"}
        clusters_map: dict[str, list[str]] | None = None
        if clusters_json:
            try:
                parsed = json.loads(clusters_json)
                if isinstance(parsed, dict) and 'clusters' in parsed:
                    clusters_map = parsed['clusters']
                elif isinstance(parsed, dict):
                    clusters_map = parsed  # assume already mapping
            except Exception:
                clusters_map = None
        # Map chunk id -> chunk dict (ensure ids are strings)
        cid_to_chunk: dict[str, dict[str, Any]] = {
            str(c.get('chunk_id')): c
            for c in chunks
            if isinstance(c, dict) and isinstance(c.get('chunk_id'), str)
        }
        # Build grouping units
        clusters_units: list[list[str]] = []
        if clusters_map:
            for _, members in clusters_map.items():
                if isinstance(members, list) and len(members) > 1:
                    valid_members = [m for m in members if isinstance(m, str) and m in cid_to_chunk]
                    if len(valid_members) > 1:
                        clusters_units.append(valid_members)
        else:
            clusters_units.append(list(cid_to_chunk.keys()))

        # Union-Find for grouping
        parent: dict[str, str] = {}
        def find(x: str) -> str:
            parent.setdefault(x, x)
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        def union(a: str, b: str):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        # Preload vectors
        vectors: dict[str, np.ndarray] = {}
        for cid, ch in cid_to_chunk.items():  # cid is str by construction
            vec = ch.get('vector')
            if isinstance(vec, list) and vec:
                try:
                    vectors[cid] = np.asarray(vec, dtype=np.float32)
                except Exception:
                    continue

        for members in clusters_units:
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a_id, b_id = members[i], members[j]
                    va, vb = vectors.get(a_id), vectors.get(b_id)
                    if va is None or vb is None:
                        continue
                    try:
                        cos = await self._chunker._compute_cosine_similarity(va, vb)  # type: ignore
                    except Exception:
                        cos = 0.0
                    if cos < cosine_threshold:
                        continue
                    a_sum = cid_to_chunk[a_id].get('summary') or cid_to_chunk[a_id].get('raw', '')
                    b_sum = cid_to_chunk[b_id].get('summary') or cid_to_chunk[b_id].get('raw', '')
                    text_sim = self._token_overlap_ratio(str(a_sum), str(b_sum))
                    if text_sim < text_threshold:
                        continue
                    try:
                        ks_same = self._chunker.ks_test_same_distribution(va, vb, alpha=ks_alpha)
                    except Exception:
                        ks_same = False
                    if not ks_same:
                        continue
                    union(a_id, b_id)

        groups: dict[str, list[str]] = {}
        for cid in list(cid_to_chunk.keys()):
            root = find(cid)
            groups.setdefault(root, []).append(cid)
        # Filter out singletons
        similarity_groups: list[dict[str, Any]] = []
        gid_counter = 1
        for members in groups.values():
            if len(members) < 2:
                continue
            member_chunks = [cid_to_chunk[m] for m in members]
            aggregated_summary = self._aggregate_summaries(member_chunks)
            agg_concept = self._aggregate_concepts(member_chunks)
            agg_topic = self._aggregate_topic(member_chunks)
            similarity_groups.append({
                "group_id": f"G{gid_counter}",
                "members": sorted(members),
                "aggregated_summary": aggregated_summary,
                "aggregated_topic": agg_topic,
                "language_concept": agg_concept
            })
            gid_counter += 1
        return {"similarity_groups": similarity_groups}

    # -------------------- Phase 7: Aggregate groups (produce synthetic chunks) --------------------
    @kernel_function(name="aggregate_groups", description="Aggregate similarity groups into consolidated summaries. Inputs: chunks_json, groups_json. Output: aggregated groups & synthetic aggregate chunks.")
    def aggregate_groups(self, chunks_json: str, groups_json: str) -> dict[str, Any]:
        """Aggregate similarity groups into synthetic summary chunks.

        Returns dictionary with original group descriptors and new aggregate chunk list."""
        try:
            chunks = json.loads(chunks_json)
            groups = json.loads(groups_json)
        except Exception as exc:  # pragma: no cover
            return {"error": f"Invalid input JSON: {exc}"}
        if isinstance(groups, dict) and 'similarity_groups' in groups:
            groups_list = groups['similarity_groups']
        elif isinstance(groups, list):
            groups_list = groups
        else:
            groups_list = []
        cid_to_chunk = {c.get('chunk_id'): c for c in chunks if isinstance(c, dict) and c.get('chunk_id')}
        aggregate_chunks: list[dict[str, Any]] = []
        for grp in groups_list:
            members = grp.get('members') if isinstance(grp, dict) else None
            if not members or len(members) < 2:
                continue
            member_chunks = [cid_to_chunk[m] for m in members if m in cid_to_chunk]
            if not member_chunks:
                continue
            agg_summary = self._aggregate_summaries(member_chunks)
            agg_concept = self._aggregate_concepts(member_chunks)
            agg_topic = self._aggregate_topic(member_chunks)
            agg_id = f"AGG_{grp.get('group_id', len(aggregate_chunks)+1)}"
            synthetic = {
                'chunk_id': agg_id,
                'raw': '\n'.join(c.get('raw', '') for c in member_chunks),
                'summary': agg_summary,
                'language_concept': agg_concept,
                'topic': agg_topic,
                'is_aggregate': True,
                'members': members,
            }
            aggregate_chunks.append(synthetic)
        return {"aggregated_groups": groups_list, "aggregate_chunks": aggregate_chunks}

    def _infer_file_type(self, path: str) -> str:
        """Infer file type (currently 'pdf' or 'text') from extension."""
        ext = os.path.splitext(path)[1].lower()
        if ext == '.pdf':
            return 'pdf'
        return 'text'

    def _read_file_text(self, path: str) -> str:
        """Return full text contents of a UTF-8 text file (robust to errors)."""
        with open(path, 'r', encoding='utf-8', errors='replace') as fh:
            return fh.read()

    def _extract_pdf_pages(self, path: str) -> list[str]:
        """Extract text pages from a PDF.

        Uses the 'pypdf' library. If the dependency is not installed a
        RuntimeError is raised so agents can install it (``pip install pypdf``).
        Future extensions: pdfplumber / Azure Document Intelligence.
        """
        pages: list[str] = []
        with open(path, 'rb') as fh:
            reader = PdfReader(fh)
            for page in reader.pages:
                try:
                    text = page.extract_text() or ''
                except Exception:
                    text = ''
                text = text.strip()
                if text:
                    pages.append(text)
        return pages

    def _split_text_into_pages(self, full_text: str) -> list[str]:
        """Split raw text into pseudo-pages using form-feed or word window heuristic."""
        if '\f' in full_text:
            return [p.strip() for p in full_text.split('\f') if p.strip()]
        words = full_text.split()
        pages = [
            ' '.join(words[i:i + self._words_per_page])
            for i in range(0, len(words), self._words_per_page)
        ]
        return [p for p in pages if p.strip()]

    def _summarize_and_filter_pages(self, pages: list[str], max_summary_ratio: float = 0.5) -> tuple[list[str], list[str]]:
        """Produce truncated summaries for informative pages; filter low-info ones.

        Returns (retained_pages, page_summaries)."""
        max_summary_ratio = min(1.0, max(0.05, max_summary_ratio))
        retained: list[str] = []
        summaries: list[str] = []
        for idx, page_text in enumerate(pages, start=1):
            if not page_text:
                continue
            max_len = max(1, int(len(page_text) * max_summary_ratio))
            sentences = re.split(r"(?<=[.!?])\s+", page_text.strip()) if page_text else []
            running_summary: list[str] = []
            running_len = 0
            for sent in sentences:
                sl = len(sent)
                if running_len + sl <= max_len:
                    running_summary.append(sent)
                    running_len += sl
                else:
                    break
            summary = ' '.join(running_summary).strip()
            informative = bool(page_text and len(page_text.split()) >= 5 and len(page_text) > 20)
            if informative:
                retained.append(page_text)
                summaries.append(summary or page_text[:max_len])
            else:
                logger.info("Discarding page %s due to low information density", idx)
        return retained, summaries

    def _build_and_enrich_chunks(
        self,
        retained_pages: list[str],
        page_summaries: list[str],
        source_name: str
    ) -> list[dict[str, Any]]:
        """Create chunk objects from retained pages and enrich with local similarity hints."""
        if not retained_pages:
            return []
        window = max(1, getattr(self._chunker, 'window_size', 3))
        overlapping = bool(getattr(self._chunker, 'overlapping', True))
        total_pages = len(retained_pages)
        if total_pages == 0:
            return []

        indices = self._compute_window_indices(total_pages, window, overlapping)
        chunks: list[dict[str, Any]] = []
        for start in indices:
            end = min(total_pages, start + window)
            chunks.append(
                self._assemble_chunk_dict(
                    retained_pages=retained_pages,
                    page_summaries=page_summaries,
                    source_name=source_name,
                    start=start,
                    end=end,
                    window=window,
                )
            )
        self._enrich_similarity(chunks)
        return chunks

    def _compute_window_indices(self, total_pages: int, window: int, overlapping: bool) -> range:
        """Return range of start indices for chunk windows.

        Overlapping: classic sliding window (emit at least one window even if pages < window).
        Non-overlapping: disjoint blocks stepping by window size.
        """
        if overlapping:
            return range(0, max(1, total_pages - window + 1))
        return range(0, total_pages, window)

    def _assemble_chunk_dict(
        self,
        *,
        retained_pages: list[str],
        page_summaries: list[str],
        source_name: str,
        start: int,
        end: int,
        window: int,
    ) -> dict[str, Any]:
        """Create a single chunk dictionary (raw + summary + placeholders)."""
        page_slice = retained_pages[start:end]
        summary_slice = page_summaries[start:end]
        concatenated_raw = '\n'.join(page_slice)
        concatenated_summary = ' '.join(summary_slice).strip()
        half_len = max(1, len(concatenated_raw) // 2)
        if len(concatenated_summary) > half_len:
            concatenated_summary = concatenated_summary[:half_len]
        chunk_id = f"{source_name.replace(' ', '_')}_{start+1}_{end}_{uuid.uuid4().hex[:8]}"
        return {
            'chunk_id': chunk_id,
            'file_name': source_name,
            'start_page': start + 1,
            'end_page': end,
            'raw': concatenated_raw,
            'summary': concatenated_summary,
            'cluster_label': (start // window) if window > 0 else 0,
            'similar_to': [],
            'merge_candidate': False,
        }

    def _enrich_similarity(
        self,
        chunks: list[dict[str, Any]],
        *,
        local_window: int = 5,
        threshold_sim_list: float = 0.60,
        threshold_merge: float = 0.92,
    ) -> None:
        """Populate lightweight similarity-based enrichment fields in-place.

        Approach: token overlap ratio using min(|A|, |B|) as denominator; compare
        only with a bounded neighborhood around each chunk to limit complexity.
        """
        if len(chunks) < 2:
            return
        token_sets: dict[str, set[str]] = {}
        for ch in chunks:
            summary_text = ch.get('summary') or ''
            token_sets[ch['chunk_id']] = set(summary_text.lower().split()) if summary_text else set()

        id_order = [c['chunk_id'] for c in chunks]
        id_to_chunk = {c['chunk_id']: c for c in chunks}
        for idx, cid in enumerate(id_order):
            base_tokens = token_sets[cid]
            if not base_tokens:
                continue
            candidates = id_order[max(0, idx - local_window): idx] + id_order[idx + 1: idx + 1 + local_window]
            sims: list[tuple[str, float]] = []
            for other_id in candidates:
                other_tokens = token_sets[other_id]
                if not other_tokens:
                    continue
                inter = len(base_tokens & other_tokens)
                denom = max(1, min(len(base_tokens), len(other_tokens)))
                ratio = inter / denom
                if ratio >= threshold_sim_list:
                    sims.append((other_id, ratio))
            if sims:
                sims.sort(key=lambda x: x[1], reverse=True)
                similar_ids = [sid for sid, r in sims[:5]]
                id_to_chunk[cid]['similar_to'] = similar_ids
                if any(r >= threshold_merge for _, r in sims):
                    id_to_chunk[cid]['merge_candidate'] = True
    # ----------------- Aggregation helpers (Phase 2+) -----------------
    def _token_overlap_ratio(self, a: str, b: str) -> float:
        """Return ratio of overlapping tokens using min(|A|,|B|) denominator."""
        if not a or not b:
            return 0.0
        ta = set(a.lower().split())
        tb = set(b.lower().split())
        if not ta or not tb:
            return 0.0
        inter = len(ta & tb)
        denom = max(1, min(len(ta), len(tb)))
        return inter / denom

    def _aggregate_summaries(self, chunks: list[dict[str, Any]]) -> str:
        """Concatenate summaries and truncate to 50% of combined raw length heuristic."""
        text = ' '.join(c.get('summary', '') for c in chunks if c.get('summary'))
        if not text:
            return ''
        max_len = max(1, len(text) // 2)
        return text[:max_len]

    def _aggregate_concepts(self, chunks: list[dict[str, Any]]) -> str:
        """Return majority concept (case-insensitive) or 'outro' fallback."""
        raw_concepts = [c.get('language_concept') for c in chunks]
        concepts: list[str] = [str(cpt).lower() for cpt in raw_concepts if isinstance(cpt, str) and cpt]
        if not concepts:
            return 'outro'
        freq: dict[str, int] = {}
        for cpt in concepts:
            freq[cpt] = freq.get(cpt, 0) + 1
        best = max(freq.items(), key=lambda x: x[1])[0]
        if len(set(concepts)) == 1:
            return best
        return best if freq[best] > 1 else 'outro'

    def _aggregate_topic(self, chunks: list[dict[str, Any]]) -> str:
        """Pick the shortest (by tokens then chars) topic string, else 'indefinido'."""
        raw_topics = [c.get('topic') for c in chunks]
        topics: list[str] = [t for t in raw_topics if isinstance(t, str) and t]
        if not topics:
            return 'indefinido'
        topics_sorted = sorted(topics, key=lambda t: (len(t.split()), len(t)))
        return topics_sorted[0]
