from __future__ import annotations

"""Stage one: orchestrates model-driven aggregation of instructional chunks."""

import json
import logging
import uuid
from dataclasses import dataclass
from string import Template
from typing import Iterable, List

import semantic_kernel as sk
from azure.core.exceptions import HttpResponseError
from azure.identity import DefaultAzureCredential
from pydantic import Field, ValidationError
from semantic_kernel.agents import AgentThread, ChatCompletionAgent
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.exceptions import AgentInvokeException
from semantic_kernel.functions.kernel_arguments import KernelArguments
from semantic_kernel.kernel_pydantic import KernelBaseModel

from src.config.settings import AppSettings
from src.domain.models import AggregatedChunk as DomainAggregatedChunk
from src.ingest_data.document_reader import PageSlice

logger = logging.getLogger(__name__)

MAX_PAGES_PER_PROMPT = 10
MAX_CONTEXT_CHUNKS = 6
MAX_PAGE_CHARS = 4000
_COGNITIVE_SCOPE = "https://cognitiveservices.azure.com/.default"

MODEL_SYSTEM_PROMPT = (
    "Você é responsável por estruturar chunks instrutivos de língua indígena.\n"
    "Você receberá textos que contém regras ortográficas de línguas não mapeadas e deverá elaborar instruções para a criação de textos nesta língua.\n"
    "Tarefas principais:\n"
    "1. Leia páginas sequenciais de um PDF.\n"
    "2. Leve em consideração chunks existentes (mesmo chunkId e resumo).\n"
    "3. Reaproveite chunks quando houver continuidade lógica explícita; caso contrário crie um novo chunk.\n"
    '4. Cada chunk deve ser didático, explicar "como" realizar a instrução na língua, e trazer apenas conteúdo sequencial coerente.\n'
    "5. Use apenas as categorias: SINTAXE, SEMANTICA, ORTOGRAFIA, MORFOLOGIA, MORFOSINTAXE, LEXICO, LEXICOGRÁFICO.\n"
    "6. Quando o conteúdo apresentar versões bilíngues, seu sumário deve apresentar os pares de palavras nas duas línguas. Caso a segunda língua não seja português, traduza-a para o português. Neste caso, a classificação é 'LEXICO'.\n"
    "7. Sempre gere JSON puro conforme o formato informado.\n"
    "Formato:\n"
    "{\n"
    '  "chunks": [\n'
    "    {\n"
    '      "chunkId": "uuid4",\n'
    '      "chunkTopic": ["SINTAXE"],\n'
    '      "chunkFiles": ["arquivo.pdf"],\n'
    '      "chunkSummary": "resumo instrucional",\n'
    '      "chunkContent": "texto instrutivo"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Regras adicionais:\n"
    "- Não crie resumo vazio.\n"
    '- Se a página não tiver instrução clara, resuma declarativamente mas mantenha a orientação de "como" fazer.\n'
    "- Nunca inclua comentários fora do JSON.\n"
)


class ModelAggregatedChunk(KernelBaseModel):
    chunkId: str | None = None
    chunkTopic: List[str] = Field(default_factory=list)
    chunkFiles: List[str] = Field(default_factory=list)
    chunkSummary: str = ""
    chunkContent: str = ""


class AggregatedChunk(KernelBaseModel):
    chunks: List[ModelAggregatedChunk] = Field(default_factory=list)


def _extract_json_payload(raw: str) -> str | None:
    """Return the first JSON object/array embedded in the given text."""

    stripped = raw.strip()
    if not stripped:
        return None

    decoder = json.JSONDecoder()
    for start, char in enumerate(stripped):
        if char not in "[{":
            continue
        try:
            _, end = decoder.raw_decode(stripped[start:])
        except json.JSONDecodeError:
            continue
        return stripped[start : start + end]

    return None


@dataclass
class ChunkingRequest:
    file_name: str
    pages: List[PageSlice]
    context_chunks: List[DomainAggregatedChunk]
    language: str


class ChunkingModelClient:
    """Wrapper around Semantic Kernel chat agent to propose aggregated chunks."""

    def __init__(self, settings: AppSettings) -> None:
        endpoint = settings.foundry.openai_endpoint or settings.foundry.foundry_endpoint
        if not endpoint:
            raise RuntimeError("Azure OpenAI endpoint not configured")
        if not settings.foundry.chat_model:
            raise RuntimeError("Azure OpenAI chat model not configured")
        credential = DefaultAzureCredential()

        def _provide_ad_token() -> str:
            try:
                return credential.get_token(_COGNITIVE_SCOPE).token
            except (
                Exception
            ) as exc:  # pragma: no cover - credential failures depend on env
                logger.error("Failed to acquire Azure AD token: %s", exc)
                raise

        kernel = sk.Kernel()
        kernel.add_service(
            AzureChatCompletion(
                service_id="chunking",
                endpoint=endpoint,
                deployment_name=settings.foundry.chat_model,
                credential=credential,
                ad_token_provider=_provide_ad_token,
            )
        )
        settings_prompt = kernel.get_prompt_execution_settings_from_service_id(
            service_id="chunking"
        )
        settings_prompt.function_choice_behavior = FunctionChoiceBehavior.Auto()
        settings_prompt.response_format = AggregatedChunk  # type: ignore[attr-defined]
        self._agent = ChatCompletionAgent(
            kernel=kernel,
            name="chunking_agent",
            description="Agrupa conteúdos instrutivos",
            instructions=MODEL_SYSTEM_PROMPT,
            arguments=KernelArguments(settings=settings_prompt),
        )

    async def propose_chunks(
        self, request: ChunkingRequest
    ) -> List[DomainAggregatedChunk]:
        existing_payload = [
            {
                "chunkId": c.chunk_id,
                "chunkSummary": c.chunk_summary,
                "chunkTopic": c.chunk_topic,
                "language": c.language,
                "chunkContentSnippet": c.chunk_content[:600],
            }
            for c in request.context_chunks[-MAX_CONTEXT_CHUNKS:]
        ]
        pages_payload = [
            {
                "page": page.number,
                "text": (page.text or "")[:MAX_PAGE_CHARS],
            }
            for page in request.pages
        ]
        prompt = Template(
            "Arquivo: ${file}\n"
            "Idioma-alvo: ${language}\n"
            "Chunks de referência (mesma língua): ${existing}\n"
            "Páginas novas: ${pages}\n"
            "Instrua somente em JSON conforme o formato.\n"
        ).safe_substitute(
            file=request.file_name,
            language=request.language,
            existing=json.dumps(existing_payload, ensure_ascii=False),
            pages=json.dumps(pages_payload, ensure_ascii=False),
        )

        gathered = ""
        last_thread: AgentThread | None = None
        try:
            async for item in self._agent.invoke(messages=[prompt]):  # type: ignore[arg-type]
                message = item.message
                if message and message.content:
                    gathered += message.content
                last_thread = item.thread
        except (
            ValueError,
            RuntimeError,
            AgentInvokeException,
            HttpResponseError,
        ) as exc:  # pragma: no cover
            logger.error("Chunking agent failure: %s", exc)
        finally:
            if last_thread is not None:
                try:
                    await last_thread.delete()
                except AgentInvokeException:  # pragma: no cover
                    pass

        normalized = gathered.strip()
        if not normalized:
            return []

        payload = _extract_json_payload(normalized)
        if payload is None:
            logger.error("Agent response missing JSON payload: %.200s", normalized)
            return []

        if payload != normalized:
            logger.warning(
                "Agent response contained extra text; extracted JSON payload"
            )

        try:
            structured = AggregatedChunk.model_validate_json(payload)
        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError,
        ) as exc:  # pragma: no cover
            logger.error("Invalid JSON from agent payload: %s", exc)
            return []

        chunks: List[DomainAggregatedChunk] = []
        for raw in structured.chunks:
            chunk_id = raw.chunkId or uuid.uuid4().hex
            chunk = DomainAggregatedChunk(
                chunk_id=chunk_id,
                chunk_topic=list(raw.chunkTopic or []),
                chunk_files=list(raw.chunkFiles or [request.file_name]),
                chunk_summary=raw.chunkSummary or "",
                chunk_content=raw.chunkContent or "",
                language=request.language,
            )
            chunk.ensure_topic_invariants()
            if request.file_name not in chunk.chunk_files:
                chunk.chunk_files.append(request.file_name)
            chunks.append(chunk)
        return chunks


class InstructionalChunkSynthesizer:
    """Applies continuity rules and validates chunk output."""

    def __init__(self, model_client: ChunkingModelClient) -> None:
        self._model_client = model_client

    async def synthesize(
        self,
        file_name: str,
        pages: Iterable[PageSlice],
        existing: List[DomainAggregatedChunk],
        *,
        language: str,
    ) -> List[DomainAggregatedChunk]:
        page_list = list(pages)
        if not page_list:
            return []

        language_history = [
            c for c in existing if not language or c.language == language
        ]
        produced: List[DomainAggregatedChunk] = []
        for start in range(0, len(page_list), MAX_PAGES_PER_PROMPT):
            batch = page_list[start : start + MAX_PAGES_PER_PROMPT]
            if not batch:
                continue
            context = self._select_context(language_history)
            request = ChunkingRequest(
                file_name=file_name,
                pages=batch,
                context_chunks=context,
                language=language,
            )
            new_chunks = await self._model_client.propose_chunks(request)
            validated: List[DomainAggregatedChunk] = []
            for chunk in new_chunks:
                if not chunk.chunk_summary or not chunk.chunk_content:
                    continue
                if not chunk.chunk_topic:
                    chunk.chunk_topic = ["SEMANTICA"]
                chunk.ensure_topic_invariants()
                validated.append(chunk)
            consolidated = self._enforce_continuity(
                validated, language_history, existing
            )
            for chunk in consolidated:
                chunk.language = language
            produced.extend(consolidated)
        return produced

    def _select_context(
        self, history: List[DomainAggregatedChunk]
    ) -> List[DomainAggregatedChunk]:
        if not history:
            return []
        topics_seen: set[tuple[str, ...]] = set()
        selected: list[DomainAggregatedChunk] = []
        for chunk in reversed(history):
            key = tuple(chunk.chunk_topic)
            if key in topics_seen:
                continue
            topics_seen.add(key)
            selected.append(chunk)
            if len(selected) >= MAX_CONTEXT_CHUNKS:
                break
        return list(reversed(selected))

    def _enforce_continuity(
        self,
        new_chunks: List[DomainAggregatedChunk],
        history: List[DomainAggregatedChunk],
        global_existing: List[DomainAggregatedChunk],
    ) -> List[DomainAggregatedChunk]:
        if not new_chunks:
            return []
        consolidated: List[DomainAggregatedChunk] = []
        for chunk in new_chunks:
            if history and self._is_continuation(chunk, history[-1]):
                merged = self._merge(history[-1], chunk)
                consolidated.append(merged)
            else:
                history.append(chunk)
                global_existing.append(chunk)
                consolidated.append(chunk)
        return consolidated

    def _is_continuation(
        self, candidate: DomainAggregatedChunk, previous: DomainAggregatedChunk
    ) -> bool:
        overlapping = bool(
            set(candidate.chunk_topic).intersection(previous.chunk_topic)
        )
        has_instruction = (
            candidate.chunk_content.lower().startswith("continu")
            or "passo" in candidate.chunk_content.lower()
        )
        return overlapping and has_instruction

    def _merge(
        self, base: DomainAggregatedChunk, extension: DomainAggregatedChunk
    ) -> DomainAggregatedChunk:
        base.chunk_content = (
            base.chunk_content.rstrip() + "\n" + extension.chunk_content.lstrip()
        )
        base.chunk_summary = (
            base.chunk_summary.rstrip(".") + "; " + extension.chunk_summary.lstrip()
        )
        base.chunk_files = list({*base.chunk_files, *extension.chunk_files})
        base.chunk_topic = list({*base.chunk_topic, *extension.chunk_topic})
        return base
