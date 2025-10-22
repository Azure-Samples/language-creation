"""Transliteration runner powered by Azure AI Foundry Agents.

This module reads previously generated dialogues, iteratively runs translation
and review agents (state machine pattern), persists every iteration to Cosmos
DB, and stores the accepted outputs alongside the evaluation payloads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

from src import logger
from src.config.settings import AppSettings, load_settings
from src.ingest_data.repositories import CosmosTranslationRepository
from src.ingest_data.retrieve import AzureAISearchTool
from src.prompts import (
    BASE_PROMPT_TEMPLATE,
    REVIEWER_AGENT_PROMPT_TEMPLATE,
    TRANSLATOR_AGENT_PROMPT_TEMPLATE,
    render_prompt,
)

LOGGER = logger

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "text_generation" / "src"
DIALOGUES_PATH = SRC / "dialogues.json"
OUTPUT_DIR = Path(__file__).parent / "transliteracoes"
OUTPUT_DIR.mkdir(exist_ok=True)

JSON_BLOCK_RE = re.compile(r"(\{.*?\}|\[.*?\])", re.DOTALL)
STOP_WORDS = {
    "para",
    "como",
    "onde",
    "quando",
    "sobre",
    "entre",
    "isso",
    "dessa",
    "deste",
    "qual",
    "cada",
    "mais",
    "menos",
    "muito",
    "pouco",
    "preciso",
    "acessar",
    "conta",
    "usando",
    "biometria",
}
DEFAULT_LANGUAGE_DICTIONARY = ""


def _sanitize_dialogue_id(dialogue: Dict[str, Any]) -> str:
    raw = str(dialogue.get("id") or dialogue.get("dialogue_id") or "dlg")
    token = re.sub(r"[^0-9a-zA-Z_.-]+", "_", raw)
    return token or "dlg"


def _extract_json_block(text: str) -> Any:
    payload = (text or "").strip()
    if not payload:
        raise ValueError("Resposta vazia")
    if payload[0] in "[{" and payload[-1] in "}]":
        return json.loads(payload)
    for match in JSON_BLOCK_RE.finditer(payload):
        return json.loads(match.group(0))
    raise ValueError("Bloco JSON não encontrado")


def _unique_terms(tokens: Sequence[str], max_terms: int) -> List[str]:
    seen: set[str] = set()
    collected: List[str] = []
    for token in tokens:
        if token in STOP_WORDS or token in seen:
            continue
        seen.add(token)
        collected.append(token)
        if len(collected) >= max_terms:
            break
    return collected


def _extract_query_terms(portuguese_text: str, max_terms: int = 8) -> List[str]:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", (portuguese_text or "").lower())
    return _unique_terms(tokens, max_terms)


async def _resolve_references(
    tool: AzureAISearchTool,
    queries: Sequence[str],
    limit: int,
    collected: Optional[List[Dict[str, Any]]] = None,
    keyed: Optional[set[Tuple[Any, Any]]] = None,
    index: int = 0,
) -> List[Dict[str, Any]]:
    current = collected or []
    keys = keyed or set()
    if index >= len(queries) or len(current) >= limit:
        return current[:limit]
    query = queries[index]
    try:
        results = await asyncio.to_thread(tool.search, query)
    except Exception as exc:  # pragma: no cover - network failure path
        LOGGER.debug("Busca falhou query=%s err=%s", query, exc)
        return await _resolve_references(tool, queries, limit, current, keys, index + 1)
    return await _merge_references(tool, queries, limit, current, keys, results, index, 0)


async def _merge_references(
    tool: AzureAISearchTool,
    queries: Sequence[str],
    limit: int,
    current: List[Dict[str, Any]],
    keys: set[Tuple[Any, Any]],
    results: List[Dict[str, Any]],
    query_index: int,
    result_index: int,
) -> List[Dict[str, Any]]:
    if result_index >= len(results) or len(current) >= limit:
        return await _resolve_references(tool, queries, limit, current, keys, query_index + 1)
    doc = results[result_index] or {}
    key = (doc.get("file_name"), doc.get("page_number"))
    if key not in keys:
        keys.add(key)
        current.append(doc)
    return await _merge_references(
        tool,
        queries,
        limit,
        current,
        keys,
        results,
        query_index,
        result_index + 1,
    )


class FoundryChatAgent:
    """Agent wrapper built on Azure AI Foundry Agents (azure-ai-projects)."""

    def __init__(
        self,
        client: AIProjectClient,
        model: str,
        system_prompt: str,
        name: str,
    ) -> None:
        self._client = client
        self._model = model
        self._system_prompt = system_prompt
        self._name = name
        self._agent_id: Optional[str] = None

    async def generate(self, payload: Dict[str, Any]) -> Any:
        agent_id = await self._ensure_agent()
        return await asyncio.to_thread(self._run_agent, agent_id, payload)

    async def close(self) -> None:
        if not self._agent_id:
            return
        agent_id = self._agent_id
        self._agent_id = None
        await asyncio.to_thread(self._client.agents.delete_agent, agent_id)

    async def _ensure_agent(self) -> str:
        if self._agent_id:
            return self._agent_id

        def _create() -> str:
            agent = self._client.agents.create_agent(
                model=self._model,
                name=f"{self._name}-agent",
                instructions=self._system_prompt,
            )
            LOGGER.debug("[%s] agente criado id=%s", self._name, agent.id)
            return agent.id

        self._agent_id = await asyncio.to_thread(_create)
        return self._agent_id

    def _run_agent(self, agent_id: str, payload: Dict[str, Any]) -> Any:
        thread = self._client.agents.threads.create()
        try:
            self._client.agents.messages.create(
                thread_id=thread.id,
                role="user",
                content=json.dumps(payload, ensure_ascii=False),
            )
            run = self._client.agents.runs.create_and_process(
                thread_id=thread.id,
                agent_id=agent_id,
            )
            if run.status == "failed":
                error = getattr(run, "last_error", None)
                raise RuntimeError(f"Execução do agente falhou: {error}")

            messages = list(self._client.agents.messages.list(thread_id=thread.id))
            assistant_text = self._extract_assistant_text(messages)
            try:
                return _extract_json_block(assistant_text)
            except ValueError as exc:
                LOGGER.error("[%s] saída não estruturada: %s", self._name, assistant_text[:200])
                raise RuntimeError("Resposta do agente fora do formato esperado") from exc
        finally:
            delete_thread = getattr(self._client.agents.threads, "delete", None)
            if callable(delete_thread):
                try:
                    delete_thread(thread_id=thread.id)
                except Exception:  # pragma: no cover - best-effort cleanup
                    LOGGER.debug("Falha ao remover thread %s", thread.id)

    @staticmethod
    def _extract_assistant_text(messages: Sequence[Any]) -> str:
        for message in messages:
            if getattr(message, "role", "") != "assistant":
                continue
            content = getattr(message, "content", [])
            if isinstance(content, str):
                return content
            chunks: List[str] = []
            for part in content or []:
                text_attr = getattr(part, "text", None)
                if isinstance(text_attr, str):
                    chunks.append(text_attr)
                    continue
                if hasattr(text_attr, "value"):
                    value = getattr(text_attr, "value", "")
                    if value:
                        chunks.append(value)
                        continue
                if isinstance(part, dict):
                    text_val = part.get("text")
                    if isinstance(text_val, str):
                        chunks.append(text_val)
                        continue
            if chunks:
                return "".join(chunks)
        return ""


class WorkflowState(ABC):
    """Abstract base for the translation workflow states."""

    name: str

    @abstractmethod
    async def run(self, context: "TranslationWorkflow") -> Optional["WorkflowState"]:
        raise NotImplementedError


@dataclass
class TranslationWorkflow:
    idioma: str
    dialogue: Dict[str, Any]
    translator: FoundryChatAgent
    reviewer: FoundryChatAgent
    repository: CosmosTranslationRepository
    search_tool: AzureAISearchTool
    iteration: int = 0
    max_iterations: int = 10
    translator_payload: Any = None
    reviewer_payload: Any = None
    references: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "pendente"
    forced_accept: bool = False

    async def run(self) -> Dict[str, Any]:
        await self._transition(TranslatingState())
        return {
            "dialogo": self.dialogue,
            "idioma": self.idioma,
            "status": self.status,
            "iteracoes": self.iteration,
            "transliteracao": self.translator_payload,
            "review": self.reviewer_payload,
            "referencias": self.references,
            "forcado": self.forced_accept,
        }

    async def _transition(self, state: Optional[WorkflowState]) -> None:
        if state is None:
            return
        LOGGER.debug("dialogo=%s estado=%s", _sanitize_dialogue_id(self.dialogue), state.name)
        next_state = await state.run(self)
        await self._transition(next_state)

    async def collect_references(self) -> List[Dict[str, Any]]:
        fala = self.dialogue.get("fala") or self.dialogue.get("portugues") or ""
        if not fala:
            return []
        terms = _extract_query_terms(fala)
        queries = self._build_queries(terms)
        return await _resolve_references(self.search_tool, queries, 15)

    def _build_queries(self, terms: List[str]) -> List[str]:
        payload: List[str] = []
        if terms:
            payload.append(" ".join(terms[:5]))
        payload.extend(f"{self.idioma} {term}" for term in terms[:4])
        payload.extend(terms[:3])
        return payload

    def build_translator_payload(self) -> Dict[str, Any]:
        return {
            "json_array": True,
            "dialogo": self.dialogue,
            "idioma_alvo": self.idioma,
            "referencias_indexadas": self.references,
        }

    def build_reviewer_payload(self) -> Dict[str, Any]:
        return {
            "transliteracao": self.translator_payload,
            "referencias_indexadas": self.references,
            "idioma": self.idioma,
        }

    @property
    def dialogue_id(self) -> str:
        return _sanitize_dialogue_id(self.dialogue)


class TranslatingState(WorkflowState):
    name = "traduzindo"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        context.iteration += 1
        context.references = await context.collect_references()
        LOGGER.info(
            "dialogo=%s tentativa=%d referencias=%d",
            context.dialogue_id,
            context.iteration,
            len(context.references),
        )
        context.translator_payload = await context.translator.generate(context.build_translator_payload())
        return TranslatedState()


class TranslatedState(WorkflowState):
    name = "traduzido"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        context.reviewer_payload = await context.reviewer.generate(context.build_reviewer_payload())
        status = str(context.reviewer_payload.get("acao_recomendada", "")).lower()
        await context.repository.append_iteration(
            dialogue_id=context.dialogue_id,
            iteration=context.iteration,
            translator_payload=context.translator_payload,
            reviewer_payload=context.reviewer_payload,
            references=context.references,
            status=status or "indefinido",
        )
        if status == "aprovado":
            context.status = "aceito"
            return AcceptedState()
        context.status = "rejeitado"
        return RejectedState()


class RejectedState(WorkflowState):
    name = "rejeitado"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        if context.iteration >= context.max_iterations:
            LOGGER.warning(
                "dialogo=%s excedeu tentativas=%d; aceitando com ressalva",
                context.dialogue_id,
                context.iteration,
            )
            context.forced_accept = True
            context.status = "aceito"
            return AcceptedState()
        LOGGER.info(
            "dialogo=%s reexecutando tentativa=%d",
            context.dialogue_id,
            context.iteration + 1,
        )
        return TranslatingState()


class AcceptedState(WorkflowState):
    name = "aceito"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        payload = {
            "dialogo": context.dialogue,
            "idioma": context.idioma,
            "iteracoes": context.iteration,
            "transliteracao": context.translator_payload,
            "review": context.reviewer_payload,
            "referencias": context.references,
            "aceito": not context.forced_accept,
        }
        await context.repository.upsert_dialogue_result(context.dialogue_id, payload)
        return None


def _translator_prompt(idioma: str) -> str:
    base_prompt = render_prompt(BASE_PROMPT_TEMPLATE, base=str(SRC), idioma=idioma)
    return render_prompt(
        TRANSLATOR_AGENT_PROMPT_TEMPLATE,
        idioma=idioma,
        base_prompt=base_prompt,
        language_dictionary=DEFAULT_LANGUAGE_DICTIONARY,
    )


def _reviewer_prompt(idioma: str) -> str:
    return render_prompt(
        REVIEWER_AGENT_PROMPT_TEMPLATE,
        idioma=idioma,
        language_dictionary=DEFAULT_LANGUAGE_DICTIONARY,
    )


def _resolve_model(env_keys: Sequence[str], fallback: str) -> str:
    for key in env_keys:
        value = os.getenv(key)
        if value:
            return value
    return fallback


async def _build_client(
    settings: AppSettings,
    idioma: str,
) -> Tuple[AIProjectClient, FoundryChatAgent, FoundryChatAgent, DefaultAzureCredential]:
    endpoint = (
        os.getenv("AZURE_AI_FOUNDRY_PROJECT_ENDPOINT")
        or settings.foundry.services_endpoint
        or settings.foundry.foundry_endpoint
        or settings.foundry.openai_endpoint
    )
    if not endpoint:
        raise RuntimeError("Azure Foundry Project endpoint não configurado (defina PROJECT_ENDPOINT)")

    credential = DefaultAzureCredential()
    project_client = AIProjectClient(endpoint=endpoint, credential=credential)

    translator_model = _resolve_model(
        (
            "TRANSLATOR_AGENT_MODEL",
            "AZURE_TRANSLATOR_DEPLOYMENT",
            "MODEL_DEPLOYMENT_NAME",
        ),
        settings.foundry.chat_model or "gpt-4o-mini",
    )
    reviewer_model = _resolve_model(
        (
            "REVIEWER_AGENT_MODEL",
            "AZURE_REVIEW_DEPLOYMENT",
            "MODEL_DEPLOYMENT_NAME",
        ),
        settings.foundry.chat_model or "gpt-4o",
    )

    translator_agent = FoundryChatAgent(
        project_client,
        model=translator_model,
        system_prompt=_translator_prompt(idioma),
        name=f"translator-{idioma}",
    )
    reviewer_agent = FoundryChatAgent(
        project_client,
        model=reviewer_model,
        system_prompt=_reviewer_prompt(idioma),
        name=f"reviewer-{idioma}",
    )

    return project_client, translator_agent, reviewer_agent, credential


async def run_pipeline(idioma: str, settings: Optional[AppSettings] = None) -> List[Dict[str, Any]]:
    cfg = settings or load_settings()
    dialogues = _load_dialogues()
    if not dialogues:
        LOGGER.warning("Nenhum diálogo encontrado em %s", DIALOGUES_PATH)
        return []

    project_client, translator_agent, reviewer_agent, azure_credential = await _build_client(cfg, idioma)

    search_tool = AzureAISearchTool(
        cfg.search.endpoint,
        cfg.search.index_name,
        cfg.search.azure_search_key,
    )
    repository = CosmosTranslationRepository(cfg, idioma)

    results: List[Dict[str, Any]] = []
    total = len(dialogues)
    for index, dialogue in enumerate(dialogues):
        workflow = TranslationWorkflow(
            idioma=idioma,
            dialogue=dialogue,
            translator=translator_agent,
            reviewer=reviewer_agent,
            repository=repository,
            search_tool=search_tool,
        )
        try:
            result = await workflow.run()
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.exception("Falha no diálogo %s: %s", _sanitize_dialogue_id(dialogue), exc)
            result = {
                "dialogo": dialogue,
                "idioma": idioma,
                "status": "erro",
                "erro": str(exc),
            }
        results.append(result)
        if index < total - 1:
            LOGGER.info("Aguardando 60s antes do próximo diálogo")
            await asyncio.sleep(60)

    await translator_agent.close()
    await reviewer_agent.close()
    close_client = getattr(project_client, "close", None)
    if callable(close_client):
        await asyncio.to_thread(close_client)
    await repository.close()
    await asyncio.to_thread(azure_credential.close)

    _persist_outputs(results)
    return results


def _persist_outputs(results: List[Dict[str, Any]]) -> None:
    bundle_path = OUTPUT_DIR / "transliterations_all.json"
    with open(bundle_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    for result in results:
        dialogue = result.get("dialogo", {})
        dlg_id = _sanitize_dialogue_id(dialogue)
        with open(OUTPUT_DIR / f"transliteration_{dlg_id}.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    LOGGER.info("Resultados persistidos em %s", OUTPUT_DIR)


def _load_dialogues() -> List[Dict[str, Any]]:
    if not DIALOGUES_PATH.exists():
        LOGGER.error("Arquivo de diálogos não encontrado: %s", DIALOGUES_PATH)
        return []
    try:
        with open(DIALOGUES_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Falha lendo diálogos: %s", exc)
        return []


async def main(idioma: str = "matis") -> None:  # pragma: no cover
    await run_pipeline(idioma)


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main())
