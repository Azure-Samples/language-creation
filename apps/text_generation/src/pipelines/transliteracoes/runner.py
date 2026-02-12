"""Transliteration runner powered by Azure AI Foundry Agents.

This module reads previously generated dialogues, iteratively runs translation
and review agents (state machine pattern), persists every iteration to Cosmos
DB, and stores the accepted outputs alongside the evaluation payloads.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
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


class AgentTimeoutError(RuntimeError):
    """Raised when an agent run exceeds the maximum allowed duration."""


def _sanitize_dialogue_id(dialogue: Dict[str, Any]) -> str:
    """Normaliza o identificador do diálogo, garantindo nomes consistentes que afetam a rastreabilidade dos resultados persistidos."""
    raw = str(dialogue.get("id") or dialogue.get("dialogue_id") or "dlg")
    token = re.sub(r"[^0-9a-zA-Z_.-]+", "_", raw)
    return token or "dlg"


def _extract_json_block(text: str) -> Any:
    """Extrai o primeiro bloco JSON da resposta do agente para manter o formato estruturado que alimenta as etapas seguintes."""
    payload = (text or "").strip()
    if not payload:
        raise ValueError("Resposta vazia")
    if payload[0] in "[{" and payload[-1] in "}]":
        return json.loads(payload)
    for match in JSON_BLOCK_RE.finditer(payload):
        return json.loads(match.group(0))
    raise ValueError("Bloco JSON não encontrado")


def _unique_terms(tokens: Sequence[str], max_terms: int) -> List[str]:
    """Remove duplicados e stop words para formar um conjunto enxuto de termos que direcionam a busca de referências."""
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
    """Tokeniza o texto em português e retorna termos candidatos que impactam diretamente a qualidade das consultas ao Azure AI Search."""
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
    """Executa buscas assíncronas com retentativas estratégicas para reunir referências que enriquecem a avaliação e tradução final."""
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
    return await _merge_references(
        tool, queries, limit, current, keys, results, index, 0
    )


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
    """Aplica deduplicação incremental das referências recuperadas, assegurando que apenas fontes relevantes alimentem o workflow."""
    if result_index >= len(results) or len(current) >= limit:
        return await _resolve_references(
            tool, queries, limit, current, keys, query_index + 1
        )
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
    """Encapsula agentes do Azure AI Foundry, coordenando prompts e execuções que moldam traduções e revisões."""

    def __init__(
        self,
        client: AIProjectClient,
        model: str,
        system_prompt: str,
        name: str,
        *,
        poll_interval: float = 2.0,
        agent_id: Optional[str] = None,
        run_timeout: float = 300.0,
        run_alert_threshold: float = 180.0,
    ) -> None:
        """Configura o agente com cliente, modelo e prompt, definindo a estratégia que cada etapa usará ao gerar respostas."""
        self._client = client
        self._model = model
        self._system_prompt = system_prompt
        self._name = name
        self._agent_id: Optional[str] = agent_id
        self._agent_owned = agent_id is None
        self._poll_interval = max(poll_interval, 0.5)
        self._run_timeout = max(run_timeout, 60.0)
        self._run_alert_threshold = min(
            max(run_alert_threshold, 0.0), self._run_timeout
        )

    async def generate(
        self,
        payload: Dict[str, Any],
        *,
        dialogue_id: str,
        repository: Optional[CosmosTranslationRepository] = None,
    ) -> Any:
        """Executa o agente com o payload informado, registrando cada interação no repositório enquanto influencia o fluxo da tradução."""
        agent_id = await self._ensure_agent()
        return await self._run_agent(
            agent_id=agent_id,
            payload=payload,
            dialogue_id=dialogue_id,
            repository=repository,
        )

    async def close(self) -> None:
        """Encerra o agente remoto para evitar resíduos de estado que poderiam afetar execuções posteriores."""
        if not self._agent_id or not self._agent_owned:
            return
        agent_id = self._agent_id
        self._agent_id = None
        await asyncio.to_thread(self._client.agents.delete_agent, agent_id)

    async def _ensure_agent(self) -> str:
        """Garante que um agente esteja provisionado reutilizando instâncias quando possível, reduzindo latência nas respostas."""
        if self._agent_id:
            return self._agent_id

        def _create() -> str:
            """Cria um novo agente remoto quando nenhum está disponível, influenciando a configuração utilizada nas próximas execuções."""
            agent = self._client.agents.create_agent(
                model=self._model,
                name=f"{self._name}-agent",
                instructions=self._system_prompt,
            )
            LOGGER.debug("[%s] agente criado id=%s", self._name, agent.id)
            return agent.id

        self._agent_id = await asyncio.to_thread(_create)
        self._agent_owned = True
        return self._agent_id

    async def _run_agent(
        self,
        *,
        agent_id: str,
        payload: Dict[str, Any],
        dialogue_id: str,
        repository: Optional[CosmosTranslationRepository],
    ) -> Any:
        """Executa o agente, acompanhando cada mensagem e persistindo interações conforme surgem."""

        thread = await asyncio.to_thread(self._client.agents.threads.create)
        message_cache: set[str] = set()
        logged_user_message = False

        try:
            user_content = json.dumps(payload, ensure_ascii=False)
            user_message = await asyncio.to_thread(
                self._client.agents.messages.create,
                thread_id=thread.id,
                role="user",
                content=user_content,
            )
            user_message_id = getattr(user_message, "id", None)
            if user_message_id:
                message_cache.add(user_message_id)
            if repository and not logged_user_message:
                await repository.append_agent_message(
                    dialogue_id=dialogue_id,
                    agent_name=self._name,
                    role="user",
                    payload=payload,
                )
                logged_user_message = True

            run = await asyncio.to_thread(
                self._client.agents.runs.create,
                thread_id=thread.id,
                agent_id=agent_id,
            )
            run_id = getattr(run, "id", None)
            if run_id:
                LOGGER.info(
                    "[%s] run iniciado dialogo=%s run=%s",
                    self._name,
                    dialogue_id,
                    run_id,
                )

            latest_assistant_text = ""
            status = getattr(run, "status", "")
            start_time = time.monotonic()
            alert_logged = False

            while True:
                latest_assistant_text = (
                    await self._capture_new_messages(
                        thread_id=thread.id,
                        message_cache=message_cache,
                        repository=repository,
                        dialogue_id=dialogue_id,
                    )
                ) or latest_assistant_text

                status = getattr(run, "status", "")
                elapsed = time.monotonic() - start_time
                if (
                    run_id
                    and not alert_logged
                    and elapsed >= self._run_alert_threshold
                    and status in {"queued", "in_progress"}
                ):
                    LOGGER.warning(
                        "[%s] run=%s dialogo=%s aguardando %.0fs status=%s",
                        self._name,
                        run_id,
                        dialogue_id,
                        elapsed,
                        status,
                    )
                    alert_logged = True

                if status not in {"queued", "in_progress"}:
                    break

                if elapsed >= self._run_timeout:
                    await self._cancel_run(thread_id=thread.id, run_id=run_id)
                    raise AgentTimeoutError(
                        f"{self._name} excedeu {self._run_timeout:.0f}s dialogo={dialogue_id} run={run_id or 'desconhecido'}"
                    )

                await asyncio.sleep(self._poll_interval)
                run = await asyncio.to_thread(
                    self._client.agents.runs.get,
                    thread_id=thread.id,
                    run_id=run.id,
                )
                run_id = getattr(run, "id", run_id)

            total_elapsed = time.monotonic() - start_time
            if run_id:
                LOGGER.info(
                    "[%s] run concluido dialogo=%s run=%s status=%s duracao=%.0fs",
                    self._name,
                    dialogue_id,
                    run_id,
                    status,
                    total_elapsed,
                )

            if status == "failed":
                error = getattr(run, "last_error", None)
                raise RuntimeError(f"Execução do agente falhou: {error}")

            latest_assistant_text = (
                await self._capture_new_messages(
                    thread_id=thread.id,
                    message_cache=message_cache,
                    repository=repository,
                    dialogue_id=dialogue_id,
                )
            ) or latest_assistant_text

            messages = await asyncio.to_thread(
                lambda: list(self._client.agents.messages.list(thread_id=thread.id))
            )
            assistant_text = (
                self._extract_assistant_text(messages) or latest_assistant_text
            )
            if not assistant_text:
                raise RuntimeError("Resposta do agente vazia")
            try:
                return _extract_json_block(assistant_text)
            except ValueError as exc:
                LOGGER.error(
                    "[%s] saída não estruturada: %s", self._name, assistant_text[:200]
                )
                raise RuntimeError(
                    "Resposta do agente fora do formato esperado"
                ) from exc
        finally:
            delete_thread = getattr(self._client.agents.threads, "delete", None)
            if callable(delete_thread):
                try:
                    delete_thread(thread_id=thread.id)
                except Exception:  # pragma: no cover - best-effort cleanup
                    LOGGER.debug("Falha ao remover thread %s", thread.id)

    async def _capture_new_messages(
        self,
        *,
        thread_id: str,
        message_cache: set[str],
        repository: Optional[CosmosTranslationRepository],
        dialogue_id: str,
    ) -> Optional[str]:
        """Varre mensagens inéditas do thread, registrando cada interação para acompanhar o progresso do agente."""

        def _list_messages() -> List[Any]:
            return list(self._client.agents.messages.list(thread_id=thread_id))

        messages = await asyncio.to_thread(_list_messages)
        latest_assistant_text: Optional[str] = None

        for message in messages:
            message_id = getattr(message, "id", None)
            if not message_id or message_id in message_cache:
                continue
            message_cache.add(message_id)
            role = getattr(message, "role", "") or "unknown"

            payload = self._serialize_message_payload(message, role)
            if repository and role != "system":
                try:
                    await repository.append_agent_message(
                        dialogue_id=dialogue_id,
                        agent_name=self._name,
                        role=role,
                        payload=payload,
                    )
                except Exception as exc:  # pragma: no cover - persistence best effort
                    LOGGER.warning(
                        "[%s] falha ao registrar mensagem role=%s: %s",
                        self._name,
                        role,
                        exc,
                    )

            if role == "assistant" and isinstance(payload, str) and payload.strip():
                latest_assistant_text = payload

        return latest_assistant_text

    async def _cancel_run(self, *, thread_id: str, run_id: Optional[str]) -> None:
        if not run_id:
            return
        cancel = getattr(self._client.agents.runs, "cancel", None)
        if not callable(cancel):
            LOGGER.debug("[%s] cancelamento de run indisponível", self._name)
            return
        try:
            await asyncio.to_thread(cancel, thread_id=thread_id, run_id=run_id)
            LOGGER.warning(
                "[%s] run=%s cancelado após exceder limite", self._name, run_id
            )
        except Exception as exc:  # pragma: no cover - best effort cancellation
            LOGGER.debug(
                "[%s] falha ao cancelar run=%s: %s",
                self._name,
                run_id,
                exc,
            )

    def _serialize_message_payload(self, message: Any, role: str) -> Any:
        """Converte o conteúdo da mensagem em estrutura serializável para armazenamento incremental."""

        if role == "assistant":
            return self._extract_assistant_text([message])

        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            serialized: List[Any] = []
            for part in content:
                if hasattr(part, "model_dump"):
                    serialized.append(part.model_dump())  # type: ignore[attr-defined]
                elif isinstance(part, dict):
                    serialized.append(part)
                else:
                    serialized.append(str(part))
            return serialized
        if hasattr(message, "model_dump"):
            try:
                return message.model_dump()  # type: ignore[attr-defined]
            except Exception:
                return str(message)
        return str(content)

    @staticmethod
    def _extract_assistant_text(messages: Sequence[Any]) -> str:
        """Varre as mensagens do thread para recuperar o texto do assistente que influencia a qualidade da transliteração final."""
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
    """Define a interface dos estados da máquina, orientando como cada etapa contribui para a transliteração final."""

    name: str

    @abstractmethod
    async def run(self, context: "TranslationWorkflow") -> Optional["WorkflowState"]:
        """Executa a lógica do estado, decidindo o próximo passo e impactando o resultado global ao aprovar ou reprovar iterações."""
        raise NotImplementedError


@dataclass
class TranslationWorkflow:
    """Coordena traduções, revisões e referências, controlando o ciclo que culmina na transliteração aceita ou rejeitada."""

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
        """Percorre os estados até convergir, produzindo o pacote final que representa o resultado para o diálogo atual."""
        accepted_snapshot = await self._rehydrate_from_history()
        if self.status == "aceito" and accepted_snapshot:
            LOGGER.info("dialogo=%s retomado de resultado aceito", self.dialogue_id)
            return self._result_payload()

        timeout_attempts = 0
        while True:
            initial_state = self._initial_state()
            if initial_state is None:
                break
            try:
                await self._transition(initial_state)
                break
            except AgentTimeoutError as exc:
                timeout_attempts += 1
                LOGGER.warning(
                    "dialogo=%s timeout=%s tentativa=%d",
                    self.dialogue_id,
                    exc,
                    timeout_attempts,
                )
                await asyncio.sleep(1)
                await self._rehydrate_from_history()

        return self._result_payload()

    def _result_payload(self) -> Dict[str, Any]:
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

    async def _rehydrate_from_history(self) -> Optional[Dict[str, Any]]:
        history = await self.repository.load_dialogue_history(self.dialogue_id)
        accepted = history.accepted_result
        if accepted:
            self.iteration = int(accepted.get("iteracoes") or self.iteration)
            self.translator_payload = accepted.get("transliteracao")
            self.reviewer_payload = accepted.get("review")
            self.references = accepted.get("referencias") or []
            self.status = "aceito" if accepted.get("aceito", True) else "rejeitado"
            self.forced_accept = not accepted.get("aceito", True)
            return accepted

        latest_iteration = history.latest_iteration
        if latest_iteration:
            self.iteration = int(latest_iteration.get("iteration") or self.iteration)
            self.translator_payload = latest_iteration.get("translator_payload")
            self.reviewer_payload = latest_iteration.get("reviewer_payload")
            self.references = latest_iteration.get("referencias_indexadas") or []
            latest_status = str(latest_iteration.get("status") or "pendente").lower()
            self.status = latest_status or self.status
        return None

    def _initial_state(self) -> Optional[WorkflowState]:
        if self.status == "aceito":
            return None
        if self.status in {"aguardando_revisao", "traduzido"}:
            return TranslatedState()
        if self.status == "rejeitado" and self.iteration > 0:
            return RejectedState()
        return TranslatingState()

    async def _transition(self, state: Optional[WorkflowState]) -> None:
        """Avança para o próximo estado, garantindo que cada decisão seja aplicada na ordem correta para não distorcer o resultado."""
        if state is None:
            return
        LOGGER.debug(
            "dialogo=%s estado=%s", _sanitize_dialogue_id(self.dialogue), state.name
        )
        next_state = await state.run(self)
        await self._transition(next_state)

    async def collect_references(self) -> List[Dict[str, Any]]:
        """Gera consultas baseadas no diálogo e agrega documentos que enriquecem a avaliação das respostas geradas."""
        fala = self.dialogue.get("fala") or self.dialogue.get("portugues") or ""
        if not fala:
            return []
        terms = _extract_query_terms(fala)
        queries = self._build_queries(terms)
        return await _resolve_references(self.search_tool, queries, 15)

    def _build_queries(self, terms: List[str]) -> List[str]:
        """Monta consultas progressivas, equilibrando contexto e especificidade para melhorar a relevância das referências retornadas."""
        payload: List[str] = []
        if terms:
            payload.append(" ".join(terms[:5]))
        payload.extend(f"{self.idioma} {term}" for term in terms[:4])
        payload.extend(terms[:3])
        return payload

    def build_translator_payload(self) -> Dict[str, Any]:
        """Estrutura a requisição ao agente tradutor, definindo os elementos que guiarão a primeira resposta do fluxo."""
        return {
            "json_array": True,
            "dialogo": self.dialogue,
            "idioma_alvo": self.idioma,
            "referencias_indexadas": self.references,
        }

    def build_reviewer_payload(self) -> Dict[str, Any]:
        """Prepara o material para o agente revisor, controlando os critérios que podem aprovar ou reprovar a transliteração."""
        return {
            "transliteracao": self.translator_payload,
            "referencias_indexadas": self.references,
            "idioma": self.idioma,
        }

    @property
    def dialogue_id(self) -> str:
        """Retorna o identificador saneado do diálogo, usado como chave para registros que refletem o resultado final."""
        return _sanitize_dialogue_id(self.dialogue)


class TranslatingState(WorkflowState):
    """Estado que solicita nova transliteração, determinando insumos iniciais que afetam todas as iterações subsequentes."""

    name = "traduzindo"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        """Coleta referências, dispara o agente tradutor e encaminha o fluxo para validação, influenciando o conteúdo proposto."""
        next_iteration = context.iteration + 1
        context.references = await context.collect_references()
        LOGGER.info(
            "dialogo=%s tentativa=%d referencias=%d",
            context.dialogue_id,
            next_iteration,
            len(context.references),
        )
        translator_payload = await context.translator.generate(
            context.build_translator_payload(),
            dialogue_id=context.dialogue_id,
            repository=context.repository,
        )
        context.iteration = next_iteration
        context.translator_payload = translator_payload
        context.status = "aguardando_revisao"
        # Persist translator output so a restart can resume from the reviewer stage.
        await context.repository.append_iteration(
            dialogue_id=context.dialogue_id,
            iteration=context.iteration,
            translator_payload=context.translator_payload,
            reviewer_payload=None,
            references=context.references,
            status="aguardando_revisao",
        )
        return TranslatedState()


class TranslatedState(WorkflowState):
    """Estado que avalia o texto traduzido, decidindo se deve ser aceito ou iterado novamente."""

    name = "traduzido"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        """Aciona o revisor e persiste a iteração, impactando diretamente a decisão de aprovação ou rejeição."""
        context.reviewer_payload = await context.reviewer.generate(
            context.build_reviewer_payload(),
            dialogue_id=context.dialogue_id,
            repository=context.repository,
        )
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
    """Estado responsável por decidir retentativas, controlando limites para evitar resultados incompletos."""

    name = "rejeitado"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        """Opta por nova tentativa ou aceitação forçada, influenciando o equilíbrio entre qualidade e progresso."""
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
    """Estado terminal que consolida o resultado aprovado e o torna disponível para uso downstream."""

    name = "aceito"

    async def run(self, context: TranslationWorkflow) -> Optional[WorkflowState]:
        """Persiste o diálogo aceito, registrando indicadores que afetarão análises e reutilização futura."""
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
    """Monta o prompt do agente tradutor, determinando a forma como ele construirá propostas que impactam o resultado inicial."""
    base_prompt = render_prompt(BASE_PROMPT_TEMPLATE, base=str(SRC), idioma=idioma)
    return render_prompt(
        TRANSLATOR_AGENT_PROMPT_TEMPLATE,
        idioma=idioma,
        base_prompt=base_prompt,
        language_dictionary=DEFAULT_LANGUAGE_DICTIONARY,
    )


def _reviewer_prompt(idioma: str) -> str:
    """Cria o prompt do agente revisor, alinhando os critérios que decidirão pela aprovação ou rejeição das propostas."""
    return render_prompt(
        REVIEWER_AGENT_PROMPT_TEMPLATE,
        idioma=idioma,
        language_dictionary=DEFAULT_LANGUAGE_DICTIONARY,
    )


def _resolve_model(env_keys: Sequence[str], fallback: str) -> str:
    """Seleciona o modelo com base nas variáveis de ambiente, garantindo que a escolha influencie o tom e a qualidade da resposta."""
    for key in env_keys:
        value = os.getenv(key)
        if value:
            return value
    return fallback


def _resolve_agent_identifier(role: str, idioma: str) -> Optional[str]:
    """Busca identificadores de agentes pré-provisionados para reutilização."""
    prefix = role.upper()
    idioma_token = re.sub(r"[^0-9A-Za-z]+", "_", idioma).upper()
    candidates = (
        f"{prefix}_{idioma_token}_AGENT_ID",
        f"{prefix}_AGENT_ID",
    )
    for key in candidates:
        value = os.getenv(key)
        if value:
            return value
    return None


async def _build_client(
    settings: AppSettings,
    idioma: str,
) -> Tuple[AIProjectClient, FoundryChatAgent, FoundryChatAgent, DefaultAzureCredential]:
    """Instancia clientes e agentes com base nas configurações, definindo ferramentas que moldam toda a execução do pipeline."""
    endpoint = (
        os.getenv("AZURE_AI_FOUNDRY_PROJECT_ENDPOINT")
        or settings.foundry.services_endpoint
        or settings.foundry.foundry_endpoint
        or settings.foundry.openai_endpoint
    )
    if not endpoint:
        raise RuntimeError(
            "Azure Foundry Project endpoint não configurado (defina PROJECT_ENDPOINT)"
        )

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

    translator_agent_id = _resolve_agent_identifier("translator", idioma)
    reviewer_agent_id = _resolve_agent_identifier("reviewer", idioma)
    if translator_agent_id:
        LOGGER.debug("Reutilizando agente tradutor fixo id=%s", translator_agent_id)
    if reviewer_agent_id:
        LOGGER.debug("Reutilizando agente revisor fixo id=%s", reviewer_agent_id)

    translator_agent = FoundryChatAgent(
        project_client,
        model=translator_model,
        system_prompt=_translator_prompt(idioma),
        name=f"translator-{idioma}",
        agent_id=translator_agent_id,
    )
    reviewer_agent = FoundryChatAgent(
        project_client,
        model=reviewer_model,
        system_prompt=_reviewer_prompt(idioma),
        name=f"reviewer-{idioma}",
        agent_id=reviewer_agent_id,
    )

    return project_client, translator_agent, reviewer_agent, credential


async def run_pipeline(
    idioma: str, settings: Optional[AppSettings] = None
) -> List[Dict[str, Any]]:
    """Executa o pipeline completo para um idioma, produzindo transliterações registradas que alimentam o produto final."""
    cfg = settings or load_settings()
    dialogues = _load_dialogues()
    if not dialogues:
        LOGGER.warning("Nenhum diálogo encontrado em %s", DIALOGUES_PATH)
        return []

    project_client, translator_agent, reviewer_agent, azure_credential = (
        await _build_client(cfg, idioma)
    )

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
            LOGGER.exception(
                "Falha no diálogo %s: %s", _sanitize_dialogue_id(dialogue), exc
            )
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
    """Grava os resultados em disco, fixando os artefatos que serão consumidos por etapas posteriores."""
    bundle_path = OUTPUT_DIR / "transliterations_all.json"
    with open(bundle_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    for result in results:
        dialogue = result.get("dialogo", {})
        dlg_id = _sanitize_dialogue_id(dialogue)
        with open(
            OUTPUT_DIR / f"transliteration_{dlg_id}.json", "w", encoding="utf-8"
        ) as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
    LOGGER.info("Resultados persistidos em %s", OUTPUT_DIR)


def _load_dialogues() -> List[Dict[str, Any]]:
    """Carrega os diálogos fonte, determinando quais conversas serão convertidas e afetando a cobertura do resultado."""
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
    """Ponto de entrada para execução manual, permitindo avaliar o impacto do pipeline sobre um idioma específico."""
    await run_pipeline(idioma)


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main())
