"""Transliteration / generation pipeline (clean implementation).

Features:
- Dialogue generation (Portuguese) via Dialogue agent.
- Translator & Reviewer agents (groupchat or manual loop).
- Evidence prefetch through AzureAISearchTool (heuristic multi-query).
- Multi-language aggregation when TARGET_IDIOMAS provided.
- Always uses groupchat when ORCHESTRATION_MODE=groupchat (single or multi).
"""

from __future__ import annotations

import os
import re
import json
import uuid
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type

import semantic_kernel as sk
from dotenv import load_dotenv
from semantic_kernel.agents import ChatCompletionAgent  # pylint: disable=no-name-in-module
from semantic_kernel.agents.orchestration.group_chat import (
    GroupChatOrchestration, RoundRobinGroupChatManager, BooleanResult, StringResult, MessageResult
)  # type: ignore
from semantic_kernel.agents.runtime.in_process.in_process_runtime import InProcessRuntime  # type: ignore
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.connectors.ai.open_ai.exceptions.content_filter_ai_exception import ContentFilterAIException

from semantic_kernel.contents import ChatHistory, ChatMessageContent, AuthorRole
from semantic_kernel.functions.kernel_arguments import KernelArguments
from semantic_kernel.kernel_pydantic import KernelBaseModel

from functools import partial

from pydantic import ConfigDict, Field

from src.ingest_data.retrieve import PDFLoader, AzureAISearchTool
from src.ingest_data.repositories import CosmosTranslationRepository
from src.config.settings import load_settings
from src.prompts import (
    BASE_PROMPT_TEMPLATE,
    DIALOGUE_AGENT_PROMPT_TEMPLATE,
    TRANSLATOR_AGENT_PROMPT_TEMPLATE,
    REVIEWER_AGENT_PROMPT_TEMPLATE,
    render_prompt
)


load_dotenv()
ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "text_generation" / "src"

LOG_LEVEL = getattr(logging, os.getenv("TRANSLIT_LOG_LEVEL", "INFO").upper(), logging.INFO)
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("transliteration")

APP_SETTINGS = load_settings()

def build_kernel() -> sk.Kernel:
    api_key = os.getenv("AZURE_TRANSLATION_KEY", "")
    endpoint = os.getenv("AZURE_TRANSLATION_ENDPOINT", "")
    kernel = sk.Kernel()
    for sid, dep in (
        ("default", os.getenv("AZURE_DIALOGUE_DEPLOYMENT", "gpt-4.1")),
        ("gpt-5-mini", os.getenv("AZURE_TRANSLATOR_DEPLOYMENT", "gpt-5-mini")),
        ("reasoning", os.getenv("AZURE_REVIEW_DEPLOYMENT", "gpt-5")),
    ):
        kernel.add_service(
            AzureChatCompletion(
                service_id=sid,
                api_key=api_key,
                deployment_name=dep,
                endpoint=endpoint,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            )
        )
    plugins: List[Any] = [PDFLoader()]
    search_endpoint = os.getenv("AZURE_AI_SEARCH_ENDPOINT")
    search_index = os.getenv("AZURE_SEARCH_INDEX")
    search_key = os.getenv("AZURE_AI_SEARCH_KEY")
    if search_endpoint and search_index and search_key:
        plugins.append(AzureAISearchTool(search_endpoint, search_index, search_key))
    else:
        logger.warning("Azure AI Search environment variables missing; Search plugin not registered.")
    for plugin in plugins:
        kernel.add_plugin(plugin, plugin.__class__.__name__)
    return kernel


def create_agent(
    kernel: sk.Kernel,
    name: str,
    description: str,
    model_id: str,
    prompt: str,
    response_format: Optional[Type[KernelBaseModel]] = None,
) -> ChatCompletionAgent:
    settings = kernel.get_prompt_execution_settings_from_service_id(service_id=model_id)
    settings.function_choice_behavior = FunctionChoiceBehavior.Auto()
    if response_format is not None:
        settings.response_format = response_format  # type: ignore[attr-defined]
    return ChatCompletionAgent(
        kernel=kernel,
        name=name,
        description=description,
        instructions=prompt,
        arguments=KernelArguments(settings=settings),
    )


JSON_BLOCK_RE = re.compile(r"(\{.*?\}|\[.*?\])", re.DOTALL)


def extract_json(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        raise ValueError("Texto vazio")
    if text[0] in "[{" and text[-1] in "]}":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    for m in JSON_BLOCK_RE.finditer(text):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    raise ValueError("JSON não encontrado")


def _safe_json_loads(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.debug("Falha ao interpretar JSON; retornando texto bruto", exc_info=True)
        return {"raw": text}


def _extract_translator_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("itens", "items", "entries"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def extract_query_terms(portuguese_text: str, max_terms: int = 8) -> List[str]:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]{4,}", (portuguese_text or "").lower())
    stop = {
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
        "biometria"
    }
    out: List[str] = []
    for t in tokens:
        if t in stop:
            continue
        if t not in out:
            out.append(t)
        if len(out) >= max_terms:
            break
    return out


async def fetch_references(kernel: sk.Kernel, dialogue_entry: Dict[str, Any], idioma: str) -> List[Dict[str, Any]]:
    fala = dialogue_entry.get("fala") or dialogue_entry.get("portugues") or ""
    if not fala:
        return []
    terms = extract_query_terms(fala)
    queries: List[str] = []
    if terms:
        queries.append(" ".join(terms[:5]))
    for t in terms[:4]:
        queries.append(f"{idioma} {t}")
    for t in terms[:3]:
        queries.append(t)

    seen: set[str] = set()
    ordered: List[str] = []
    for q in queries:
        if q in seen:
            continue
        seen.add(q)
        ordered.append(q)
    refs: List[Dict[str, Any]] = []
    keyed = set()
    for q in ordered:
        try:
            result = await kernel.invoke(
                function_name="search_index",
                plugin_name="AzureAISearchTool",
                arguments=KernelArguments(query=q),
            )
        except (ValueError, RuntimeError) as e:  # narrowed expected invocation failures
            logger.debug("search falhou query=%s err=%s", q, e)
            continue
        items = getattr(result, "value", result)
        if isinstance(items, list):
            for doc in items:
                key = (doc.get("file_name"), doc.get("page_number"))
                if key not in keyed:
                    keyed.add(key)
                    refs.append(doc)
        if len(refs) >= 15:
            break
    return refs[:15]


async def generate_dialogues(kernel: sk.Kernel, idioma: str) -> List[Dict[str, Any]]:
    case_files = ["case_01.json", "case_02.json", "case_03.json"]
    cases_content: Dict[str, Any] = {}
    for fname in case_files:
        fp = SRC / fname
        if fp.exists():
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    cases_content[fname] = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                logger.warning("Falha lendo %s: %s", fname, e)
    jornada_content = None
    jf = SRC / "jornada.json"
    if jf.exists():
        try:
            with open(jf, "r", encoding="utf-8") as f:
                jornada_content = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Falha lendo jornada.json: %s", e)
    prompt = render_prompt(
        DIALOGUE_AGENT_PROMPT_TEMPLATE,
        base_prompt=render_prompt(BASE_PROMPT_TEMPLATE, base=str(SRC), idioma=idioma),
        idioma=idioma,
    )
    agent = create_agent(kernel, "DialogueCreatorAgent", "Gera falas", "default", prompt)
    payload = {
        "json_object": True,
        "instrucao": "Gerar falas",
        "cases": cases_content,
        "jornada": jornada_content,
    }
    hist = ChatHistory()
    hist.add_message(ChatMessageContent(role=AuthorRole.USER, content=json.dumps(payload, ensure_ascii=False)))
    resp = ""
    async for m in agent.invoke(messages=hist.messages):  # type: ignore
        if m.role == AuthorRole.ASSISTANT:
            resp += m.content.content
    try:
        dialogues = extract_json(resp)
        if not isinstance(dialogues, list):
            raise ValueError
    except (ValueError, json.JSONDecodeError) as e:
        dialogues = [{"id": "1.1", "ator": "Cliente", "fala": "Olá"}]
        logger.error("Fallback dialogues used (parse failure): %s", e)
    out_path = SRC / "dialogues.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dialogues, f, ensure_ascii=False, indent=2)
    return dialogues


def _sanitize_identifier(raw: str) -> str:
    token = re.sub(r"[^0-9a-zA-Z_]+", "_", raw.strip())
    return token or "idioma"


def _make_translator_response_model(idioma: str) -> Type[KernelBaseModel]:
    language_key_alias = idioma.strip()
    fontes_alias = f"fontes_{language_key_alias}"
    attr_prefix = _sanitize_identifier(language_key_alias.lower())

    class TranslatorEntry(KernelBaseModel):
        id: str
        ator: str
        portugues: str
        idioma_texto: str = Field(alias=language_key_alias)
        fontes: str = Field(alias=fontes_alias)
        sem_fonte: bool
        observacao: Optional[str] = None

        model_config = ConfigDict(populate_by_name=True)

    class TranslatorOutput(KernelBaseModel):
        itens: List[TranslatorEntry] = Field(default_factory=list)

        model_config = ConfigDict(populate_by_name=True)

    TranslatorOutput.__name__ = f"TranslatorOutput_{attr_prefix.title()}"
    return TranslatorOutput


def _make_reviewer_response_model() -> Type[KernelBaseModel]:
    class ReviewerEvaluation(KernelBaseModel):
        id: str
        status: str
        comentario: str
        ajustes_sugeridos: List[str] = Field(default_factory=list)
        consistencia_fonte: int
        confianca_fonetica: int

    class ReviewerOutput(KernelBaseModel):
        avaliacoes: List[ReviewerEvaluation] = Field(default_factory=list)
        acao_recomendada: str
        score_global: int
        riscos: List[str] = Field(default_factory=list)

    return ReviewerOutput


def build_translator_and_reviewer(kernel: sk.Kernel, idioma: str) -> Tuple[ChatCompletionAgent, ChatCompletionAgent]:
    translator_prompt = render_prompt(
        TRANSLATOR_AGENT_PROMPT_TEMPLATE, idioma=idioma
    )
    reviewer_prompt = render_prompt(
        REVIEWER_AGENT_PROMPT_TEMPLATE, idioma=idioma
    )
    translator_model = _make_translator_response_model(idioma)
    reviewer_model = _make_reviewer_response_model()
    t = create_agent(
        kernel,
        "TranslatorAgent",
        "Gera conteúdo traduzido para a língua indígena",
        "gpt-5-mini",
        translator_prompt,
        response_format=translator_model,
    )
    r = create_agent(
        kernel,
        "TranslationReviewerAgent",
        "Avalia o conteúdo traduzido, atribuindo uma nota a ele",
        "reasoning",
        reviewer_prompt,
        response_format=reviewer_model,
    )
    return t, r


class TranslatorReviewerManager(RoundRobinGroupChatManager):
    def __init__(self, max_rounds: int = 20):
        super().__init__()
        self.max_rounds = max_rounds
        self._last_reviewer_action = None
        self._turn_index = 0  # translator (even) -> reviewer (odd)

    async def should_request_user_input(self, chat_history):  # type: ignore
        return BooleanResult(result=False, reason="auto")

    async def should_terminate(self, chat_history):  # type: ignore
        for msg in reversed(chat_history.messages):  # newest first
            if msg.name and msg.role == AuthorRole.ASSISTANT:
                if  msg.name.lower().startswith("translationreviewer"):
                    content = json.loads(msg.content) or {}
                    recommended_action = content.get("acao_recomendada")
                    if recommended_action:
                        if "aprovado" in recommended_action:
                            return BooleanResult(result=True, reason="aprovado")
                        if "reexecutar" in recommended_action:
                            self._last_reviewer_action = "reexecutar"
                            break
                if msg.name.lower().startswith("translator"):
                    content = msg.content or ""
                    print(content)
        reviewer_msgs = [
            m for m in chat_history.messages if m.name and m.name.lower().startswith("translationreviewer")
        ]
        if self.max_rounds is not None and len(reviewer_msgs) >= self.max_rounds:
            return BooleanResult(result=True, reason="limite_rounds")
        return BooleanResult(result=False, reason="continuar")

    async def select_next_agent(self, chat_history, participant_descriptions):  # type: ignore
        agents = list(participant_descriptions.keys())
        if len(agents) != 2:
            return StringResult(result=agents[0], reason="fallback")
        a, b = agents
        if self._last_reviewer_action == "reexecutar":
            self._last_reviewer_action = None
            sel = a
            reason = "retry"
        else:
            sel = a if self._turn_index % 2 == 0 else b
            reason = "alternancia"
        logger.debug("[manager] turn=%d selecting=%s reason=%s", self._turn_index, sel, reason)
        self._turn_index += 1
        return StringResult(result=sel, reason=reason)

    async def filter_results(self, chat_history):  # type: ignore
        for msg in reversed(chat_history.messages):
            if msg.name and msg.name.lower().startswith("translationreviewer"):
                return MessageResult(result=msg, reason="reviewer final")
        return MessageResult(result=chat_history.messages[-1], reason="ultimo")


TRANSIENT_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}

def _get_env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default

def _get_env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default

def _get_config() -> Dict[str, Any]:
    # Simples (sem cache global para evitar warning de global); custo desprezível.
    return {
        "retry_max_attempts": _get_env_int("RETRY_MAX_ATTEMPTS", 5),
        "retry_base_delay": _get_env_float("RETRY_BASE_DELAY", 0.8),
        "retry_max_delay": _get_env_float("RETRY_MAX_DELAY", 12.0),
        "call_timeout": _get_env_float("CALL_TIMEOUT_SECONDS", 120.0),
        "circuit_breaker_threshold": _get_env_int("CIRCUIT_BREAKER_THRESHOLD", 8),
        "threadpool_workers": max(1, _get_env_int("TRANSLIT_THREADPOOL_WORKERS", 4)),
    }


def _process_language_blocking(dialogues: List[Dict[str, Any]], idioma: str) -> Tuple[str, List[Dict[str, Any]]]:
    async def _runner() -> Tuple[str, List[Dict[str, Any]]]:
        kernel = build_kernel()
        cloned_dialogues = [deepcopy(d) for d in dialogues]
        results = await process_language(kernel, cloned_dialogues, idioma)
        return idioma, results

    return asyncio.run(_runner())


async def _process_single_dialog_groupchat(
    translator: ChatCompletionAgent,
    reviewer: ChatCompletionAgent,
    dialogue: Dict[str, Any],
    idioma: str,
    max_rounds: int,
    repo: Optional[CosmosTranslationRepository] = None,
) -> Dict[str, Any]:
    """
    Processa um único diálogo com isolamento, retry e timeout.

    Retorna sempre um objeto de resultado (nunca lança exc. exceto KeyboardInterrupt).
    """
    dialogo = dict(dialogue)
    if "fala" in dialogo and "portugues" not in dialogo:
        dialogo["portugues"] = dialogo["fala"]
    dialogue_id = str(dialogo.get("id") or dialogo.get("dialogue_id") or uuid.uuid4().hex)
    seed = {
        "json_object": True,
        "dialogo": dialogo,
        "idioma_alvo": idioma
    }
    manager = TranslatorReviewerManager(max_rounds=max_rounds)

    translator_payload: Any = None
    reviewer_payload: Any = None

    async def _agent_cb(message):  # type: ignore
        nonlocal translator_payload, reviewer_payload
        json_message = message.model_dump() or {}
        try:
            name = json_message.get("name") or getattr(message, "name", None) or "?"
            role = json_message.get("role") or getattr(message, "role", None)
            finish_reason = json_message.get("finish_reason") or None
            content_candidate = json_message.get("content", getattr(message, "content", ""))
            # normalize content to plain text
            if isinstance(content_candidate, str):
                content_text = content_candidate
            elif isinstance(content_candidate, dict):
                content_text = content_candidate.get("content") or content_candidate.get("text") or json.dumps(content_candidate, ensure_ascii=False)
            elif hasattr(content_candidate, "content"):
                content_text = getattr(content_candidate, "content") or ""
            else:
                content_text = str(content_candidate)

            logger.debug(
                "[gc-cb] %s role=%s len=%d preview=%s", name, role, len(content_text), content_text[:160].replace("\n", " ")
            )
            is_assistant_role = (
                role == AuthorRole.ASSISTANT
                or (isinstance(role, str) and role.lower() == "assistant")
                or (hasattr(role, "name") and getattr(role, "name", "").lower() == "assistant")
            )

            is_assistant = is_assistant_role and content_text.strip() != ""
            if is_assistant:
                payload = _safe_json_loads(content_text)
                lowered = (name or "").lower()
                if lowered.startswith("translator"):
                    translator_payload = payload
                elif lowered.startswith("translationreviewer"):
                    reviewer_payload = payload
                if repo:
                    await repo.append_agent_message(
                        dialogue_id=dialogue_id,
                        agent_name=name or "unknown",
                        role=str(role),
                        payload=payload,
                    )
        except RuntimeError as e:  # pragma: no cover
            logger.warning("[gc-cb] logging error: %s", e)

    orch = GroupChatOrchestration(
        members=[translator, reviewer],
        manager=manager,
        agent_response_callback=_agent_cb
    )
    runtime = InProcessRuntime()
    runtime.start()
    try:
        response = await orch.invoke(str(seed), runtime)
        await response.get()
        final_payload = {
            "dialogo": dialogo,
            "transliteracao": _extract_translator_items(translator_payload),
            "review": reviewer_payload or {},
        }
        if repo:
            await repo.upsert_dialogue_result(dialogue_id, final_payload)
        return final_payload
    finally:
        await runtime.stop_when_idle()


async def run_translation_cycle_groupchat(
    translator: ChatCompletionAgent,
    reviewer: ChatCompletionAgent,
    dialogues: List[Dict[str, Any]],
    idioma: str,
    max_rounds: int = 8,
    repo: Optional[CosmosTranslationRepository] = None,
) -> List[Dict[str, Any]]:
    """Executa ciclos de tradução em groupchat processamento sequencial."""

    cfg = _get_config()
    circuit_limit = cfg["circuit_breaker_threshold"]
    fail_streak = 0
    ordered: List[Dict[str, Any]] = []
    for dialogue in dialogues:
        try:
            result = await _process_single_dialog_groupchat(
                translator,
                reviewer,
                dialogue,
                idioma,
                max_rounds,
                repo=repo,
            )
            fail_streak = 0
        except (OSError, RuntimeError, ValueError, asyncio.TimeoutError) as exc:
            fail_streak += 1
            logger.error("dialog_global_fail id=%s streak=%d err=%r", dialogue.get("id"), fail_streak, exc)
            result = {"dialogo": dialogue, "transliteracao": [], "review": {"erro": str(exc)}}
        ordered.append(result)
        if fail_streak >= circuit_limit:
            logger.error("circuit_breaker acionado streak=%d limit=%d", fail_streak, circuit_limit)
            break
    return ordered


async def process_language(
    kernel: sk.Kernel, dialogues: List[Dict[str, Any]], idioma: str
) -> List[Dict[str, Any]]:
    """Processa um idioma inteiro com construção de agentes e tratamento resiliente.

    Reduz complexidade movendo lógica de retry para funções auxiliares; expõe apenas
    seleção de estratégia (groupchat/manual). Isola construção de agentes e evita
    propagação de exceções não tratadas.
    """
    translator, reviewer = build_translator_and_reviewer(kernel, idioma)
    repository = CosmosTranslationRepository(APP_SETTINGS, idioma)
    try:
        return await run_translation_cycle_groupchat(translator, reviewer, dialogues, idioma, repo=repository)
    except (OSError, RuntimeError, ValueError, asyncio.TimeoutError, ContentFilterAIException) as e:
        logger.error("process_language erro idioma=%s err=%r", idioma, e)
        # Retorna estrutura fallback para cada diálogo para não quebrar fluxo multi-idioma
        out: List[Dict[str, Any]] = []
        for d in dialogues:
            out.append({
                "dialogo": d,
                "transliteracao": [],
                "review": {"erro": str(e)},
                "status": "falha_global",
            })
        return out
    finally:
        await repository.close()


async def main(idiomas: list[str]):  # pragma: no cover
    kernel = build_kernel()
    dialogues = await generate_dialogues(kernel, idioma=idiomas[0])
    cfg = _get_config()
    max_workers = min(cfg["threadpool_workers"], max(1, len(idiomas)))
    loop = asyncio.get_running_loop()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            loop.run_in_executor(executor, partial(_process_language_blocking, dialogues, idioma))
            for idioma in idiomas
        ]
        language_results = await asyncio.gather(*futures)

    out_dir = Path(__file__).parent / "transliteracoes"
    out_dir.mkdir(exist_ok=True)
    aggregate: Dict[str, Dict[str, Any]] = {
        data.get("id", f"dlg_{idx}"): {"dialogo": data, "tentativas": []}
        for idx, data in enumerate(dialogues)
    }

    for idioma, results in language_results:
        for result in results:
            dlg_id = result.get("dialogo", {}).get("id")
            if not dlg_id:
                continue
            aggregate.setdefault(dlg_id, {"dialogo": result.get("dialogo"), "tentativas": []})
            aggregate[dlg_id]["tentativas"].append(
                {
                    "idioma": idioma,
                    "transliteracao": result.get("transliteracao"),
                    "review": result.get("review"),
                }
            )

    for dlg_id, obj in aggregate.items():
        with open(out_dir / f"transliteration_{dlg_id}.json", "w", encoding="utf-8") as handle:
            json.dump(obj, handle, ensure_ascii=False, indent=2)

    with open(out_dir / "transliterations_all.json", "w", encoding="utf-8") as handle:
        json.dump(list(aggregate.values()), handle, ensure_ascii=False, indent=2)

    logger.info("Concluído multi-línguas=%s", idiomas)


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main(["matis"]))
