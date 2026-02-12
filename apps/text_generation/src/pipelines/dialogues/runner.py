"""Dialogue generation runner: produces dialogues.json via Semantic Kernel."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import semantic_kernel as sk
from dotenv import find_dotenv, load_dotenv
from semantic_kernel.agents import ChatCompletionAgent
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.contents import AuthorRole, ChatHistory, ChatMessageContent
from semantic_kernel.functions.kernel_arguments import KernelArguments

from src.ingest_data.retrieve import AzureAISearchTool, PDFLoader
from src.prompts import BASE_PROMPT_TEMPLATE, DIALOGUE_AGENT_PROMPT_TEMPLATE, render_prompt

load_dotenv(find_dotenv())

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "text_generation" / "src"

LOG_LEVEL = getattr(
    logging, os.getenv("DIALOGUE_LOG_LEVEL", "INFO").upper(), logging.INFO
)
logging.basicConfig(
    level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("dialogue_generation")


def build_kernel() -> sk.Kernel:
    api_key = os.getenv("AZURE_TRANSLATION_KEY", "")
    endpoint = os.getenv("AZURE_TRANSLATION_ENDPOINT", "")
    kernel = sk.Kernel()
    deployment = os.getenv("AZURE_DIALOGUE_DEPLOYMENT", "gpt-4.1")
    kernel.add_service(
        AzureChatCompletion(
            service_id="default",
            api_key=api_key,
            deployment_name=deployment,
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
        logger.warning(
            "Azure AI Search environment variables missing; Search plugin not registered."
        )
    for plugin in plugins:
        kernel.add_plugin(plugin, plugin.__class__.__name__)
    return kernel


def create_agent(kernel: sk.Kernel, prompt: str) -> ChatCompletionAgent:
    settings = kernel.get_prompt_execution_settings_from_service_id(
        service_id="default"
    )
    settings.function_choice_behavior = FunctionChoiceBehavior.Auto()
    return ChatCompletionAgent(
        kernel=kernel,
        name="DialogueCreatorAgent",
        description="Gera falas em português relacionadas ao atendimento bancário.",
        instructions=prompt,
        arguments=KernelArguments(settings=settings),
    )


def _extract_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("JSON não encontrado") from exc


async def generate_dialogues(kernel: sk.Kernel, idioma: str) -> List[Dict[str, Any]]:
    case_files = ["case_01.json", "case_02.json", "case_03.json"]
    cases_content: Dict[str, Any] = {}
    for fname in case_files:
        fp = SRC / fname
        if not fp.exists():
            continue
        try:
            with open(fp, "r", encoding="utf-8") as handle:
                cases_content[fname] = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed loading %s: %s", fname, exc)

    jornada_content = None
    jf = SRC / "jornada.json"
    if jf.exists():
        try:
            with open(jf, "r", encoding="utf-8") as handle:
                jornada_content = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed loading jornada.json: %s", exc)

    base_prompt = render_prompt(BASE_PROMPT_TEMPLATE, base=str(SRC), idioma=idioma)
    prompt = render_prompt(
        DIALOGUE_AGENT_PROMPT_TEMPLATE,
        base_prompt=base_prompt,
        idioma=idioma,
    )
    agent = create_agent(kernel, prompt)

    payload = {
        "json_object": True,
        "instrucao": "Gerar falas",
        "cases": cases_content,
        "jornada": jornada_content,
    }
    history = ChatHistory()
    history.add_message(
        ChatMessageContent(
            role=AuthorRole.USER, content=json.dumps(payload, ensure_ascii=False)
        )
    )

    response_text = ""
    async for message in agent.invoke(messages=history.messages):  # type: ignore[arg-type]
        if message.role == AuthorRole.ASSISTANT:
            response_text += message.content.content

    try:
        dialogues = _extract_json(response_text)
        if not isinstance(dialogues, list):
            raise ValueError("Output não é lista de diálogos")
    except ValueError as exc:
        logger.error("Falha ao gerar diálogos: %s", exc)
        dialogues = [{"id": "1.1", "ator": "Cliente", "fala": "Olá"}]

    out_path = SRC / "dialogues.json"
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(dialogues, handle, ensure_ascii=False, indent=2)
    logger.info("Dialogues stored em %s (total=%d)", out_path, len(dialogues))
    return dialogues


async def main(idioma: str = "matis") -> None:  # pragma: no cover
    kernel = build_kernel()
    await generate_dialogues(kernel, idioma)


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(main())
