"""Ingestão e indexação de PDFs usando Semantic Kernel para anotação de chunks.

Fluxo:
  1. Ler páginas do PDF
  2. Agrupar em janelas de 3 páginas (sem overlap)
  3. Agente (Semantic Kernel) limpa e classifica cada chunk retornando JSON
  4. Gerar embedding via Azure AI Inference
  5. Indexar no Azure AI Search (texto + vetor)
"""

from __future__ import annotations

import os
import re
import json
import glob
import asyncio
import logging
from typing import Any, Dict, List, Optional, Sequence

from dotenv import find_dotenv, load_dotenv
from pypdf import PdfReader

import semantic_kernel as sk
from semantic_kernel.agents import ChatCompletionAgent  # pylint: disable=no-name-in-module
from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
from semantic_kernel.connectors.ai import FunctionChoiceBehavior
from semantic_kernel.functions.kernel_arguments import KernelArguments


load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class ChunkAnnotator:
    def __init__(self, config: AppConfig):
        self._kernel = sk.Kernel()
        if config.azure_foundry_url and config.azure_foundry_key:
            service = AzureChatCompletion(
                service_id="annotator",
                api_key=config.azure_foundry_key,
                deployment_name=config.chat_deployment,
                endpoint=config.azure_foundry_url,
            )
            self._kernel.add_service(service)
        settings = self._kernel.get_prompt_execution_settings_from_service_id("annotator")
        settings.function_choice_behavior = FunctionChoiceBehavior.Auto()
        self._agent = ChatCompletionAgent(
            kernel=self._kernel,
            name="PDFAnnotatorAgent",
            instructions=ANNOTATION_SYSTEM_PROMPT,
            description="Limpa e classifica chunks",
            arguments=KernelArguments(settings=settings),
        )

    async def annotate(self, chunk: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        user_prompt = json.dumps(
            {
                "chunk": chunk.get("raw", "")
            }, ensure_ascii=False)
        out_text = ""
        try:
            async for msg in self._agent.invoke(messages=[sk.contents.ChatMessageContent(role=sk.contents.AuthorRole.USER, content=user_prompt)]):  # type: ignore[attr-defined]
                if msg.content.content:
                    out_text += msg.content.content
        except (ValueError, RuntimeError, OSError) as exc:  # pragma: no cover
            logger.error("Erro invocando agente: %s", exc)
            return None
        cleaned = out_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9]*", "", cleaned).strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
        try:
            data = json.loads(cleaned)
            if not all(k in data for k in ("chunk_clean", "language_concept", "topic")):
                raise ValueError("Campos obrigatórios ausentes")
            data["chunk_id"] = chunk["chunk_id"]
            data["file_name"] = chunk.get("file_name")
            data["page_number"] = chunk.get("page_number")
            return data
        except (ValueError, json.JSONDecodeError) as exc:  # pragma: no cover
            logger.warning("Falha parse anotação %s: %s", chunk.get("chunk_id"), exc)
            return None