"""Ingest and annotate PDF chunks using a Semantic Kernel based agent.

This module exposes the ChunkAnnotator class which uses a configured Semantic
Kernel/Chat completion service to clean and classify text chunks extracted from
PDF files. The annotator expects the agent to return a JSON object containing
at least the keys ``chunk_clean``, ``language_concept`` and ``topic``. The
returned dictionary will be augmented with ``chunk_id``, ``file_name`` and
``page_number`` before being returned by ``annotate``.

Examples (non-executable):

    The agent should return JSON like::

        {
            "chunk_clean": "Cleaned text...",
            "language_concept": "Navajo",
            "topic": "Ceremony"
        }

    The ``annotate`` method will attach ``chunk_id``, ``file_name`` and
    ``page_number`` to this structure before returning it.
"""

from __future__ import annotations

import re
import json
import logging
from typing import Any, Optional, Sequence

from dotenv import find_dotenv, load_dotenv

from azure.identity.aio import DefaultAzureCredential
from semantic_kernel.agents import AzureAIAgent, AzureAIAgentSettings  # pylint: disable=no-name-in-module

from src.config.settings import AppSettings
from src.domain.prompts import ANNOTATION_SYSTEM_PROMPT


load_dotenv(find_dotenv())
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


class ChunkAnnotator:
    """
    A helper class that delegates to a Semantic Kernel chat completion agent to
    produce cleaned and classified chunk annotations.

    The annotator wraps the Kernel agent and exposes a single async ``annotate``
    method that accepts a chunk dict and returns a structured annotation dict or
    ``None`` in case of failure to obtain or parse a valid response.
    """
    def __init__(self, config: AppSettings):
        self._agent: AzureAIAgent
        self.agent_settings = AzureAIAgentSettings(
            model_deployment_name=config.foundry.chat_model,
            endpoint=config.foundry.foundry_endpoint
        )

    async def _create_agent(self):        
        async with (
            DefaultAzureCredential() as creds,
            AzureAIAgent.create_client(credential=creds) as client
        ):
            annotation_definitions = await client.agents.create_agent(
                model= self.agent_settings.model_deployment_name,
                name="annotation_agent",
                instructions=ANNOTATION_SYSTEM_PROMPT
            )
            self._agent = AzureAIAgent(
                client=client,
                definition=annotation_definitions
            )

    async def annotate(self, chunk: dict[str, Any]) -> Optional[dict[str, Any]]:
        thread = None
        await self._create_agent()
        user_prompt = json.dumps(
            {
                "chunk": chunk.get("raw", "")
            }, ensure_ascii=False
        )
        out_text = ""
        try:
            async for msg in self._agent.invoke(messages=[]):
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


class SlidingWindowChunker:
    def __init__(self, window_size: int = 3, overlapping: bool = False):
        self.window_size = max(1, window_size)
        self.overlapping = overlapping

    def build_chunks(self, pages: Sequence[str]) -> list[dict[str, Any]]:
        n = len(pages)
        if n == 0:
            return []
        res: list[dict[str, Any]] = []
        w = self.window_size
        if self.overlapping:
            for i in range(0, n - w + 1):
                group = pages[i : i + w]
                res.append(
                    {
                        "chunk_id": _short_id(),
                        "start_page": i + 1,
                        "end_page": i + w,
                        "raw": "\n".join(group),
                    }
                )
        else:
            page_index = 0
            while page_index < n:
                group = pages[page_index : page_index + w]
                start = page_index + 1
                end = start + len(group) - 1
                res.append(
                    {
                        "chunk_id": _short_id(),
                        "start_page": start,
                        "end_page": end,
                        "raw": "\n".join(group),
                    }
                )
                page_index += w
        return res

    @staticmethod
    def prepare_batch(file_name: str, page_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for c in page_chunks:
            c["file_name"] = file_name
            c["page_number"] = f"{c['start_page']}-{c['end_page']}"
        return page_chunks
