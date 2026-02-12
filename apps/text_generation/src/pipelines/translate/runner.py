"""Fine-tuning workflow for translation models using Azure AI Foundry.

Based on guidance from:
https://learn.microsoft.com/en-us/azure/ai-foundry/how-to/fine-tune-serverless?tabs=chat-completion&pivots=programming-language-python
"""

from __future__ import annotations

import json
import os
import random
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import util as importlib_util
from pathlib import Path
from string import Template
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from azure.identity import DefaultAzureCredential

from src import logger

MLClient = None  # type: ignore[assignment]
AssetTypes = None  # type: ignore[assignment]
Data = None  # type: ignore[assignment]
FineTuningTaskType = None  # type: ignore[assignment]
create_finetuning_job = None  # type: ignore[assignment]

if (
    importlib_util.find_spec("azure.ai.ml") is not None
):  # pragma: no cover - optional dependency
    from azure.ai.ml import MLClient as _MLClient  # type: ignore[import]
    from azure.ai.ml.constants import AssetTypes as _AssetTypes  # type: ignore[import]
    from azure.ai.ml.entities import Data as _Data  # type: ignore[import]
    from azure.ai.ml.finetuning import (
        FineTuningTaskType as _FineTuningTaskType,  # type: ignore[import]
    )
    from azure.ai.ml.finetuning import create_finetuning_job as _create_finetuning_job

    MLClient = _MLClient
    AssetTypes = _AssetTypes
    Data = _Data
    FineTuningTaskType = _FineTuningTaskType
    create_finetuning_job = _create_finetuning_job


LOGGER = logger

THIS_DIR = Path(__file__).resolve().parent
PIPELINES_DIR = THIS_DIR.parent
TRANSLITERATIONS_DIR = PIPELINES_DIR / "transliteracoes" / "transliteracoes"
TRANSLATIONS_OUTPUT_DIR = THIS_DIR / "artifacts"
TRANSLATIONS_OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

PROMPT_CACHE: Optional[Tuple[Template, str, str]] = None


@dataclass(frozen=True)
class FineTuningExample:
    source_text: str
    target_text: str
    source_language: str
    target_language: str
    target_alias: str
    metadata: Dict[str, Any]


@dataclass(frozen=True)
class FineTuningDataset:
    train_path: Path
    validation_path: Optional[Path]
    train_count: int
    validation_count: int


@dataclass(frozen=True)
class FineTuningJobSummary:
    job_name: str
    display_name: str
    status: str
    output_model_name: str
    training_examples: int
    validation_examples: int
    submitted_at: str
    language: str


@dataclass(frozen=True)
class FineTuningConfig:
    subscription_id: str
    resource_group: str
    workspace_name: str
    registry_name: Optional[str]
    base_model_id: Optional[str]
    base_model_name: Optional[str]
    base_model_version: Optional[str]
    base_model_label: str
    experiment_name: str
    output_model_prefix: str
    job_prefix: str
    train_dataset_name: str
    validation_dataset_name: str
    dataset_version: str
    validation_split: float
    hyperparameters: Dict[str, str]

    @classmethod
    def from_env(cls) -> "FineTuningConfig":
        subscription_id = os.getenv("AZURE_ML_SUBSCRIPTION_ID") or os.getenv(
            "AZURE_SUBSCRIPTION_ID"
        )
        resource_group = os.getenv("AZURE_ML_RESOURCE_GROUP") or os.getenv(
            "AZURE_RESOURCE_GROUP"
        )
        workspace_name = (
            os.getenv("AZURE_ML_WORKSPACE_NAME")
            or os.getenv("AZURE_AI_PROJECT_NAME")
            or os.getenv("AZURE_PROJECT_NAME")
        )
        if not subscription_id or not resource_group or not workspace_name:
            raise RuntimeError(
                "Azure ML configuration missing. Set AZURE_ML_SUBSCRIPTION_ID, AZURE_ML_RESOURCE_GROUP, and AZURE_ML_WORKSPACE_NAME."
            )

        registry_name = os.getenv("AZURE_ML_REGISTRY_NAME")
        base_model_id = os.getenv("AZURE_ML_BASE_MODEL_ID")
        base_model_name = os.getenv("AZURE_ML_BASE_MODEL_NAME")
        base_model_version = os.getenv("AZURE_ML_BASE_MODEL_VERSION")
        base_model_label = os.getenv("AZURE_ML_BASE_MODEL_LABEL", "latest")

        experiment_name = os.getenv(
            "AZURE_ML_EXPERIMENT_NAME", "translation-finetuning"
        )
        output_model_prefix = os.getenv(
            "AZURE_ML_OUTPUT_MODEL_PREFIX", "translation-ft"
        )
        job_prefix = os.getenv("AZURE_ML_JOB_PREFIX", "translation-ft")
        train_dataset_name = os.getenv(
            "AZURE_ML_TRAIN_DATASET_NAME", "translation-ft-train"
        )
        validation_dataset_name = os.getenv(
            "AZURE_ML_VALIDATION_DATASET_NAME", f"{train_dataset_name}-validation"
        )
        dataset_version = datetime.utcnow().strftime("%Y%m%d%H%M%S")

        validation_split_env = os.getenv("AZURE_ML_VALIDATION_SPLIT")
        try:
            validation_split = (
                float(validation_split_env) if validation_split_env else 0.1
            )
        except ValueError:
            validation_split = 0.1
        validation_split = max(0.0, min(validation_split, 0.5))

        hyperparameters = {
            "per_device_train_batch_size": os.getenv("AZURE_ML_FT_BATCH_SIZE", "1"),
            "learning_rate": os.getenv("AZURE_ML_FT_LEARNING_RATE", "0.00002"),
            "num_train_epochs": os.getenv("AZURE_ML_FT_EPOCHS", "1"),
        }

        return cls(
            subscription_id=subscription_id,
            resource_group=resource_group,
            workspace_name=workspace_name,
            registry_name=registry_name,
            base_model_id=base_model_id,
            base_model_name=base_model_name,
            base_model_version=base_model_version,
            base_model_label=base_model_label,
            experiment_name=experiment_name,
            output_model_prefix=output_model_prefix,
            job_prefix=job_prefix,
            train_dataset_name=train_dataset_name,
            validation_dataset_name=validation_dataset_name,
            dataset_version=dataset_version,
            validation_split=validation_split,
            hyperparameters=hyperparameters,
        )


def _load_translation_prompts() -> Tuple[Template, str, str]:
    global PROMPT_CACHE
    if PROMPT_CACHE:
        return PROMPT_CACHE

    translation_src = (
        Path(__file__).resolve().parents[4] / "translation" / "src" / "prompts.py"
    )
    if not translation_src.exists():
        raise FileNotFoundError(
            f"Translation prompts module not found at {translation_src}. Ensure translation app is available."
        )

    spec = importlib_util.spec_from_file_location(
        "translation_prompts", translation_src
    )
    if not spec or not spec.loader:
        raise RuntimeError("Failed to load translation prompts module specification.")
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)

    base_prompt = getattr(module, "BASE_PROMPT", None)
    prompt_matses = getattr(module, "PROMPT_MATSES", "")
    prompt_matis = getattr(module, "PROMPT_MATIS", "")

    if not isinstance(base_prompt, Template):
        base_prompt = Template(str(base_prompt))

    PROMPT_CACHE = (base_prompt, str(prompt_matses), str(prompt_matis))
    return PROMPT_CACHE


def _resolve_language_tokens(target: str) -> Tuple[str, str]:
    token = (target or "").strip().lower()
    code_map = {
        "matis": "mtq",
        "mtq": "mtq",
        "matses": "mtr",
        "mtr": "mtr",
        "portugues": "pt-br",
        "pt-br": "pt-br",
    }
    code = code_map.get(token, token or "mtq")
    alias_map = {
        "mtq": "matis",
        "mtr": "matses",
        "pt-br": "portugues",
    }
    alias = alias_map.get(code, token or code)
    return code, alias


def _system_prompt_for_language(language_alias: str) -> str:
    base_prompt, prompt_matses, prompt_matis = _load_translation_prompts()
    rendered = base_prompt.substitute(language=language_alias)
    appendix = prompt_matses if language_alias.lower() == "matses" else prompt_matis
    return f"{rendered}{appendix}"


def _user_prompt(source_language: str, target_language: str, text: str) -> str:
    payload = (text or "").strip()
    return f"Translate the following text from {source_language} into {target_language}.\n\n{payload}"


def _load_transliteration_results(language: str) -> List[Dict[str, Any]]:
    bundle_path = TRANSLITERATIONS_DIR / "transliterations_all.json"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Transliteration bundle not found: {bundle_path}")
    with open(bundle_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    language_token = (language or "").lower()
    return [
        item
        for item in payload
        if str(item.get("idioma", "")).lower() == language_token
    ]


def _collect_examples(
    results: Sequence[Dict[str, Any]], language: str
) -> List[FineTuningExample]:
    examples: List[FineTuningExample] = []
    target_code, target_alias = _resolve_language_tokens(language)
    for result in results:
        if str(result.get("status", "")).lower() != "aceito":
            continue
        dialogue = result.get("dialogo") if isinstance(result, dict) else None
        transliteration = (
            result.get("transliteracao") if isinstance(result, dict) else None
        )
        items = (
            transliteration.get("itens") if isinstance(transliteration, dict) else None
        )
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            source_text = item.get("portugues") or item.get("fala")
            if not source_text and isinstance(dialogue, dict):
                source_text = dialogue.get("fala")
            target_text = (
                item.get(target_alias)
                or item.get(target_code)
                or item.get(language)
                or item.get(target_alias.capitalize())
            )
            if not source_text or not target_text:
                continue
            examples.append(
                FineTuningExample(
                    source_text=str(source_text).strip(),
                    target_text=str(target_text).strip(),
                    source_language="pt-br",
                    target_language=target_code,
                    target_alias=target_alias,
                    metadata={
                        "dialogue_id": (
                            (dialogue or {}).get("id")
                            if isinstance(dialogue, dict)
                            else None
                        )
                    },
                )
            )
    return examples


def _example_to_messages(example: FineTuningExample) -> Dict[str, Any]:
    return {
        "messages": [
            {
                "role": "system",
                "content": _system_prompt_for_language(example.target_alias),
            },
            {
                "role": "user",
                "content": _user_prompt(
                    example.source_language,
                    example.target_language,
                    example.source_text,
                ),
            },
            {"role": "assistant", "content": example.target_text},
        ]
    }


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def _prepare_datasets(
    language: str, results: Sequence[Dict[str, Any]], config: FineTuningConfig
) -> FineTuningDataset:
    examples = _collect_examples(results, language)
    if not examples:
        raise ValueError(
            "No approved transliterations available to build fine-tuning dataset."
        )

    rng = random.Random(42)
    rng.shuffle(examples)

    train_cutoff = len(examples)
    if 0.0 < config.validation_split < 0.5 and len(examples) > 1:
        proposed = int(len(examples) * (1.0 - config.validation_split))
        train_cutoff = max(1, min(len(examples) - 1, proposed))

    train_examples = examples[:train_cutoff]
    validation_examples = (
        examples[train_cutoff:] if train_cutoff < len(examples) else []
    )

    language_token = re.sub(r"[^0-9a-zA-Z]+", "_", language).strip("_") or "idioma"
    timestamp = config.dataset_version
    train_path = TRANSLATIONS_OUTPUT_DIR / f"train_{language_token}_{timestamp}.jsonl"
    validation_path = (
        TRANSLATIONS_OUTPUT_DIR / f"validation_{language_token}_{timestamp}.jsonl"
    )

    train_count = _write_jsonl(
        train_path, (_example_to_messages(example) for example in train_examples)
    )
    validation_count = 0
    if validation_examples:
        validation_count = _write_jsonl(
            validation_path,
            (_example_to_messages(example) for example in validation_examples),
        )
    else:
        validation_path = None

    return FineTuningDataset(
        train_path=train_path,
        validation_path=validation_path,
        train_count=train_count,
        validation_count=validation_count,
    )


def _sanitize_identifier(raw: str, max_length: int) -> str:
    token = re.sub(r"[^0-9a-zA-Z-]+", "-", raw).strip("-")
    token = re.sub(r"-+", "-", token)
    return token[:max_length] if len(token) > max_length else token or "ft-job"


def _register_dataset(
    client: Any, path: Path, name: str, version: str, description: str
) -> str:
    if AssetTypes is None or Data is None:
        raise RuntimeError(
            "azure-ai-ml is required to register fine-tuning datasets. Install the package first."
        )
    asset = Data(
        path=str(path),
        type=AssetTypes.URI_FILE,
        description=description,
        name=name,
        version=version,
    )
    created = client.data.create_or_update(asset)
    return getattr(created, "id", None) or str(created)


def _resolve_base_model_id(
    config: FineTuningConfig, credential: DefaultAzureCredential
) -> str:
    if config.base_model_id:
        return config.base_model_id
    if MLClient is None:
        raise RuntimeError(
            "azure-ai-ml not available to resolve base model. Install the package and retry."
        )
    if not config.base_model_name or not config.registry_name:
        raise RuntimeError(
            "Provide AZURE_ML_BASE_MODEL_ID or AZURE_ML_BASE_MODEL_NAME together with AZURE_ML_REGISTRY_NAME."
        )
    registry_client = MLClient(credential, registry_name=config.registry_name)
    try:
        if config.base_model_version:
            model = registry_client.models.get(
                config.base_model_name, version=config.base_model_version
            )
        else:
            model = registry_client.models.get(
                config.base_model_name, label=config.base_model_label
            )
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"Failed to locate base model '{config.base_model_name}' in registry '{config.registry_name}'."
        ) from exc
    model_id = getattr(model, "id", None)
    if not model_id:
        raise RuntimeError("Base model resolved from registry is missing an id.")
    return model_id


def _build_job_identifiers(
    config: FineTuningConfig, language: str
) -> Tuple[str, str, str]:
    suffix = f"{language}-{config.dataset_version}-{uuid.uuid4().hex[:6]}".lower()
    job_name = _sanitize_identifier(f"{config.job_prefix}-{suffix}", 60)
    display_name = f"{config.job_prefix}-{language}-{config.dataset_version}"[:250]
    output_prefix = _sanitize_identifier(
        f"{config.output_model_prefix}-{language}-{config.dataset_version}", 120
    )
    return job_name, display_name, output_prefix


def _submit_job(
    language: str, config: FineTuningConfig, dataset: FineTuningDataset
) -> FineTuningJobSummary:
    if MLClient is None or create_finetuning_job is None or FineTuningTaskType is None:
        raise RuntimeError(
            "azure-ai-ml not available. Install 'azure-ai-ml>=1.19.0' to submit fine-tuning jobs."
        )

    credential = DefaultAzureCredential()
    try:
        workspace_client = MLClient(
            credential=credential,
            subscription_id=config.subscription_id,
            resource_group_name=config.resource_group,
            workspace_name=config.workspace_name,
        )

        model_id = _resolve_base_model_id(config, credential)

        train_asset_id = _register_dataset(
            workspace_client,
            dataset.train_path,
            config.train_dataset_name,
            config.dataset_version,
            f"Training dataset generated from transliterations ({language}).",
        )

        validation_asset_id: Optional[str] = None
        if (
            dataset.validation_path
            and dataset.validation_count > 0
            and config.validation_split > 0
        ):
            validation_asset_id = _register_dataset(
                workspace_client,
                dataset.validation_path,
                config.validation_dataset_name,
                config.dataset_version,
                f"Validation dataset generated from transliterations ({language}).",
            )

        job_name, display_name, output_prefix = _build_job_identifiers(config, language)

        job_kwargs: Dict[str, Any] = {
            "task": FineTuningTaskType.CHAT_COMPLETION,
            "training_data": train_asset_id,
            "model": model_id,
            "display_name": display_name,
            "name": job_name,
            "experiment_name": config.experiment_name,
            "output_model_name_prefix": output_prefix,
            "hyperparameters": config.hyperparameters,
            "tags": {"language": language, "source": "transliteracoes"},
            "properties": {"dataset_version": config.dataset_version},
        }
        if validation_asset_id:
            job_kwargs["validation_data"] = validation_asset_id

        job = create_finetuning_job(**job_kwargs)
        created_job = workspace_client.jobs.create_or_update(job)
        job_details = workspace_client.jobs.get(created_job.name)

        status = (
            getattr(job_details, "status", getattr(created_job, "status", "unknown"))
            or "unknown"
        )
        outputs = (
            getattr(created_job, "outputs", {})
            if hasattr(created_job, "outputs")
            else {}
        )
        registered = (
            outputs.get("registered_model") if isinstance(outputs, dict) else None
        )
        model_name = getattr(registered, "name", "") if registered else ""
        if not model_name and hasattr(job_details, "outputs"):
            registered_details = (
                job_details.outputs.get("registered_model")
                if isinstance(job_details.outputs, dict)
                else None
            )
            if registered_details:
                model_name = getattr(registered_details, "name", "") or getattr(
                    registered_details, "asset_name", ""
                )

        summary = FineTuningJobSummary(
            job_name=created_job.name,
            display_name=getattr(created_job, "display_name", display_name)
            or display_name,
            status=status,
            output_model_name=model_name or output_prefix,
            training_examples=dataset.train_count,
            validation_examples=dataset.validation_count,
            submitted_at=datetime.utcnow().isoformat(timespec="seconds"),
            language=language,
        )
        LOGGER.info(
            "Fine-tuning job submitted language=%s job=%s status=%s base_model=%s output_model=%s",
            language,
            summary.job_name,
            summary.status,
            model_id,
            summary.output_model_name,
        )
        return summary
    finally:
        try:
            credential.close()
        except Exception:  # pragma: no cover - best effort cleanup
            LOGGER.debug("Failed to close Azure credential", exc_info=True)


def _persist_summary(summary: FineTuningJobSummary) -> Path:
    TRANSLATIONS_OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    path = (
        TRANSLATIONS_OUTPUT_DIR / f"finetune_{summary.language}_{summary.job_name}.json"
    )
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, ensure_ascii=False, indent=2)
    latest_path = TRANSLATIONS_OUTPUT_DIR / "latest.json"
    with open(latest_path, "w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, ensure_ascii=False, indent=2)
    return path


def run(language: str) -> Optional[FineTuningJobSummary]:
    config = FineTuningConfig.from_env()
    results = _load_transliteration_results(language)
    dataset = _prepare_datasets(language, results, config)
    summary = _submit_job(language, config, dataset)
    persisted = _persist_summary(summary)
    LOGGER.info("Fine-tuning metadata persisted at %s", persisted)
    return summary


def main(language: str = "matis") -> None:  # pragma: no cover
    summary = run(language)
    if summary:
        LOGGER.info(
            "Fine-tuning queued: job=%s model=%s status=%s",
            summary.job_name,
            summary.output_model_name,
            summary.status,
        )


if __name__ == "__main__":  # pragma: no cover
    main()
