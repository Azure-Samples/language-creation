# Architecture Overview

## Purpose

This document provides a deeper technical blueprint for the Language Creation Platform beyond the README narrative. It captures guiding principles, component responsibilities, data flows, and extensibility paths for bootstrapping orthography, semantics, and morphosyntax for predominantly oral, low‑resource languages.

## Design Goals

1. Rapid bootstrapping from near‑zero textual resources.
2. Traceable provenance of synthetic artefacts (who/when/how generated).
3. Separation of concerns: prompt formulation vs evaluation vs persistence.
4. Incremental refinement loops (orthography → transcription → translation → synthesis → validation).
5. Cloud‑native security via `DefaultAzureCredential` (no embedded secrets).
6. Pluggable model backends (Azure OpenAI, future fine‑tuned local models) without API surface churn.

## Core Principles

| Principle | Rationale | Implementation Tactics |
|-----------|-----------|------------------------|
| Deterministic Pipelines | Reproducibility & scientific comparison | Versioned JSONL artefacts, parameter hashing, treatment abstraction |
| Minimal Side Effects | Easier unit testing & reasoning | Pure functions in domain/pipeline layers; adapters isolate I/O |
| Progressive Enrichment | Avoid premature formalization | Layer glosses/morphology after base transliteration stability |
| Human-in-the-Loop | Cultural & linguistic accuracy | Feedback annotations integrated into scoring & prompt updates |
| Vendor-Agnostic Abstraction | Future portability | Thin wrappers over Azure SDKs; avoid raw REST coupling |

## High-Level Component Map

```text
+-------------------------+        +---------------------------+
| Ingestion Layer         |        | Azure Resources           |
|  - PDF/Text chunking    |        |  - OpenAI Deployments     |
|  - Dialogue assembly    |        |  - Speech (ASR / TTS)     |
+------------+------------+        |  - Blob Storage           |
             |                     |  - AI Search (future)     |
             v                     +---------------------------+
+-------------------------+        +---------------------------+
| Transliteration Engine  | -----> | Artefact Store (Blob)     |
|  - Prompt templates     |        |  - JSONL / logs           |
|  - Treatments (variants)|        |  - Audio assets           |
+------------+------------+        +------------+--------------+
             |                                      |
             v                                      v
+-------------------------+        +---------------------------+
| Evaluation & Scoring    |        | Feedback / Annotation     |
|  - Consistency checks   | <----- |  - Human review           |
|  - Semantic plausibility|        |  - Correction metadata    |
+------------+------------+        +------------+--------------+
             |                                      |
             v                                      v
+-------------------------+        +---------------------------+
| Enrichment Layer        |        | Fine-Tuning Pipelines     |
|  - Morphology hints     | -----> |  - Whisper ASR            |
|  - Gloss generation     |        |  - LLM Translation        |
+------------+------------+        |  - Speech Synthesis       |
             |                     +---------------------------+
             v
+-------------------------+
| Deployment & Infra IaC  |
|  - Bicep / Terraform    |
|  - Observability / Net  |
+-------------------------+
```

## Data Flow (Narrative)

1. Raw field audio & supplementary notes are ingested and chunked into dialogue units (preserving speaker turns, timestamps).
2. Dialogue segments feed transliteration prompts; multiple treatments explore orthographic variants.
3. Generated candidates are evaluated: internal consistency rules + scoring prompts + human annotations.
4. Accepted artefacts form a seed corpus; enrichment adds morphology and gloss layers.
5. Corpus powers ASR fine‑tuning (Whisper/Azure Speech), improving transcription fidelity.
6. Reliable transcriptions feed translation prompts with few‑shot exemplars + back‑translation validation.
7. Final translations rendered to audio with SSML; synthesized outputs re-enter validation loop.
8. Iterative corrections adjust prompt templates, scoring heuristics, and (eventually) model fine‑tuning parameters.

## Key Modules

| Module | Path | Responsibility |
|--------|------|----------------|
| Ingestion Scripts | `apps/text_generation/src/ingest_data/` | Load, parse, chunk source documents & transcripts |
| Prompt Templates | `apps/text_generation/src/prompts.py` | Centralized definitions for transliteration, evaluation, translation |
| Treatment Abstraction | `apps/text_generation/src/treatment.py` | Parameter + prompt variant orchestration & tracking |
| Domain Models | `apps/text_generation/src/domain/` | Dataclasses for Dialogue, TransliterationCandidate, Score, etc. |
| Blob Adapter | `apps/text_generation/src/blob.py` | Uniform persistence & retrieval of artefacts to Azure Blob Storage |
| Pipelines | `apps/text_generation/src/pipelines/` | Multi-step orchestration (generation, evaluation, enrichment) |
| Configurations | `apps/text_generation/src/configurations.py` | Environment & credential resolution via Pydantic / dataclasses |
| Utilities | `apps/text_generation/src/utils.py` | Logging, timestamping, file/helpers, hashing for provenance |
| Tests | `apps/text_generation/src/tests/` | Unit tests & (gated) integration tests |

## Treatment Mechanism

A Treatment encapsulates a controlled experimental variant:

- Prompt template ID
- Model deployment name
- Parameter set (temperature, max tokens, top_p, etc.)
- Optional orthographic constraint list
- Hash for provenance (`sha256(prompt + params + version)`)

This enables A/B or multi-variant comparison. Results stored with treatment metadata allow regression tracking.

## Evaluation Strategy

Combination of automated + human:

- Inventory Checks: Character set adherence, illegal bigram detection.
- Structural Metrics: Syllable count variance vs expected phonotactics.
- Semantic Prompts: Azure OpenAI judging closeness of variants to glossed intent.
- Human Oversight: Accept/Reject flags + free-form notes integrated into future scoring weight adjustments.

## Fine-Tuning Interfaces

Whisper / Speech fine-tuning expects aligned (audio, text) pairs exported from the transliteration acceptance set. A staging script (to be expanded) prepares manifest JSON including:

```json
{
      "audio_uri": "https://.../blob/path.wav",
      "transcription": "emergent orthography form",
      "language_tag": "x-lang",
      "quality_score": 0.92
}
```

Scores < threshold can be excluded to reduce noise.

## Security & Identity

- No secrets in code; rely on `DefaultAzureCredential` chain.
- Role assignments via IaC for least privilege (Blob Data Contributor for artefact container, OpenAI User for model endpoints).
- Separation of experimentation vs production resource groups; network isolation via VNet modules.

## Observability

- Centralized logging (structured JSON) shipped to Log Analytics.
- Artefact lineage tracked via metadata: `treatment_id`, `source_dialogue_id`, `evaluation_scores`.
- Future: Add tracing spans around prompt execution & scoring phases.

## Extensibility Paths

| Feature | Rationale | Approach |
|---------|-----------|----------|
| Retrieval Augmentation | Ground translation with cultural corpora | Add vector store (Azure AI Search + embeddings) & context assembly stage |
| Orthography Consensus Dashboard | Community validation | Web UI aggregating variant frequency & acceptance metrics |
| Morphological Analyzer | Deeper grammatical checks | Introduce rule-based + prompt-assisted affix segmentation module |
| Active Learning Loop | Efficient annotation | Suggest low-confidence samples to human reviewers first |
| Multi-Lingual Bridge | Cross-language borrowing insights | Add pivot translations (Portuguese ↔ English ↔ target) for triangulation |

## Sequence Diagram (Prompt Cycle)

```text
User/Annotator
    |
    | (1) Provide raw audio & notes
    v
Ingestion ----> Dialogue Objects ----> Transliteration Pipeline
                                        |  (treatments expanded)
                                        v
                                  Candidate Set
                                        |
                              Evaluation & Scoring
                                        |  (human feedback merges)
                                        v
                                   Accepted Set
                                        |
                                   Enrichment Layer
                                        |
                                   Fine-Tuning Prep ----> ASR Model
                                        |                           |
                                        |                           v
                                        |                     Improved Transcriptions
                                        v                           |
                                  Translation Pipeline  <------------
                                        |
                                  Synthesized Speech (SSML)
                                        |
                                Human Validation Loop (repeat)
```

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| Orthography Drift | Inconsistent corpus harms models | Enforce inventory checks + consensus scoring threshold |
| Cultural Misrepresentation | Loss of trust & adoption | Human review + community feedback gates release |
| Overfitting Synthetic Noise | Poor generalization | Quality score filtering; incremental fine-tuning batches |
| Credential Misconfiguration | Access failures | IaC role assignment + pre-flight environment diagnostics |
| Data Sovereignty Concerns | Legal/ethical issues | Opt-in partitioning; anonymization pipeline |

## Roadmap Alignment

Architecture supports incremental expansions listed in README roadmap (retrieval augmentation, STT/TTS, dashboards). Each new layer plugs into existing evaluation + provenance tracking.

## Summary

This architecture converts sparse oral inputs into a disciplined, evaluable multimodal corpus that iteratively improves transcription, translation, and synthesis quality while preserving cultural integrity and reproducibility.

---
Maintained with an emphasis on transparency, iteration, and community partnership.
