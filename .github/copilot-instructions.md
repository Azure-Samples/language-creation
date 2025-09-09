## GitHub Copilot Repository Custom Instructions

These instructions give Copilot extra context for proposing completions and PRs.

### Build & Test
* Primary working directory for this refactor phase: `apps/text_generation`.
* Install dependencies (Poetry if configured) otherwise: `pip install -e .` (future consolidation TBD).
* Run tests: `pytest -q` (integration tests skipped unless `RUN_INTEGRATION=1`).

### Language & Framework Preferences
* Python 3.11+
* Azure SDKs only (no raw HTTP) for: Search (`azure-search-documents`), Blob (`azure-storage-blob`), OpenAI (`azure-ai-openai`), Translator (`azure-ai-translation-text`), Document Intelligence (`azure-ai-documentintelligence`).
* Auth via `DefaultAzureCredential` only.

### Style
* Prefer dataclasses for domain models; Pydantic only for external I/O & settings.
* Keep functions small and pure; isolate side effects.
* Use descriptive but concise names (e.g. `chunk_pdf`, `score_report`).

### Refactor Policy
1. Create scaffolding / move files (no behavior changes).
2. Introduce adapters & settings unification.
3. Implement pipelines incrementally with tests.

### Glossary (Domain Terms)
* Chunk: window of N PDF pages for indexing.
* Dialogue: sequence of role-based utterances used for translation.
* Transliteration: generated candidate output in target indigenous language.
* Evaluation: numeric + qualitative scoring of generated outputs.

### Non-Goals
* Do NOT introduce heavyweight frameworks.
* Avoid premature micro-optimizations.

Keep PRs focused and under 400 changed lines when feasible.
