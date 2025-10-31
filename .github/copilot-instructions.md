## Repo purpose

This repository contains a small legal-document analysis project with three main pieces:
- `main.py` — a FastAPI service exposing endpoints for PDF text extraction, clause segmentation, clause classification (zero-shot), Q&A, summarization, and semantic similarity (SBERT).
- `train.py` — a Hugging Face/Transformers fine-tuning script (Question Answering) that expects CUAD/SQuAD-like JSON under `data/train.json`.
- helper scripts: `explore_data.py` (inspect the local CUAD-format json) and `clear_cache.py` (remove a corrupted HF dataset cache).

## Big-picture architecture (how things fit together)

- Data flow: `data/train.json` -> `explore_data.py`/`train.py` for offline model preparation. `main.py` loads pre-trained pipelines at startup (zero-shot, T5 Q&A, BART summarizer, SBERT) and exposes them over HTTP.
- Service boundaries: `main.py` is the runtime API. `train.py` is a separate CLI/train job — not invoked by the API. Models are loaded from Hugging Face by name (no local model artifacts currently checked into the repo).
- Why structured this way: separation between model training (heavy, offline) and serving (lightweight pipelines). Helper scripts exist to fix common HF dataset/cache issues.

## Key developer workflows

- Run the API in development (basic):

  ```powershell
  # from repo root
  python main.py
  # or use `uvicorn main:app --reload` to get auto-reload and proper ASGI server
  uvicorn main:app --reload --host 0.0.0.0 --port 8000
  ```

- Train / fine-tune QA model locally (small test run):

  ```powershell
  python train.py
  # ensure data/train.json is present and has the expected CUAD field 'data'
  ```

- Inspect the local CUAD-format data if you hit load issues:

  ```powershell
  python explore_data.py
  ```

- Clear corrupted Hugging Face dataset cache (if you see dataset/corruption errors):

  ```powershell
  python clear_cache.py
  ```

## Project-specific conventions & patterns

- Data shape: `data/train.json` is a CUAD/SQuAD-like file. The dataset loader in `explore_data.py` and `train.py` expects the JSON to have a top-level `data` key which contains a list of contract entries. Each entry has `title` and `paragraphs`, where `paragraphs` is a list of objects with `context` and `qas` arrays.

- Tokenization/training in `train.py`:
  - Uses `transformers` QA tokenization pattern: tokenizes (questions, contexts) with overflow/offset mapping to compute `start_positions` and `end_positions` per tokenized span.
  - If an example has no answer text the code sets start/end to the CLS index (this repo treats unanswerable as CLS fallback).
  - `max_length=512` and `stride=128` are used; adjust for longer contexts.

- FastAPI patterns in `main.py`:
  - Models are loaded at module import time (top-level). Expect longer cold-start time.
  - Endpoints accept Pydantic models (`RawTextInput`, `ClauseListInput`, `QAInput`, `ComparisonInput`).
  - Clause segmentation uses a simple regex-based split — review `segment_into_clauses` when adding new languages/formats.

## Integration points & external dependencies

- Hugging Face transformers pipelines (zero-shot, summarization, text2text for Q&A) are loaded by model name in `main.py` and `train.py`.
- `sentence-transformers` is used for semantic similarity in `main.py` (model `all-MiniLM-L6-v2`).
- Data uses `datasets.load_dataset('json', field='data')` — failures usually indicate the JSON shape differs or HF cache is corrupted.

## Examples & quick references (from code)

- Accessing first contract context (see `explore_data.py`):

  - example_contract['paragraphs'][0]['context']

- Zero-shot call pattern (in `main.py`):

  - classifier(text[:1024], candidate_labels) -> returns {'labels':[...], 'scores':[...]}.

- Train preprocessing gotcha (in `train.py`): answers are nested lists. The script pulls answers[0]['text'][0] and answers[0]['answer_start'][0]. If missing or empty, it stores empty lists and marks unanswerable examples.

## What an AI agent should do first (priority checklist)

1. Open `main.py` and `train.py` to understand runtime & training entry points.
2. Confirm `data/train.json` matches the CUAD shape (top-level `data` key). Use `explore_data.py` if unsure.
3. Use `uvicorn main:app --reload` to start the API and exercise endpoints (`/api/v1/segment_clauses`, `/api/v1/classify_clauses`, `/api/v1/compare_text`, `/api/v1/ask_question`).
4. If dataset load errors occur, run `python clear_cache.py` then retry `explore_data.py`.

## Do not change (non-obvious constraints)

- The tokenization logic in `train.py` expects offset mappings and the `overflow_to_sample_mapping` tokenization fields — when refactoring keep that interface.
- Model names used are chosen for accuracy/dev convenience; changing to a smaller model is acceptable for dev tests but document changes in this file.

If anything above is outdated or you'd like a different level of detail (examples, curl snippets, tests to add), tell me what to expand and I'll refine the file.
