# SHL Assessment Recommender

FastAPI service that recommends SHL assessments from a local product catalog, with a local evaluation harness.

## Local setup

1) Clone the repo.
2) Install dependencies:
   - `pip install -r requirements.txt`
3) Create your env file:
   - `cp .env.example .env` (or create `.env` manually on Windows)
   - Set `GEMINI_API_KEY` and/or `GROQ_API_KEY`.
4) Preprocess the catalog:
   - `python preprocess.py`
5) Build the FAISS index artifacts:
   - `python build_index.py`
6) Start the API:
   - `uvicorn main:app --reload`

> Note: `catalog_processed.json` should be committed. `catalog.index` and `catalog_items.pkl` are generated and should not be committed.

## Running the eval harness

The harness replays the user turns from the trace files in `eval/traces/` and checks the final shortlist against each trace's `ground_truth`.

- Run:
  - `python -m eval.run_eval`

Outputs:
- Writes results to `eval/results.json`.

## Deploying to Render

1) Connect this repo to Render.
2) Create a new **Web Service**.
3) Render will use `render.yaml` automatically.
4) In Render service settings, set environment variables:
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
5) Deploy.

Render will:
- Install dependencies
- Run `python preprocess.py`
- Run `python build_index.py`
- Start the service via Uvicorn

## API reference

### `GET /health`

Response (200):

```json
{ "status": "ok" }
```

### `POST /chat`

Request body:

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

Response body:

```json
{
  "reply": "...",
  "recommendations": [
    {
      "name": "...",
      "test_type": "K",
      "keys": "Knowledge & Skills",
      "duration": "9 minutes",
      "languages": "English (USA)",
      "url": "https://..."
    }
  ],
  "end_of_conversation": false
}
```

## Project structure

- `main.py` — FastAPI app (`/health`, `/chat`) and startup loading of index artifacts.
- `schemas.py` — Pydantic request/response models and helper constructors.
- `extractor.py` — Intent/constraint extraction from the conversation.
- `retriever.py` — FAISS-based retrieval and recommendation formatting.
- `generator.py` — LLM-backed response text generation.
- `guards.py` — Safety/guardrail checks.
- `preprocess.py` — Build `catalog_processed.json` from `shl_product_catalog.json`.
- `build_index.py` — Build `catalog.index` and `catalog_items.pkl` from `catalog_processed.json`.
- `catalog_processed.json` — Processed catalog used for indexing (commit this).
- `eval/run_eval.py` — Local evaluation harness.
- `eval/traces/` — Ground-truth conversational traces used by the harness.
- `sample_conversations/` — Public reference conversations used to populate traces.
- `render.yaml` — Render deployment configuration (Python runtime).
- `.env.example` — Example env vars.
- `.gitignore` — Git ignore rules.
- `requirements.txt` — Python dependencies.
