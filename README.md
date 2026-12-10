# ShopEasy RAG

ShopEasy RAG is a FastAPI web application for demonstrating retrieval-augmented generation (RAG) with a small knowledge base, multiple search strategies, Groq and Gemini models, session history, model comparison, and usage statistics.

The application includes:

- A chat interface with persistent sessions
- Keyword, vector, hybrid, and reranked search
- Groq and Gemini model selection
- A model-to-model comparison page with a neutral LLM judge
- A data page that exposes the source sentences and generated chunks
- A dashboard for token usage, requests, failures, and activity
- JSON-backed storage with no database server required

## Pages

| Page | URL | Purpose |
| --- | --- | --- |
| Dashboard | `/dashboard` | Usage statistics, model activity, and recent requests |
| Chat | `/chat` | Interactive RAG chat with sessions |
| Compare | `/compare` | Compare two models with shared retrieval context |
| Data | `/data` | Inspect source sentences and search chunks |

## Search Methods

| Method | Behavior |
| --- | --- |
| `bm25` | BM25 keyword search with stemming |
| `vector` | Semantic search using `all-MiniLM-L6-v2` embeddings |
| `hybrid` | BM25 and vector results merged using Reciprocal Rank Fusion |
| `all` | Hybrid retrieval followed by cross-encoder reranking |

The default method is `all`.

The vector retriever and reranker use `sentence-transformers` when available. If they cannot be loaded, the application uses a hashed vector fallback and skips reranking.

## Requirements

- Windows or another environment supported by Python 3.10+
- Python with `pip`
- Internet access for provider API calls and, when not already cached, model downloads
- A Groq API key and/or Gemini API key

Gemini support requires the `google-genai` package. It is imported by `providers.py`, so install it explicitly if it is not already present in the environment:

```powershell
python -m pip install google-genai
```

## Setup

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install google-genai
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
```

At least one key is required to run a model. Groq and Gemini can be configured independently.

## Run

```powershell
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000`.

The lifespan startup loads the embedding model and reranker in a background thread. API documentation is available at `http://127.0.0.1:8000/docs`.

## Supported Models

Models are declared in `providers.py`.

| Provider | Configured models |
| --- | --- |
| Groq | GPT-OSS 120B, GPT-OSS 20B, GPT-OSS Safeguard 20B, Qwen 3.8 27B |
| Gemini | Gemini 3.5 Flash Lite, Gemini 3.1 Pro Preview, Gemini 4.0 Hydrogen |

Some configured Gemini or Groq entries may be marked as disabled or shown as `Soon`. Provider availability also depends on API-key validity and provider-side model access.

## How the RAG Flow Works

1. The user submits a question.
2. `chat.retrieve()` creates chunks and searches the knowledge base.
3. Selected retrieval hits are added to the system prompt.
4. The last two Q&A turns are included as follow-up context.
5. The selected Groq or Gemini model generates an answer.
6. The turn, retrieved chunks, token usage, and provider response are persisted.

The built-in knowledge base in `chat.py` describes ShopEasy refunds, shipping, warranty, support, and account behavior.

## Model Comparison

The Compare page retrieves context once, then submits the same question and context to two models in parallel.

It reports:

- Latency and retry attempts
- Prompt, completion, and total tokens
- Output speed and response length
- Context grounding and unsupported terms/numbers
- Word-level answer differences
- A weighted measured verdict
- Optional third-model judging across accuracy, completeness, clarity, and conciseness

The judge answer is randomized between positions to reduce position bias and can be skipped.

## API

Session APIs use `/api/sessions`:

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/api/sessions` | Create a session |
| `DELETE` | `/api/sessions/{sid}` | Delete a session |
| `POST` | `/api/sessions/{sid}/ask` | Submit a chat question |
| `POST` | `/api/sessions/{sid}/model` | Change the session model |
| `POST` | `/api/sessions/{sid}/cancel/{rid}` | Cancel an in-flight request |

Comparison APIs use `/api/compare`:

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/api/compare/run` | Run a two-model comparison |
| `POST` | `/api/compare/{cid}/judge` | Judge a saved comparison |
| `GET` | `/api/compare/{cid}` | Retrieve a saved comparison |

## JSON Storage

| File | Contents |
| --- | --- |
| `chat.json` | Chat sessions, turns, model-change events, retrieved chunks, and provider responses |
| `compare.json` | Comparison runs, metrics, diffs, judge results, and verdicts |
| `stats.json` | Request counts, token totals, failures, sessions, comparisons, and daily activity |

The JSON files are loaded at startup and written with atomic temporary-file replacement. Thread locks serialize updates within the running process.

These files are runtime data rather than source code. Do not commit real API keys or sensitive conversation data.

## Project Structure

| File | Responsibility |
| --- | --- |
| `main.py` | FastAPI application, shared layout, navigation, and page routes |
| `providers.py` | Provider credentials, model registry, and Groq/Gemini clients |
| `chat.py` | RAG retrieval, provider calls, chat APIs, Chat UI, and Data UI |
| `compare.py` | Parallel model runs, answer metrics, judging, verdicts, and Compare UI |
| `dashboard.py` | Usage dashboard cards and per-model activity chart |
| `storage.py` | Thread-safe JSON loading and persistence |
| `chat.json` | Saved sessions and chat turns |
| `compare.json` | Saved model comparisons |
| `stats.json` | Saved aggregate statistics |
| `test_gemini.py` | Minimal Gemini connectivity check |
| `test_transformer.py` | Sentence-transformer loading and embedding smoke test |
| `requirements.txt` | Python dependencies |

## Smoke Tests

Test Gemini connectivity:

```powershell
python test_gemini.py
```

Test embedding loading and cosine similarity:

```powershell
python test_transformer.py
```

These scripts are manual smoke tests and do not run under a conventional test suite.

## Troubleshooting

- `GROQ_API_KEY is not set`: add the key to `.env` or export it in the shell.
- `GEMINI_API_KEY is not set`: add the key to `.env` or export it in the shell.
- Provider busy or rate-limited: the chat call retries overload-style responses two times.
- Request timed out: the provider timeout is 45 seconds.
- No real embeddings: verify `sentence-transformers` installation and network access, then restart the app.
- Empty model answer: thinking or reasoning tokens may have consumed the output limit; increase `MAX_OUTPUT_TOKENS` in `chat.py`.
