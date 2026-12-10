"""Chat: the RAG engine, the chat/session API, the chat UI, and the Data view.

Search methods the user can pick in the chat:
  bm25    keyword search (TF-IDF family, BM25 scoring)
  vector  semantic search (embeddings + cosine)
  hybrid  BM25 + vector merged with Reciprocal Rank Fusion
  all     hybrid + cross-encoder rerank (every method together)
The user also picks how many chunks are sent to the LLM.
"""
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from collections import Counter, defaultdict
from html import escape

import numpy as np
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import storage
from providers import LLMS, TIMEOUT, groq_client, gemini_client   # only the Groq / Gemini models and their clients

# ===============================================================
# Settings
# ===============================================================
DEBUG = True                           # print search details (scores, ids) in the terminal
MAX_OUTPUT_TOKENS = 2000               # thinking models spend part of this on hidden reasoning
CHUNK_SIZE, CHUNK_OVERLAP = 40, 10     # words per chunk / words shared between neighbours
TOP_K = 3                              # default number of chunks sent to the LLM
CANDIDATE_K = 20                       # candidates per retriever before fusion / rerank
KEEP_TURNS = 2                         # earlier Q&A pairs of the session sent for follow-ups
K1, B = 1.5, 0.75                      # BM25
EMBED_MODEL = "all-MiniLM-L6-v2"
MIN_VECTOR_SCORE, MIN_FAKE_SCORE, FAKE_DIM = 0.1, 0.15, 512
RRF_K = 60
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

METHODS = {
    "bm25": "Keyword (TF-IDF / BM25)",
    "vector": "Vector (semantic)",
    "hybrid": "Hybrid (keyword + vector)",
    "all": "All methods (hybrid + rerank)",
}
DEFAULT_METHOD = "all"

SYSTEM = (
    "You are a support assistant for ShopEasy. Answer using ONLY the context provided below. "
    "Be concise. "
    "If the user's message is a greeting, reply with a brief, friendly greeting and offer to help. "
    "If the answer is not related to the context by directly or indirectly, or the question is unrelated to the context, "
    "reply exactly: \"I don't know.\""
)

SAMPLE_DOC = """
ShopEasy Refund Policy. You can ask for a refund within 30 days of purchase.
The item must be unused and in its original packaging. Refund requests are
processed in 5 business days. The money goes back to your original payment method.
Digital products such as gift cards and e-books cannot be refunded.

ShopEasy Shipping. On Car Standard shipping takes 1 to 2 business days. Express shipping
takes 3 to 4 business days and costs 12 dollars. Orders over 50 dollars get free
standard shipping. We ship to the United States, Canada and the United Kingdom only.
You will receive a tracking number by email after your order ships.

ShopEasy Warranty. All electronics come with a 1 year warranty. The warranty covers
manufacturing defects but not accidental damage or water damage. To make a warranty
claim, contact support with your order number and a photo of the problem.

ShopEasy Support. Our support team is available Monday to Friday from 9 am to 6 pm
Eastern time. You can reach us by email at help@shopeasy.example or by live chat on
our website. Average reply time is under 4 hours. Phone support is not available.

ShopEasy Account. To reset your password, click Forgot Password on the login page
and follow the link we email you. You can delete your account at any time from the
Settings page. Deleting your account removes your order history permanently.
"""


# ===============================================================
# LLMs: Groq and Gemini, called directly
# ===============================================================
LLM_RETRIES = 2           # extra tries when the provider is overloaded (503 / 429)
DEFAULT_MODEL = "openai/gpt-oss-120b"


def find_model(model_id):
    """-> (provider_key, model_dict) or None."""
    for key, p in LLMS.items():
        for m in p["models"]:
            if m["id"] == model_id:
                return key, m
    return None


def model_problem(model_id):
    """Why this model can't be used right now, or None if it can."""
    found = find_model(model_id)
    if found is None:
        return f"Unknown model: {model_id}"
    key, m = found
    p = LLMS[key]
    if not m.get("enabled"):
        return f"Model is not enabled yet: {model_id}"
    if not os.getenv(p["env"]):
        return f"{p['label']} needs {p['env']} in your .env file"
    return None


def llm_menu():
    """What the model picker needs: providers, their models and what is selectable."""
    out = []
    for key, p in LLMS.items():
        ready = bool(os.getenv(p["env"]))
        any_enabled = any(m.get("enabled") for m in p["models"])
        models = []
        for m in p["models"]:
            if not m.get("enabled"):
                status, note = "Soon", "Not enabled yet"
            elif not ready:
                status, note = "No API key", f"Set {p['env']} in your .env file"
            else:
                status, note = "Active", "Available"
            models.append({"id": m["id"], "label": m["label"], "status": status, "note": note,
                           "selectable": bool(m.get("enabled")) and ready})
        active = any_enabled and ready
        out.append({"key": key, "label": p["label"], "models": models, "active": active,
                    "status": "Active" if active else ("No API key" if any_enabled else "Inactive")})
    return out


def call_groq(m, messages):
    r = groq_client().chat.completions.create(
        model=m["id"], messages=messages, max_tokens=MAX_OUTPUT_TOKENS)
    choice = r.choices[0]
    text = choice.message.content or ""
    if not text.strip():
        raise RuntimeError(f"{m['label']} returned no text (finish_reason={choice.finish_reason}). "
                           "Reasoning tokens may have used up the limit; raise MAX_OUTPUT_TOKENS.")
    u = r.usage
    return {"text": text,
            "prompt": getattr(u, "prompt_tokens", 0) or 0,
            "completion": getattr(u, "completion_tokens", 0) or 0,
            "total": getattr(u, "total_tokens", 0) or 0,
            "raw": json.loads(r.model_dump_json())}


def call_gemini(m, messages):
    from google.genai import types
    # Gemini wants the system prompt separately, and calls the assistant role "model"
    system = "\n".join(x["content"] for x in messages if x["role"] == "system")
    contents = [types.Content(role="user" if x["role"] == "user" else "model",
                              parts=[types.Part(text=x["content"])])
                for x in messages if x["role"] != "system"]
    config = {"system_instruction": system or None, "max_output_tokens": MAX_OUTPUT_TOKENS}
    if "thinking_budget" in m:
        config["thinking_config"] = types.ThinkingConfig(thinking_budget=m["thinking_budget"])
    elif "thinking_level" in m:
        config["thinking_config"] = types.ThinkingConfig(thinking_level=m["thinking_level"])
    r = gemini_client().models.generate_content(
        model=m["id"], contents=contents, config=types.GenerateContentConfig(**config))
    text = r.text or ""
    if not text.strip():
        cand = (r.candidates or [None])[0]
        raise RuntimeError(f"{m['label']} returned no text (finish_reason={getattr(cand, 'finish_reason', None)}). "
                           "Hidden thinking tokens may have used up the limit; raise MAX_OUTPUT_TOKENS.")
    u = r.usage_metadata
    prompt = getattr(u, "prompt_token_count", 0) or 0
    total = getattr(u, "total_token_count", 0) or 0
    return {"text": text, "prompt": prompt,
            "completion": max(total - prompt, 0),         # answer + thinking tokens (both are billed as output)
            "total": total, "raw": json.loads(r.model_dump_json())}


def call_llm(model_id, messages):
    """Send `messages` to Groq or Gemini. Returns {"text", "prompt", "completion", "total", "raw"}.
    Overloaded errors (503 / 429 ...) are retried a couple of times with a short wait."""
    key, m = find_model(model_id)
    call = call_groq if key == "groq" else call_gemini
    for attempt in range(LLM_RETRIES + 1):
        started = time.monotonic()
        try:
            out = call(m, messages)
            out["attempts"] = attempt + 1                   # Compare shows how many tries were needed
            print(f"[llm] {model_id} OK in {time.monotonic() - started:.1f}s, "
                  f"tokens {out['prompt']}/{out['completion']}/{out['total']}", flush=True)
            return out
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            code = code if isinstance(code, int) else None
            print(f"[llm] {model_id} failed after {time.monotonic() - started:.1f}s: "
                  f"{type(e).__name__} {code or ''} {str(e)[:200]}", flush=True)
            if "timeout" in type(e).__name__.lower():
                raise RuntimeError(f"{LLMS[key]['label']} did not answer within {TIMEOUT}s. "
                                   "Try again or pick another model.") from e
            if code not in (429, 500, 502, 503, 504):
                raise                                       # real error (bad key, bad model, empty answer, ...)
            if attempt == LLM_RETRIES:
                raise RuntimeError(f"{LLMS[key]['label']} is busy right now. "
                                   "Please try again in a moment.") from e
            time.sleep(2 ** attempt + random.random())


# ===============================================================
# RAG engine
# ===============================================================
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words, step, chunks = text.split(), size - overlap, []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def split_sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if s]


STOP = set("a an the is are was were to of in on for and or how what when do does i you "
           "my it with at by from this that be can we our your us as not".split())


def stem(word):
    if len(word) <= 3 or word.endswith("ss"):
        return word
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if len(word) > 3 and word[-1] == word[-2] and not word.endswith("ss"):
        word = word[:-1]
    return word


def analyze(text):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class BM25:
    """BM25 over an inverted index: only chunks that contain a query word are scored."""

    def __init__(self, docs):
        counts = [Counter(analyze(d)) for d in docs]
        self.doc_lens = [sum(c.values()) for c in counts]
        n = len(docs)
        avg = sum(self.doc_lens) / n if n else 1
        self.norms = [1 - B + B * L / avg for L in self.doc_lens]    # length normalisation, once
        self.postings = defaultdict(dict)                            # word -> {chunk_id: tf}
        for i, c in enumerate(counts):
            for term, tf in c.items():
                self.postings[term][i] = tf
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query, top_k=CANDIDATE_K):
        """-> [(chunk_id, bm25_score)] best first (only chunks sharing a word with the query)."""
        scores = defaultdict(float)
        for term in analyze(query):
            if term not in self.idf:
                continue
            for i, tf in self.postings[term].items():
                scores[i] += self.idf[term] * tf * (K1 + 1) / (tf + K1 * self.norms[i])
        return sorted(scores.items(), key=lambda x: (x[1], x[0]), reverse=True)[:top_k]


def fake_embed(text):
    """Fallback only: matches SPELLING, not meaning."""
    bucket = lambda f: int(hashlib.md5(f.encode()).hexdigest(), 16) % FAKE_DIM
    vec = np.zeros(FAKE_DIM)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP:
            continue
        vec[bucket(word)] += 1.0
        for i in range(len(word) - 2):
            vec[bucket(word[i:i + 3])] += 0.5
    return vec


class VectorStore:
    """Real sentence-transformers embeddings if installed, else the spelling-only fallback."""

    def __init__(self, docs):
        try:
            from sentence_transformers import SentenceTransformer
            self.model, self.min_score = SentenceTransformer(EMBED_MODEL), MIN_VECTOR_SCORE
            print(f"[info] embedding model: {EMBED_MODEL} (min cosine {self.min_score})")
        except Exception as e:
            print(f"[warning] real embedding model unavailable ({e}). Using hashed fallback.")
            self.model, self.min_score = None, MIN_FAKE_SCORE
        self.vectors = self.encode(docs)                  # computed ONCE

    def encode(self, texts):
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=float)
        m = np.array([fake_embed(t) for t in texts])
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms

    def search(self, query, top_k=CANDIDATE_K):
        """-> [(chunk_id, cosine)] best first, only chunks at or above the minimum score."""
        scores = self.vectors @ self.encode([query])[0]   # unit vectors: dot product = cosine
        ranked = np.argsort(-scores)
        if DEBUG:
            print(f"\nVector search: {query!r} (min score {self.min_score})")
            for i in ranked:
                print(f"  Chunk {i + 1}: similarity {scores[i]:.4f}")
        return [(int(i), float(scores[i])) for i in ranked[:top_k] if scores[i] >= self.min_score]


def rrf(ranked_lists, k=RRF_K):
    """Reciprocal Rank Fusion -> [(chunk_id, score)] best first."""
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


CHUNKS = chunk_text(SAMPLE_DOC)
INDEX = BM25(CHUNKS)

# heavy things load once (only when a method needs them), thread-safe, pre-loaded by warm_up()
_lock = threading.Lock()
_cache = {}


def _lazy(name, factory):
    if name not in _cache:
        with _lock:
            if name not in _cache:
                _cache[name] = factory()
    return _cache[name]


def get_store():
    return _lazy("store", lambda: VectorStore(CHUNKS))


def get_reranker():
    def load():
        try:
            from sentence_transformers import CrossEncoder
            return CrossEncoder(RERANK_MODEL)
        except Exception as e:
            print(f"[warning] reranker unavailable ({e}). Rerank will be skipped.")
            return None
    return _lazy("reranker", load)


def warm_up():
    """Called in the background at startup so the first question is not slow."""
    get_store()
    get_reranker()


def retrieve(question, method=DEFAULT_METHOD, top_k=TOP_K):
    """Find the chunks to send to the LLM.

    Every hit: {"id", "text", "bm25", "vector", "rrf", "rerank"}; scores a method did not
    produce are None. Returns at most `top_k` hits.
    """
    top_k = max(1, min(int(top_k), len(CHUNKS)))
    combined = method in ("hybrid", "all")
    pool = CANDIDATE_K if combined else top_k          # fusion/rerank need a wider candidate list

    bm = INDEX.search(question, pool) if method != "vector" else []
    vec = get_store().search(question, pool) if method != "bm25" else []
    bm_score, vec_score, rrf_score = dict(bm), dict(vec), {}

    if method == "bm25":
        order = [i for i, _ in bm]
    elif method == "vector":
        order = [i for i, _ in vec]
    else:
        fused = rrf([[i for i, _ in bm], [i for i, _ in vec]])[:CANDIDATE_K]
        rrf_score = dict(fused)
        order = [i for i, _ in fused]

    hits = [{"id": i, "text": CHUNKS[i], "bm25": bm_score.get(i), "vector": vec_score.get(i),
             "rrf": rrf_score.get(i), "rerank": None} for i in order]

    if method == "all" and hits:
        reranker = get_reranker()
        if reranker is not None:
            scores = reranker.predict([(question, h["text"]) for h in hits])
            for h, s in zip(hits, scores):
                h["rerank"] = float(s)
            hits.sort(key=lambda h: h["rerank"], reverse=True)

    if DEBUG:
        print(f"Search method={method} top_k={top_k} | BM25 {[i + 1 for i, _ in bm]} | "
              f"vector {[i + 1 for i, _ in vec]} | sent {[h['id'] + 1 for h in hits[:top_k]]}")
    return hits[:top_k]


def build_messages(question, hits, past=()):
    """The message list sent to the LLM. `past` = earlier turns of the session (none for Compare)."""
    context = "\n\n".join(f"[Chunk {h['id'] + 1}] {h['text']}" for h in hits) or "(no relevant context found)"
    messages = [{"role": "system", "content": SYSTEM}]
    for t in list(past)[-KEEP_TURNS:]:
        messages += [{"role": "user", "content": t["request"]},
                     {"role": "assistant", "content": t["response"]}]
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    return messages


def generate(question, hits, past, model=DEFAULT_MODEL):
    """LLM call. `past` = earlier turns of THIS session.
    Returns a dict: text, prompt/completion/total tokens, raw JSON."""
    return call_llm(model, build_messages(question, hits, past))


# ===============================================================
# API (sessions + ask)
# ===============================================================
router = APIRouter(prefix="/api/sessions")


class AskBody(BaseModel):
    q: str
    method: str = DEFAULT_METHOD
    top_k: int = TOP_K
    model: str = DEFAULT_MODEL
    rid: str = ""                                         # id of this request, so the Stop button can cancel it


class ModelChangeBody(BaseModel):
    model: str


CANCELLED = set()                                         # request ids the user stopped


@router.post("")
def create_session():
    s = storage.new_session()
    return {"id": s["id"], "title": s["title"]}


@router.delete("/{sid}")
def remove_session(sid: str):
    return {"deleted": storage.delete_session(sid)}


@router.post("/{sid}/cancel/{rid}")
def cancel(sid: str, rid: str):
    """Stop button: the answer to this request will be thrown away instead of saved."""
    CANCELLED.add(rid)
    return {"cancelled": True}


@router.post("/{sid}/model")
def change_model(sid: str, body: ModelChangeBody):
    """Persist a model selection as an ordered event in this session timeline."""
    problem = model_problem(body.model)
    if problem:
        return JSONResponse({"error": problem}, status_code=400)
    session = storage.get_session(sid)
    if session is None:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    previous_model = session.get("current_model")
    if not previous_model:
        previous_turns = [m for m in session["messages"] if m.get("type") != "model_change"]
        previous_model = previous_turns[-1].get("model") if previous_turns else DEFAULT_MODEL
    if previous_model == body.model:
        return {"event": None, "current_model": body.model}

    previous_info, next_info = find_model(previous_model), find_model(body.model)
    previous_label = previous_info[1]["label"] if previous_info else previous_model
    next_label = next_info[1]["label"] if next_info else body.model
    event = {
        "type": "model_change", "id": storage.new_id(), "time": storage.now(),
        "from_model": previous_model, "to_model": body.model,
        "from_label": previous_label, "to_label": next_label,
        "message": f"Model changed from {previous_label} to {next_label}",
    }
    if not storage.save_model_change(sid, event, body.model):
        return JSONResponse({"error": "Session not found"}, status_code=404)
    return {"event": event, "current_model": body.model}


@router.post("/{sid}/ask")
def ask(sid: str, body: AskBody):
    question = body.q.strip()
    if not question:
        return JSONResponse({"error": "Empty question"}, status_code=400)
    if body.method not in METHODS:
        return JSONResponse({"error": f"Unknown search method: {body.method}"}, status_code=400)
    problem = model_problem(body.model)
    if problem:
        return JSONResponse({"error": problem}, status_code=400)
    top_k = max(1, min(body.top_k, len(CHUNKS)))
    session = storage.get_session(sid)
    if session is None:
        return JSONResponse({"error": "Session not found"}, status_code=404)

    t0 = time.monotonic()
    try:                                                  # search: not an LLM request
        hits = retrieve(question, body.method, top_k)
    except Exception as e:
        return JSONResponse({"error": f"Search failed: {e}"}, status_code=500)
    t1 = time.monotonic()
    try:                                                  # LLM call
        past_turns = [m for m in session["messages"] if m.get("type") != "model_change"]
        answer = generate(question, hits, past_turns, body.model)
    except Exception as e:
        storage.record_failure()
        print(f"[ask] search {t1 - t0:.1f}s, LLM error after {time.monotonic() - t1:.1f}s: {e}", flush=True)
        return JSONResponse({"error": str(e)}, status_code=500)
    print(f"[ask] search {t1 - t0:.1f}s, LLM {time.monotonic() - t1:.1f}s ({body.model})", flush=True)
    if body.rid and body.rid in CANCELLED:                # the user pressed Stop while the LLM was working
        CANCELLED.discard(body.rid)
        return JSONResponse({"error": "Stopped"}, status_code=499)

    turn = {
        "id": storage.new_id(), "time": storage.now(),
        "request": question, "response": answer["text"],
        "method": body.method, "top_k": top_k, "model": body.model, "chunks": hits,
        "usage": {"prompt": answer["prompt"], "completion": answer["completion"],
                  "total": answer["total"]},
        "raw": answer["raw"],
    }
    title = storage.save_turn(sid, turn)
    if title is None:
        return JSONResponse({"error": "Session was deleted while answering"}, status_code=404)
    return {"turn": turn, "title": title}


# ===============================================================
# UI: chat page + data page (CSS, HTML, JS)
# ===============================================================
CSS = """
.split { flex: 1; display: flex; min-height: 0; }
.chat { flex: 1; min-width: 0; display: flex; flex-direction: column; }
.tright { display: flex; align-items: center; gap: 12px; }
.messages { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
.empty { margin: auto; color: var(--muted); text-align: center; }
.msg { max-width: 88%; padding: 8px 12px; border-radius: 12px; word-wrap: break-word; }
.msg.user { align-self: flex-end; background: var(--accent); color: #fff; border-bottom-right-radius: 3px; white-space: pre-wrap; }
.msg.bot { align-self: flex-start; background: var(--bubble); border: 1px solid var(--border); border-bottom-left-radius: 3px; }
.msg.bot.selected { border-color: var(--accent2); }
.msg.error { color: var(--danger); } .msg.wait { color: var(--muted); font-style: italic; }
.msg.model-event { align-self: center; max-width: 94%; padding: 5px 11px; border: 1px solid var(--border); border-radius: 999px; background: var(--bg); color: var(--muted); font-size: 11px; text-align: center; }
.answer { white-space: pre-wrap; }
.msg.wait { display: flex; align-items: center; gap: 10px; }
.stopbtn { width: 24px; height: 24px; flex: none; padding: 0; border-radius: 50%; cursor: pointer;
           border: 2px solid var(--danger); background: none; display: inline-flex;
           align-items: center; justify-content: center; }
.stopbtn::after { content: ""; width: 9px; height: 9px; border-radius: 1px; background: var(--danger); }
.stopbtn:hover { opacity: .7; }
details.chunks { margin-top: 8px; font-size: 12px; }
details.chunks summary { cursor: pointer; color: var(--muted); }
.chunk { margin: 5px 0; padding: 6px 8px; background: var(--bg); border: 1px solid var(--border); border-radius: 7px; }
.chead { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 2px; }
.score { color: var(--muted); font-variant-numeric: tabular-nums; }
.foot { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-top: 6px; font-size: 11px; color: var(--muted); }
button.link { border: 0; background: none; color: var(--accent2); padding: 0; font-size: 11px; }
.composer { display: flex; flex-direction: column; gap: 8px; padding: 10px 14px; border-top: 1px solid var(--border); }
.opts { display: flex; gap: 14px; flex-wrap: wrap; font-size: 11.5px; color: var(--muted); }
.opts label, .opts .lbl { display: flex; align-items: center; gap: 6px; }
.opts .lbl { margin-left: auto; }
.opts select { background: var(--card); color: var(--text); border: 1px solid var(--border);
               border-radius: 6px; padding: 3px 6px; font: inherit; }
.msel { position: relative; }
.msel-btn { display: flex; align-items: center; gap: 6px; background: var(--card); color: var(--text);
            border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; font: inherit; cursor: pointer; }
.msel-btn:hover { border-color: var(--accent); }
.msel-btn:disabled { opacity: .55; cursor: not-allowed; }
.msel-menu { position: absolute; bottom: calc(100% + 6px); right: 0; min-width: 150px; z-index: 30;
             background: var(--card); border: 1px solid var(--border); border-radius: 9px; padding: 4px;
             box-shadow: 0 8px 24px #0009; }
.msel-menu[hidden] { display: none; }
.prov { position: relative; }
.prov-head { display: flex; align-items: center; gap: 10px; padding: 7px 10px; border-radius: 6px;
             cursor: pointer; color: var(--text); user-select: none; }
.prov:hover > .prov-head, .prov.open > .prov-head { background: var(--bubble); }
.prov-head .st { margin-left: auto; font-size: 10.5px; color: var(--muted); }
.prov-head .st.on { color: var(--accent2); }
.sub { display: none; position: absolute; right: calc(100% - 2px); bottom: -5px; min-width: 215px;
       background: var(--card); border: 1px solid var(--border); border-radius: 9px; padding: 4px;
       box-shadow: 0 8px 24px #0009; }
.prov:hover > .sub, .prov.open > .sub { display: block; }
.mopt { display: flex; justify-content: space-between; align-items: center; gap: 14px; width: 100%;
        text-align: left; background: none; border: 0; color: var(--text); padding: 7px 10px;
        border-radius: 6px; font: inherit; cursor: pointer; }
.mopt:hover { background: var(--bubble); }
.mopt small { color: var(--muted); font-size: 10.5px; }
.mopt.on { color: var(--accent2); font-weight: 600; }
.mopt.off { color: var(--muted); cursor: not-allowed; } .mopt.off:hover { background: none; }
.inrow { display: flex; gap: 8px; }
.inrow input { flex: 1; padding: 8px 11px; border-radius: 8px; border: 1px solid var(--border);
               background: var(--card); color: var(--text); font: inherit; }
.inrow input:focus { outline: 1px solid var(--accent); }
.inrow button { padding: 8px 16px; border-radius: 8px; border: 0; background: var(--accent); color: #fff; }
.inrow button:disabled, .inrow input:disabled, .opts select:disabled { opacity: .55; cursor: not-allowed; }
.jsonp { width: 40%; max-width: 560px; border-left: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
.jsonp[hidden] { display: none; }
.jsonhead { display: flex; justify-content: space-between; align-items: center; padding: 9px 14px; border-bottom: 1px solid var(--border); }
.jsonhead h3 { margin: 0; }
.jsonp pre { flex: 1; margin: 0; padding: 12px 14px; overflow: auto; font-size: 11px; background: var(--panel);
             color: #9fc2ff; white-space: pre-wrap; word-break: break-word; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px; }
.chip { padding: 3px 10px; border-radius: 999px; background: var(--card); border: 1px solid var(--border);
        color: var(--muted); font-size: 11.5px; } .chip b { color: var(--accent2); }
.item { display: flex; gap: 9px; padding: 7px 9px; margin-bottom: 5px; background: var(--card);
        border: 1px solid var(--border); border-radius: 8px; font-size: 12px; }
.n { color: var(--accent2); min-width: 20px; font-variant-numeric: tabular-nums; }
.meta { color: var(--muted); font-size: 11px; margin-bottom: 2px; }
@media (max-width: 900px) {
  .split { flex-direction: column; }
  .jsonp { width: 100%; max-width: none; height: 38%; border-left: 0; border-top: 1px solid var(--border); }
}
"""

CHAT_BODY = """
<div class="topbar">
  <b id="stitle">Chat</b>
  <span class="tright">
    <span>Session tokens: <b id="ttotal">0</b> (<span id="tin">0</span> in / <span id="tout">0</span> out)
          &middot; <span id="tcount">0</span> messages</span>
    <button class="mini" id="jsontoggle" type="button">{ } JSON</button>
  </span>
</div>
<div class="split">
  <section class="chat">
    <div class="messages" id="messages">
      <div class="empty" id="empty">Ask something about ShopEasy,<br>e.g. "can I return my order?"</div>
    </div>
    <form class="composer" id="form">
      <div class="opts">
        <label>Search method <select id="method">__METHODS__</select></label>
        <label>Chunks sent to LLM <select id="topk">__CHUNKS__</select></label>
        <div class="lbl">Model
          <div class="msel" id="msel">
            <button type="button" class="msel-btn" id="mselbtn" aria-haspopup="true" aria-expanded="false">
              <span id="mseltext">Model</span><span>&#9662;</span>
            </button>
            <div class="msel-menu" id="mselmenu" hidden>__MODELS__</div>
          </div>
        </div>
      </div>
      <div class="inrow">
        <input id="q" autocomplete="off" placeholder="Type your question..." autofocus>
        <button id="send">Send</button>
      </div>
    </form>
  </section>
  <aside class="jsonp" id="jsonp" hidden>
    <div class="jsonhead"><h3 id="jsontitle">JSON output</h3><button class="mini" id="jsonclose" type="button">Close</button></div>
    <pre id="json">Send a message, then choose "View JSON" on an answer.</pre>
  </aside>
</div>
"""

CHAT_JS = r"""
<script>
const INITIAL = __INITIAL__;
const SID = INITIAL.session.id, timeline = INITIAL.timeline, METHODS = INITIAL.methods;
const turns = timeline.filter((item) => item.type !== "model_change");
const $ = (id) => document.getElementById(id);
const messages = $("messages"), form = $("form"), input = $("q"), send = $("send");
const methodSel = $("method"), topkSel = $("topk"), jsonp = $("jsonp");
const fmt = (n) => Number(n).toLocaleString();
const scrollDown = () => { messages.scrollTop = messages.scrollHeight; };

function el(tag, cls, text, parent) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function scoreText(c) {                      // only the scores this search method produced
  const p = [];
  if (c.bm25 != null) p.push("BM25 " + c.bm25.toFixed(2));
  if (c.vector != null) p.push("cosine " + c.vector.toFixed(3));
  if (c.rrf != null) p.push("RRF " + c.rrf.toFixed(4));
  if (c.rerank != null) p.push("rerank " + c.rerank.toFixed(3));
  return p.join(" · ");
}

function addUser(text) {
  const e = $("empty"); if (e) e.remove();
  el("div", "msg user", text, messages);
}

function addModelEvent(event) {
  const e = $("empty"); if (e) e.remove();
  el("div", "msg model-event", event.message ||
    ("Model changed from " + (event.from_label || event.from_model) +
     " to " + (event.to_label || event.to_model)), messages);
}

function addBot(t, index) {
  const d = el("div", "msg bot", undefined, messages);
  d.dataset.index = index;
  el("div", "answer", t.response, d);

  const n = t.chunks.length;
  let label = "Chunks sent to the LLM (" + (t.top_k && t.top_k !== n ? n + " of " + t.top_k : n) + ")";
  if (t.method) label += " · " + (METHODS[t.method] || t.method);
  if (t.method === "all" && n && t.chunks.every((c) => c.rerank == null)) label += " (rerank unavailable)";
  const det = el("details", "chunks", undefined, d);
  det.open = true;
  el("summary", "", label, det);
  if (!n) el("div", "chunk", "No chunk matched the question.", det);
  t.chunks.forEach((c) => {
    const box = el("div", "chunk", undefined, det), head = el("div", "chead", undefined, box);
    el("b", "", "Chunk " + (c.id + 1), head);
    el("span", "score", scoreText(c), head);
    el("div", "", c.text, box);
  });

  const foot = el("div", "foot", undefined, d), u = t.usage;
  el("span", "", "Tokens: " + fmt(u.prompt) + " in + " + fmt(u.completion) + " out = " + fmt(u.total), foot);
  const btn = el("button", "link", "View JSON →", foot);
  btn.type = "button";
  btn.onclick = () => showJson(index);
}

// ---- JSON panel: closed by default, opens only when the user asks ----
function select(i) {
  document.querySelectorAll(".msg.bot[data-index]").forEach((m) =>
    m.classList.toggle("selected", Number(m.dataset.index) === i));
  $("jsontitle").textContent = "JSON output · message " + (i + 1);
  $("json").textContent = JSON.stringify(turns[i].raw, null, 2);
}
function showJson(i) { jsonp.hidden = false; select(i); }
function closeJson() {
  jsonp.hidden = true;
  document.querySelectorAll(".msg.bot.selected").forEach((m) => m.classList.remove("selected"));
}
$("jsonclose").onclick = closeJson;
$("jsontoggle").onclick = () => {
  if (!jsonp.hidden) return closeJson();
  jsonp.hidden = false;
  if (turns.length) select(turns.length - 1);
};

function renderTotals() {
  const sum = (k) => turns.reduce((a, t) => a + t.usage[k], 0);
  $("ttotal").textContent = fmt(sum("total")); $("tin").textContent = fmt(sum("prompt"));
  $("tout").textContent = fmt(sum("completion")); $("tcount").textContent = fmt(turns.length);
}

// remember the user's choices
try {
  const m = localStorage.getItem("rag_method"), k = localStorage.getItem("rag_topk");
  if (m && [...methodSel.options].some((o) => o.value === m)) methodSel.value = m;
  if (k && [...topkSel.options].some((o) => o.value === k)) topkSel.value = k;
} catch (e) {}
methodSel.onchange = topkSel.onchange = () => {
  try { localStorage.setItem("rag_method", methodSel.value); localStorage.setItem("rag_topk", topkSel.value); } catch (e) {}
};

// ---- model picker: providers first, models appear on hover (or tap) ----
const msel = $("msel"), mbtn = $("mselbtn"), mmenu = $("mselmenu");
const mopts = [...mmenu.querySelectorAll(".mopt")];
const findModel = (id) => mopts.find((b) => b.dataset.model === id && !b.classList.contains("off"));
let model = INITIAL.default_model;

function applyModel(b) {
  model = b.dataset.model;
  $("mseltext").textContent = b.dataset.label;
  mopts.forEach((o) => o.classList.toggle("on", o === b));
  try { localStorage.setItem("rag_model", model); } catch (e) {}
}

async function setModel(b, persist = true) {
  const previous = model, next = b.dataset.model;
  if (next === previous) { closeMenu(); return; }
  applyModel(b);
  closeMenu();
  if (!persist || !previous) return;
  mbtn.disabled = true;
  try {
    const res = await fetch("/api/sessions/" + SID + "/model", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: next }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    if (data.event) { timeline.push(data.event); addModelEvent(data.event); scrollDown(); }
  } catch (err) {
    const oldButton = findModel(previous);
    if (oldButton) applyModel(oldButton);
    el("div", "msg bot error", "Could not save model change: " + err.message, messages);
    scrollDown();
  } finally { mbtn.disabled = false; }
}
function closeMenu() {
  mmenu.hidden = true; mbtn.setAttribute("aria-expanded", "false");
  mmenu.querySelectorAll(".prov.open").forEach((p) => p.classList.remove("open"));
}
function openMenu() {
  mmenu.hidden = false; mbtn.setAttribute("aria-expanded", "true");
}
mbtn.onclick = (e) => { e.stopPropagation(); if (mmenu.hidden) openMenu(); else closeMenu(); };
mmenu.querySelectorAll(".prov").forEach((p) => {
  p.addEventListener("mouseenter", () =>                      // hover wins over an earlier tap
    mmenu.querySelectorAll(".prov.open").forEach((x) => x.classList.remove("open")));
  p.querySelector(".prov-head").onclick = (e) => {            // tap/click also works (touch screens)
    e.stopPropagation();
    const was = p.classList.contains("open");
    mmenu.querySelectorAll(".prov.open").forEach((x) => x.classList.remove("open"));
    if (!was) p.classList.add("open");
  };
});
mopts.forEach((b) => b.onclick = (e) => {
  e.stopPropagation();
  if (b.classList.contains("off")) return;                    // not available yet
  setModel(b); closeMenu();
});
document.addEventListener("click", (e) => { if (!msel.contains(e.target)) closeMenu(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });

const pick = findModel(INITIAL.current_model) || findModel(INITIAL.default_model)
          || mopts.find((b) => !b.classList.contains("off"));
if (pick) applyModel(pick); else { model = null; $("mseltext").textContent = "No model available"; }

$("stitle").textContent = INITIAL.session.title;
let turnIndex = 0;
timeline.forEach((item) => {
  if (item.type === "model_change") addModelEvent(item);
  else { addUser(item.request); addBot(item, turnIndex++); }
});
renderTotals();
scrollDown();

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q) return;
  if (!model) {
    el("div", "msg bot error", "Error: no model is available. Add an API key to your .env file.", messages);
    return scrollDown();
  }
  input.value = "";
  send.disabled = input.disabled = methodSel.disabled = topkSel.disabled = mbtn.disabled = true;
  addUser(q);
  const ctrl = new AbortController();
  const rid = Math.random().toString(36).slice(2) + Date.now().toString(36);
  let stopped = false;
  const wait = el("div", "msg bot wait", undefined, messages);
  const label = el("span", "", "Thinking… 0s", wait);
  const stop = el("button", "stopbtn", undefined, wait);  // red square in a circle
  stop.type = "button"; stop.title = "Stop"; stop.setAttribute("aria-label", "Stop");
  stop.onclick = () => {
    stopped = true;
    fetch("/api/sessions/" + SID + "/cancel/" + rid, { method: "POST" }).catch(() => {});
    ctrl.abort();
  };
  scrollDown();
  const startedAt = Date.now();
  const timer = setInterval(() => {                       // shows the page is alive and how long it has waited
    label.textContent = "Thinking… " + Math.round((Date.now() - startedAt) / 1000) + "s";
  }, 1000);
  const abortTimer = setTimeout(() => ctrl.abort(), 120000);   // never wait forever
  try {
    const res = await fetch("/api/sessions/" + SID + "/ask", {
      method: "POST", headers: { "Content-Type": "application/json" }, signal: ctrl.signal,
      body: JSON.stringify({ q, method: methodSel.value, top_k: Number(topkSel.value), model, rid }),
    });
    const data = await res.json().catch(() => ({}));
    wait.remove();
    if (!res.ok) throw new Error(data.error || res.statusText);
    timeline.push(data.turn);
    turns.push(data.turn);
    addBot(data.turn, turns.length - 1);
    renderTotals();
    if (!jsonp.hidden) select(turns.length - 1);      // keep an already-open panel up to date
    $("stitle").textContent = data.title;
    const side = document.querySelector('.sess[data-sid="' + SID + '"] .stitle');
    if (side) side.textContent = data.title;
  } catch (err) {
    wait.remove();
    if (stopped) {
      el("div", "msg bot wait", "Stopped.", messages);
    } else {
      const msg = err.name === "AbortError" ? "No response after 120s. Check the terminal for [llm] / [ask] lines." : err.message;
      el("div", "msg bot error", "Error: " + msg, messages);
    }
  } finally {
    clearInterval(timer); clearTimeout(abortTimer);
    send.disabled = input.disabled = methodSel.disabled = topkSel.disabled = mbtn.disabled = false;
    input.focus(); scrollDown();
  }
});
</script>
"""


def models_menu():
    """Providers (Groq, Gemini). Each holds its models, shown in a flyout on hover."""
    html = ""
    for p in llm_menu():
        items = ""
        for m in p["models"]:
            cls = "mopt" if m["selectable"] else "mopt off"
            aria = "" if m["selectable"] else ' aria-disabled="true"'
            label = escape(p["label"] + " · " + m["label"])
            items += (f'<button type="button" class="{cls}" data-model="{escape(m["id"])}" '
                      f'data-label="{label}" title="{escape(m["note"])}"{aria}>'
                      f'<span>{escape(m["label"])}</span><small>{escape(m["status"])}</small></button>')
        on = " on" if p["active"] else ""
        html += (f'<div class="prov"><div class="prov-head"><span>&lsaquo;</span><span>{escape(p["label"])}</span>'
                 f'<span class="st{on}">{escape(p["status"])}</span></div><div class="sub">{items}</div></div>')
    return html


def view(sid):
    """Chat page -> (body, script), or None if the session does not exist."""
    s = storage.get_session(sid)
    if s is None:
        return None
    method_opts = "".join(
        f'<option value="{k}"{" selected" if k == DEFAULT_METHOD else ""}>{escape(v)}</option>'
        for k, v in METHODS.items())
    chunk_opts = "".join(
        f'<option value="{n}"{" selected" if n == TOP_K else ""}>{n}</option>'
        for n in range(1, min(10, len(CHUNKS)) + 1))
    body = CHAT_BODY.replace("__METHODS__", method_opts).replace("__CHUNKS__", chunk_opts).replace("__MODELS__", models_menu())
    previous_turns = [m for m in s["messages"] if m.get("type") != "model_change"]
    current_model = s.get("current_model") or (previous_turns[-1].get("model") if previous_turns else DEFAULT_MODEL)
    initial = json.dumps({"session": {"id": s["id"], "title": s["title"]},
                          "timeline": s["messages"], "methods": METHODS,
                          "current_model": current_model, "default_model": DEFAULT_MODEL}).replace("</", "<\\/")
    return body, CHAT_JS.replace("__INITIAL__", initial)


def data_view():
    """Data page: the knowledge base as sentences and as chunks."""
    sentences = split_sentences(SAMPLE_DOC)
    sent_html = "".join(f'<div class="item"><span class="n">{i + 1}</span><div>{escape(s)}</div></div>'
                        for i, s in enumerate(sentences))
    chunk_html = "".join(
        f'<div class="item"><span class="n">{i + 1}</span><div>'
        f'<div class="meta">{len(c.split())} words &middot; {INDEX.doc_lens[i]} tokens after analyze</div>'
        f'{escape(c)}</div></div>' for i, c in enumerate(CHUNKS))
    return f"""
    <div class="topbar"><b>Data</b><span>Knowledge base used for search</span></div>
    <div class="page">
      <div class="chips">
        <span class="chip"><b>{len(sentences)}</b> sentences</span>
        <span class="chip"><b>{len(CHUNKS)}</b> chunks</span>
        <span class="chip">chunk size <b>{CHUNK_SIZE}</b> words</span>
        <span class="chip">overlap <b>{CHUNK_OVERLAP}</b> words</span>
      </div>
      <div class="row2">
        <section><h3>Sentences</h3>{sent_html}</section>
        <section><h3>Chunks</h3>{chunk_html}</section>
      </div>
    </div>"""