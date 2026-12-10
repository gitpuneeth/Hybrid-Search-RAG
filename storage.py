"""JSON-backed session and statistics storage.
Model changes share the chat timeline.
"""

import copy
import json
import os
import threading
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

BASE = Path(__file__).resolve().parent
CHAT_FILE, STATS_FILE = BASE / "chat.json", BASE / "stats.json"
COMPARE_FILE = BASE / "compare.json"
MAX_COMPARISONS = 200

_lock = threading.RLock()


def now():
    return datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()


def new_id():
    return uuid.uuid4().hex[:8]


def _load(path, default):
    try:
        return {**default, **json.loads(path.read_text(encoding="utf-8"))}
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    os.replace(tmp, path)


_chat = _load(CHAT_FILE, {"sessions": []})
_compare = _load(COMPARE_FILE, {"runs": []})

_stats = _load(STATS_FILE, {
    "llm_requests": 0,
    "failed_requests": 0,
    "sessions_created": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "last_request_at": None,
    "daily": {},
    "comparisons": 0,
})


def _recent():
    return sorted(
        _chat["sessions"],
        key=lambda s: s["updated"],
        reverse=True
    )


def list_sessions():
    with _lock:
        return [
            {
                "id": s["id"],
                "title": s["title"],
                "count": sum(
                    1 for m in s["messages"]
                    if m.get("type") != "model_change"
                )
            }
            for s in _recent()
        ]


def latest_session_id():
    with _lock:
        r = _recent()
        return r[0]["id"] if r else None


def get_session(sid):
    with _lock:
        s = next(
            (x for x in _chat["sessions"] if x["id"] == sid),
            None
        )

        return {
            **s,
            "messages": list(s["messages"])
        } if s else None


def all_sessions():
    with _lock:
        return list(_chat["sessions"])


def new_session(reuse_empty=True):
    with _lock:
        if reuse_empty:
            for s in _recent():
                if not s["messages"]:
                    return s

        t = now()

        s = {
            "id": new_id(),
            "title": "New session",
            "created": t,
            "updated": t,
            "messages": [],
            "current_model": None
        }

        _chat["sessions"].insert(0, s)

        _stats["sessions_created"] += 1

        _dump(CHAT_FILE, _chat)
        _dump(STATS_FILE, _stats)

        return s


def delete_session(sid):
    with _lock:
        kept = [
            s for s in _chat["sessions"]
            if s["id"] != sid
        ]

        if len(kept) == len(_chat["sessions"]):
            return False

        _chat["sessions"] = kept

        _dump(CHAT_FILE, _chat)

        return True


def save_turn(sid, turn):
    with _lock:
        # Update statistics
        u = turn["usage"]

        _stats["llm_requests"] += 1
        _stats["prompt_tokens"] += u["prompt"]
        _stats["completion_tokens"] += u["completion"]
        _stats["total_tokens"] += u["total"]

        _stats["last_request_at"] = turn["time"]

        day = _stats["daily"].setdefault(
            turn["time"][:10],
            {
                "requests": 0,
                "tokens": 0
            }
        )

        day["requests"] += 1
        day["tokens"] += u["total"]

        _dump(STATS_FILE, _stats)

        # Find session
        s = next(
            (x for x in _chat["sessions"] if x["id"] == sid),
            None
        )

        if s is None:
            return None

        # Generate title from the first actual conversation turn.
        # Model-change events should not affect title generation.
        if not any(
            m.get("type") != "model_change"
            for m in s["messages"]
        ):
            q = " ".join(turn["request"].split())

            s["title"] = (
                q if len(q) <= 38
                else q[:37] + "…"
            )

        # Save conversation turn
        s["messages"].append(turn)

        # Keep current model synchronized
        s["current_model"] = turn.get(
            "model",
            s.get("current_model")
        )

        s["updated"] = turn["time"]

        _dump(CHAT_FILE, _chat)

        return s["title"]


def save_model_change(sid, event, current_model):
    """Save model-change events in the session timeline."""

    with _lock:
        s = next(
            (x for x in _chat["sessions"] if x["id"] == sid),
            None
        )

        if s is None:
            return False

        # Append event at the exact position of the model switch
        s["messages"].append(event)

        # Persist selected model
        s["current_model"] = current_model

        # Update session activity time
        s["updated"] = event["time"]

        # Immediately persist to chat.json
        _dump(CHAT_FILE, _chat)

        return True


def record_failure():
    with _lock:
        _stats["failed_requests"] += 1

        _dump(STATS_FILE, _stats)


def get_stats():
    with _lock:
        return copy.deepcopy(_stats)


# ---------------------------------------------------------------
# Compare page: usage that does not belong to a chat turn, and saved comparisons
# ---------------------------------------------------------------
def record_usage(usage, when=None):
    """Count one successful LLM request (Compare answers and the judge) in stats.json."""
    when = when or now()
    with _lock:
        _stats["llm_requests"] += 1
        _stats["prompt_tokens"] += usage.get("prompt", 0)
        _stats["completion_tokens"] += usage.get("completion", 0)
        _stats["total_tokens"] += usage.get("total", 0)
        _stats["last_request_at"] = when

        day = _stats["daily"].setdefault(when[:10], {"requests": 0, "tokens": 0})
        day["requests"] += 1
        day["tokens"] += usage.get("total", 0)

        _dump(STATS_FILE, _stats)


def count_comparison():
    with _lock:
        _stats["comparisons"] = _stats.get("comparisons", 0) + 1
        _dump(STATS_FILE, _stats)


def save_comparison(rec):
    with _lock:
        _compare["runs"].insert(0, copy.deepcopy(rec))
        del _compare["runs"][MAX_COMPARISONS:]
        _dump(COMPARE_FILE, _compare)


def get_comparison(cid):
    with _lock:
        r = next((x for x in _compare["runs"] if x["id"] == cid), None)
        return copy.deepcopy(r) if r else None


def update_comparison(rec):
    with _lock:
        for i, x in enumerate(_compare["runs"]):
            if x["id"] == rec["id"]:
                _compare["runs"][i] = copy.deepcopy(rec)
                _dump(COMPARE_FILE, _compare)
                return True
        return False


def list_comparisons(limit=10):
    """Newest first, only what the history list needs."""
    with _lock:
        return [
            {
                "id": r["id"],
                "time": r["time"],
                "question": r["question"],
                "a": r["a"]["label"],
                "b": r["b"]["label"],
                "winner": (r.get("verdict") or {}).get("winner_label", ""),
            }
            for r in _compare["runs"][:limit]
        ]