"""Entry point + app shell: sidebar, page switching, shared styles.

    pip install fastapi uvicorn groq python-dotenv numpy sentence-transformers
    uvicorn main:app --reload

Pages live in their own files and only return their own UI:
    dashboard.py -> /dashboard      chat.py -> /chat, /data, /api/sessions...      storage.py -> chat.json, stats.json
"""
import threading
from contextlib import asynccontextmanager
from html import escape

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse

import chat
import compare
import dashboard
import storage


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=chat.warm_up, daemon=True).start()   # load models in the background
    yield


app = FastAPI(title="ShopEasy RAG", lifespan=lifespan)
app.include_router(chat.router)
app.include_router(compare.router)

# ---------------------------------------------------------------
# Shell UI: dark + blue, compact
# ---------------------------------------------------------------
CSS = """
:root { --bg:#0a0f1c; --panel:#0e1526; --card:#111b30; --border:#1c2a45; --text:#dbe5f7;
        --muted:#7f93b5; --accent:#3b82f6; --accent2:#60a5fa; --bubble:#14213a; --danger:#f87171; }
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { font: 13px/1.45 system-ui, sans-serif; background: var(--bg); color: var(--text); }
a { color: var(--accent2); text-decoration: none; }
button { font: inherit; cursor: pointer; }
.muted { color: var(--muted); }
.app { display: flex; height: 100vh; }
.side { width: 210px; flex-shrink: 0; background: var(--panel); border-right: 1px solid var(--border);
        display: flex; flex-direction: column; padding: 12px 10px; gap: 3px; min-height: 0; }
.brand { font-weight: 700; font-size: 14px; padding: 2px 8px 12px; display: flex; align-items: center; gap: 8px; }
.dot { width: 9px; height: 9px; border-radius: 50%; background: var(--accent); box-shadow: 0 0 8px var(--accent); }
.nav { display: block; padding: 7px 10px; border-radius: 7px; color: var(--text); }
.nav:hover { background: var(--card); }
.nav.on { background: var(--accent); color: #fff; }
.sess-head { display: flex; justify-content: space-between; align-items: center; margin: 14px 4px 4px;
             color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .06em; }
.mini { padding: 2px 8px; border-radius: 6px; border: 1px solid var(--accent); background: transparent;
        color: var(--accent2); font-size: 11px; }
.mini:hover { background: var(--accent); color: #fff; }
.sess-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
.sess { display: flex; align-items: center; border-radius: 7px; }
.sess:hover { background: var(--card); }
.sess.on { background: var(--card); box-shadow: inset 2px 0 0 var(--accent); }
.sess a { flex: 1; min-width: 0; display: flex; flex-direction: column; padding: 5px 8px; color: var(--text); }
.stitle { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sess small { color: var(--muted); font-size: 10.5px; }
.del { border: 0; background: none; color: var(--muted); padding: 4px 8px; opacity: 0; font-size: 11px; }
.sess:hover .del { opacity: 1; } .del:hover { color: var(--danger); }
.main { flex: 1; min-width: 0; min-height: 0; display: flex; flex-direction: column; }
.topbar { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 16px;
          border-bottom: 1px solid var(--border); color: var(--muted); font-size: 12px; }
.topbar b { color: var(--text); font-size: 13px; }
.page { flex: 1; overflow-y: auto; padding: 16px; }
h3 { margin: 0 0 8px; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
.row2 { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
.row2 > section { flex: 1; min-width: 300px; }
@media (max-width: 700px) {
  .app { flex-direction: column; }
  .side { width: auto; height: 40vh; border-right: 0; border-bottom: 1px solid var(--border); }
}
"""

NAV = [("dashboard", "/dashboard", "Dashboard"), ("chat", "/chat", "Chat"), ("compare", "/compare", "Compare"),
       ("data", "/data", "Data")]

SIDEBAR_JS = """
<script>
document.getElementById("newsess").addEventListener("click", async () => {
  const d = await (await fetch("/api/sessions", { method: "POST" })).json();
  location.href = "/chat/" + d.id;
});
document.querySelectorAll(".del").forEach((b) => b.addEventListener("click", async () => {
  if (!confirm("Delete this session and its messages?")) return;
  await fetch("/api/sessions/" + b.dataset.sid, { method: "DELETE" });
  if (b.dataset.active === "1") location.href = "/chat"; else location.reload();
}));
</script>
"""


def sidebar(active, sid):
    nav = "".join(f'<a class="nav{" on" if k == active else ""}" href="{h}">{label}</a>' for k, h, label in NAV)
    sessions = "".join(
        f'<div class="sess{" on" if active == "chat" and s["id"] == sid else ""}" data-sid="{s["id"]}">'
        f'<a href="/chat/{s["id"]}"><span class="stitle">{escape(s["title"])}</span><small>{s["count"]} msg</small></a>'
        f'<button class="del" data-sid="{s["id"]}" data-active="{int(active == "chat" and s["id"] == sid)}" '
        f'title="Delete session">&#10005;</button></div>'
        for s in storage.list_sessions()
    ) or '<div class="muted">No sessions yet</div>'
    return f"""<div class="brand"><span class="dot"></span>ShopEasy RAG</div>{nav}
    <div class="sess-head"><span>Sessions</span><button id="newsess" class="mini">+ New</button></div>
    <div class="sess-list">{sessions}</div>"""


def layout(active, body, css="", script="", sid=None):
    """Sidebar on the left, the chosen page in the main bar on the right."""
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ShopEasy RAG</title><style>{CSS}{css}</style></head>
<body><div class="app"><aside class="side">{sidebar(active, sid)}</aside><main class="main">{body}</main></div>
{SIDEBAR_JS}{script}</body></html>"""


# ---------------------------------------------------------------
# Switching: each route picks a page for the main bar
# ---------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/dashboard")


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page():
    return layout("dashboard", dashboard.view(), css=dashboard.CSS)


@app.get("/chat")
def chat_latest():
    sid = storage.latest_session_id() or storage.new_session()["id"]
    return RedirectResponse(f"/chat/{sid}", status_code=302)


@app.get("/chat/{sid}", response_class=HTMLResponse)
def chat_page(sid: str):
    page = chat.view(sid)
    if page is None:
        return RedirectResponse("/chat", status_code=302)
    body, script = page
    return layout("chat", body, css=chat.CSS, script=script, sid=sid)


@app.get("/compare", response_class=HTMLResponse)
def compare_page():
    body, script = compare.view()
    return layout("compare", body, css=compare.CSS, script=script)


@app.get("/data", response_class=HTMLResponse)
def data_page():
    return layout("data", chat.data_view(), css=chat.CSS)