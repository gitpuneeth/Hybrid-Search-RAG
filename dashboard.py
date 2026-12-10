
"""Dashboard page: its numbers, its HTML, its CSS. main.py wraps it in the shell."""

import heapq
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from html import escape

import storage


CSS = """
/* Dashboard */
.page {
    height: calc(100vh - 60px);
    display: flex;
    flex-direction: column;
    overflow: hidden;
    padding: 12px 16px;
    box-sizing: border-box;
}

/* Statistics cards */
.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 9px;
    margin-bottom: 14px;
    flex-shrink: 0;
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
}

.card .k { color: var(--muted); font-size: 11px; }

.card .v {
    font-size: 20px;
    font-weight: 700;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}

.card .v.blue { color: var(--accent2); }
.card .v.sm { font-size: 13px; padding-top: 6px; }

/* Chart and table */
.row2 {
    display: grid;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
    gap: 14px;
    flex: 1;
    min-height: 0;
    min-width: 0;
}

.row2 section {
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
}

.row2 h3 {
    font-size: 14px;
    margin: 0 0 9px;
    flex-shrink: 0;
}

/* Chart header and model filter */
.chart-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 9px;
    flex-shrink: 0;
}

.chart-header h3 {
    margin: 0;
}

.model-filter {
    position: relative;
}

.model-filter summary {
    cursor: pointer;
    list-style: none;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 11px;
    background: var(--card);
    color: var(--text);
    white-space: nowrap;
}

.model-filter summary::-webkit-details-marker {
    display: none;
}

.model-options {
    position: absolute;
    right: 0;
    top: 34px;
    z-index: 10;
    min-width: 190px;
    max-height: 240px;
    overflow-y: auto;
    padding: 9px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: 0 5px 18px rgba(0,0,0,.15);
}

.model-option {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 4px;
    font-size: 11px;
    cursor: pointer;
    overflow-wrap: anywhere;
}

.model-option input {
    accent-color: var(--accent);
}

.model-option.all {
    font-weight: 700;
    border-bottom: 1px solid var(--border);
    margin-bottom: 5px;
    padding-bottom: 9px;
}

/* Chart */
.chart-box {
    flex: 1;
    min-height: 150px;
    display: flex;
    flex-direction: column;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px;
    box-sizing: border-box;
    overflow: hidden;
}

.chart-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 13px;
    margin-bottom: 12px;
    flex-shrink: 0;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    color: var(--muted);
}

.legend-dot {
    width: 8px;
    height: 8px;
    border-radius: 2px;
    flex-shrink: 0;
}

.chart-bars {
    flex: 1;
    min-height: 100px;
    display: flex;
    justify-content: space-around;
    align-items: stretch;
    gap: 8px;
}

.day-column {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: flex-end;
    gap: 5px;
}

.day-total {
    font-size: 9px;
    color: var(--muted);
    white-space: nowrap;
    min-height: 12px;
}

.day-stack {
    width: 100%;
    max-width: 45px;
    height: 120px;
    display: flex;
    flex-direction: column-reverse;
    justify-content: flex-start;
    border-radius: 3px 3px 0 0;
    overflow: hidden;
}

.day-segment {
    width: 100%;
    min-height: 0;
    flex-shrink: 0;
}

.day-label {
    font-size: 10px;
    color: var(--muted);
    white-space: nowrap;
}

.chart-empty {
    margin: auto;
    color: var(--muted);
    font-size: 12px;
    text-align: center;
}

/* Table */
.table-scroll {
    flex: 1;
    height: 0;
    min-height: 0;
    width: 100%;
    overflow-y: auto;
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: var(--card);
}

table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    background: var(--card);
}

th, td {
    padding: 9px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    overflow: hidden;
    text-overflow: ellipsis;
}

th {
    color: var(--muted);
    font-weight: 600;
    position: sticky;
    top: 0;
    background: var(--card);
    z-index: 2;
    white-space: nowrap;
}

tr:last-child td { border-bottom: 0; }

td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

td.q { white-space: nowrap; }

/* Smaller screens */
@media (max-width: 650px) {
    .page {
        padding: 8px;
    }

    .grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .row2 {
        grid-template-columns: minmax(0, 1fr);
        grid-template-rows: 1fr 1fr;
        gap: 10px;
    }

    table {
        min-width: 550px;
    }
}
"""


def _card(label, value, cls=""):
    return (
        f'<div class="card">'
        f'<div class="k">{label}</div>'
        f'<div class="v {cls}">{value}</div>'
        f'</div>'
    )


def view():
    st = storage.get_stats()
    sessions = storage.all_sessions()

    # Only actual LLM conversation turns.
    # Model-change events are not requests.
    turns = [
        (m["time"], s, m)
        for s in sessions
        for m in s["messages"]
        if m.get("type") != "model_change"
        and m.get("usage")
        and m.get("time")
    ]

    recent = heapq.nlargest(
        8,
        turns,
        key=lambda t: t[0]
    )

    reqs = st["llm_requests"]
    n = lambda x: f"{x:,}"

    last = (
        st["last_request_at"].replace("T", " ")[:16] + " IST"
        if st["last_request_at"]
        else "never"
    )

    # ===================== MODEL-WISE DATA =====================

    model_names = sorted({
        m.get("model") or "Unknown"
        for _, _, m in turns
    })

    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()

    dates = [
        (today - timedelta(days=i)).isoformat()
        for i in range(6, -1, -1)
    ]

    # Date -> Model -> Tokens
    model_daily = {
        d: {model: 0 for model in model_names}
        for d in dates
    }

    for _, _, m in turns:
        request_date = m["time"][:10]
        model = m.get("model") or "Unknown"

        if request_date in model_daily:
            model_daily[request_date].setdefault(model, 0)
            model_daily[request_date][model] += (
                m["usage"].get("total", 0)
            )

    chart_data = {
        "dates": dates,
        "models": model_names,
        "values": model_daily,
    }

    chart_json = json.dumps(
        chart_data,
        ensure_ascii=False
    ).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    # All models are checked by default.
    model_options = "".join(
        f"""
        <label class="model-option">
            <input
                type="checkbox"
                class="model-check"
                value="{escape(model, quote=True)}"
                checked
            >
            <span>{escape(model)}</span>
        </label>
        """
        for model in model_names
    )

    # ===================== STAT CARDS =====================

    cards = "".join([
        _card("LLM requests", n(reqs), "blue"),
        _card("Total tokens", n(st["total_tokens"]), "blue"),
        _card("Prompt tokens (input)", n(st["prompt_tokens"])),
        _card("Completion tokens (output)", n(st["completion_tokens"])),
        _card("Sessions created", n(st["sessions_created"]), "blue"),
        _card("Active sessions", n(len(sessions))),
        _card("Messages saved", n(len(turns))),
        _card(
            "Models used",
            n(len(model_names)),
            "blue"
        ),
        _card(
            "Avg tokens / request",
            n(round(st["total_tokens"] / reqs) if reqs else 0)
        ),
        _card("Failed LLM requests", n(st["failed_requests"])),
        _card(
            "Questions with no chunk",
            n(sum(
                1 for _, _, m in turns
                if not m.get("chunks")
            ))
        ),
        _card("Last request", last, "sm"),
    ])

    # ===================== RECENT REQUESTS =====================

    rows = "".join(
        f'<tr>'

        f'<td class="muted" title="{escape(t)}">'
        f'{escape(t[5:16].replace("T", " "))}'
        f'</td>'

        f'<td title="{escape(s["title"])}">'
        f'<a href="/chat/{s["id"]}">'
        f'{escape(s["title"])}'
        f'</a>'
        f'</td>'

        f'<td title="{escape(m.get("model") or "Unknown")}">'
        f'{escape(m.get("model") or "Unknown")}'
        f'</td>'

        f'<td class="q" title="{escape(m["request"])}">'
        f'{escape(m["request"])}'
        f'</td>'

        f'<td class="num">'
        f'{m["usage"]["prompt"]} + '
        f'{m["usage"]["completion"]} = '
        f'<b>{m["usage"]["total"]}</b>'
        f'</td>'

        f'</tr>'

        for t, s, m in recent
    ) or (
        '<tr><td colspan="5" class="muted">'
        'No requests yet. Ask something in Chat.'
        '</td></tr>'
    )

    # ===================== CHART JAVASCRIPT =====================

    chart_js = """
    (() => {
        const DATA = __CHART_DATA__;

        const chartBars = document.getElementById("chart-bars");
        const legend = document.getElementById("chart-legend");
        const allCheck = document.getElementById("all-models");
        const checks = Array.from(
            document.querySelectorAll(".model-check")
        );
        const filterLabel = document.getElementById("filter-label");

        if (!chartBars || !allCheck) return;

        const number = value => Number(value || 0).toLocaleString();

        const colors = {};

        DATA.models.forEach((model, index) => {
            colors[model] = `hsl(${(index * 67 + 210) % 360}, 58%, 53%)`;
        });

        function updateChart() {
            const selected = checks
                .filter(check => check.checked)
                .map(check => check.value);

            allCheck.checked = selected.length === checks.length;

            filterLabel.textContent =
                selected.length === checks.length
                    ? "All models"
                    : `${selected.length} selected`;

            legend.innerHTML = "";

            selected.forEach(model => {
                const item = document.createElement("div");
                item.className = "legend-item";

                const dot = document.createElement("span");
                dot.className = "legend-dot";
                dot.style.background = colors[model];

                const label = document.createElement("span");
                label.textContent = model;

                item.append(dot, label);
                legend.appendChild(item);
            });

            const dailyTotals = DATA.dates.map(date => {
                return selected.reduce(
                    (sum, model) =>
                        sum + Number(DATA.values[date]?.[model] || 0),
                    0
                );
            });

            const peak = Math.max(...dailyTotals, 1);

            chartBars.innerHTML = "";

            if (!selected.length) {
                chartBars.innerHTML =
                    '<div class="chart-empty">Select at least one model to view usage.</div>';
                return;
            }

            DATA.dates.forEach((date, index) => {
                const column = document.createElement("div");
                column.className = "day-column";

                const total = dailyTotals[index];

                const totalLabel = document.createElement("div");
                totalLabel.className = "day-total";
                totalLabel.textContent = number(total);

                const stack = document.createElement("div");
                stack.className = "day-stack";

                stack.title = `${date}: ${number(total)} tokens`;

                selected.forEach(model => {
                    const tokens = Number(
                        DATA.values[date]?.[model] || 0
                    );

                    if (!tokens) return;

                    const segment = document.createElement("div");
                    segment.className = "day-segment";

                    segment.style.height =
                        `${(tokens / peak) * 120}px`;

                    segment.style.background = colors[model];

                    segment.title = `${model}: ${number(tokens)} tokens`;

                    stack.appendChild(segment);
                });

                const dayLabel = document.createElement("div");
                dayLabel.className = "day-label";
                dayLabel.textContent = date.slice(5);

                column.append(totalLabel, stack, dayLabel);
                chartBars.appendChild(column);
            });
        }

        allCheck.addEventListener("change", () => {
            checks.forEach(check => {
                check.checked = allCheck.checked;
            });

            updateChart();
        });

        checks.forEach(check => {
            check.addEventListener("change", updateChart);
        });

        updateChart();
    })();
    """

    chart_js = chart_js.replace("__CHART_DATA__", chart_json)

    # ===================== DASHBOARD HTML =====================

    return f"""
    <div class="topbar">
        <b>Dashboard</b>
        <span>Read from stats.json and chat.json</span>
    </div>

    <div class="page">

        <div class="grid">
            {cards}
        </div>

        <div class="row2">

            <section>

                <div class="chart-header">
                    <h3>Tokens per model (last 7 days)</h3>

                    <details class="model-filter">
                        <summary>
                            <span id="filter-label">All models</span>
                            &#9662;
                        </summary>

                        <div class="model-options">

                            <label class="model-option all">
                                <input
                                    type="checkbox"
                                    id="all-models"
                                    checked
                                >
                                <span>All models</span>
                            </label>

                            {model_options or '<div class="chart-empty">No models used yet</div>'}

                        </div>
                    </details>
                </div>

                <div class="chart-box">
                    <div class="chart-legend" id="chart-legend"></div>

                    <div class="chart-bars" id="chart-bars">
                        <div class="chart-empty">Loading chart...</div>
                    </div>
                </div>

            </section>

            <section>

                <h3>Recent requests</h3>

                <div class="table-scroll">
                    <table>
                        <colgroup>
                            <col style="width: 14%">
                            <col style="width: 18%">
                            <col style="width: 23%">
                            <col style="width: 25%">
                            <col style="width: 20%">
                        </colgroup>

                        <thead>
                            <tr>
                                <th>Time</th>
                                <th>Session</th>
                                <th>Model</th>
                                <th>Question</th>
                                <th>Tokens in + out</th>
                            </tr>
                        </thead>

                        <tbody>
                            {rows}
                        </tbody>
                    </table>
                </div>

            </section>

        </div>

    </div>

    <script>
    {chart_js}
    </script>
    """
