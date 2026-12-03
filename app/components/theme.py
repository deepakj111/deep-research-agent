"""
app/components/theme.py

Centralized CSS theme for the DeepResearch Agent Streamlit UI.

Design: Dark-mode base with glassmorphic panels, gradient accents,
and micro-animation keyframes. Injected once via st.markdown() at
app start-up so all pages inherit the same visual identity.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import streamlit as st

# ────────────────────────── Color Palette ─────────────────────────────────────

COLORS = {
    "bg_primary": "#0e1117",
    "bg_secondary": "#161b22",
    "bg_glass": "rgba(22, 27, 34, 0.75)",
    "border_glass": "rgba(255, 255, 255, 0.08)",
    "accent_teal": "#00C49F",
    "accent_blue": "#0088FE",
    "accent_orange": "#FF8042",
    "accent_purple": "#8B5CF6",
    "accent_pink": "#EC4899",
    "text_primary": "#E6EDF3",
    "text_secondary": "#8B949E",
    "text_muted": "#484F58",
    "success": "#3FB950",
    "warning": "#D29922",
    "error": "#F85149",
}

SOURCE_COLORS = {
    "web": COLORS["accent_teal"],
    "arxiv": COLORS["accent_blue"],
    "github": COLORS["accent_orange"],
}


# ────────────────────────── Global CSS ────────────────────────────────────────

_GLOBAL_CSS = """
<style>
/* ─── Import Google Fonts ─── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ─── Root Variables ─── */
:root {
    --bg-primary: #0e1117;
    --bg-secondary: #161b22;
    --bg-glass: rgba(22, 27, 34, 0.75);
    --border-glass: rgba(255, 255, 255, 0.08);
    --accent-teal: #00C49F;
    --accent-blue: #0088FE;
    --accent-orange: #FF8042;
    --accent-purple: #8B5CF6;
    --text-primary: #E6EDF3;
    --text-secondary: #8B949E;
    --success: #3FB950;
    --warning: #D29922;
    --error: #F85149;
}

/* ─── Global Typography ─── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
code, pre, [data-testid="stCode"] {
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
}

/* ─── Glassmorphic Panel ─── */
.glass-panel {
    background: var(--bg-glass);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 1rem;
}

/* ─── Thought Log Container ─── */
/* ─── Thought Log Container (Crisp White High-Contrast) ─── */
.thought-log {
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    max-height: 650px;
    overflow-y: auto;
    scrollbar-width: thin;
    scrollbar-color: #0969da #f6f8fa;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
}
.thought-log::-webkit-scrollbar { width: 8px; }
.thought-log::-webkit-scrollbar-track { background: #f6f8fa; border-radius: 4px; }
.thought-log::-webkit-scrollbar-thumb {
    background: #0969da;
    border-radius: 4px;
}

/* ─── High-Contrast Thought Card ─── */
.thought-card {
    background: #f6f8fa;
    border: 1px solid #d8dee4;
    border-left: 5px solid #0969da;
    border-radius: 8px;
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.9rem;
    animation: slideIn 0.3s ease-out;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    font-size: 0.88rem;
}
.thought-card.node_start {
    border-left-color: #8250df;
    background: linear-gradient(90deg, rgba(130, 80, 223, 0.08), #f6f8fa);
}
.thought-card.node_end {
    border-left-color: #1a7f37;
    background: linear-gradient(90deg, rgba(26, 127, 55, 0.08), #f6f8fa);
}
.thought-card.llm_start {
    border-left-color: #0969da;
    background: linear-gradient(90deg, rgba(9, 105, 218, 0.06), #f6f8fa);
}
.thought-card.llm_end {
    border-left-color: #1a7f37;
    background: linear-gradient(90deg, rgba(26, 127, 55, 0.06), #f6f8fa);
}
.thought-card.tool_call {
    border-left-color: #cf222e;
    background: linear-gradient(90deg, rgba(207, 34, 46, 0.06), #f6f8fa);
}
.thought-card.tool_result {
    border-left-color: #1a7f37;
    background: linear-gradient(90deg, rgba(26, 127, 55, 0.06), #f6f8fa);
}
.thought-card.complete {
    border-left-color: #0969da;
    background: linear-gradient(90deg, rgba(9, 105, 218, 0.08), #f6f8fa);
}
.thought-card-header {
    display: flex;
    align-items: center;
    font-weight: 700;
    font-size: 0.95rem;
    margin-bottom: 0.4rem;
    color: #1f2328;
}
.thought-card-icon {
    margin-right: 0.6rem;
    font-size: 1.15rem;
}
.thought-card-body {
    color: #24292f;
    font-size: 0.85rem;
    word-break: break-word;
}
.thought-card-body pre {
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    max-height: 400px;
    overflow: auto;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #1f2328;
    white-space: pre-wrap;
    scrollbar-width: thin;
    margin-top: 0.5rem;
}
.thought-card-body details {
    margin-top: 0.5rem;
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 0.5rem 0.8rem;
}
.thought-card-body summary {
    font-weight: 700;
    cursor: pointer;
    color: #0969da;
    font-size: 0.85rem;
    user-select: none;
}

/* ─── JSON Pretty Viewer & Syntax Highlighting ─── */
.json-view-container {
    background: #0d1117;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.9rem 1.1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    line-height: 1.5;
    max-height: 420px;
    overflow: auto;
    scrollbar-width: thin;
    scrollbar-color: #30363d #0d1117;
    margin-top: 0.5rem;
    box-shadow: inset 0 1px 4px rgba(0, 0, 0, 0.4);
}
.json-key { color: #79c0ff; font-weight: 600; }
.json-string { color: #a5d6ff; word-break: break-word; }
.json-number { color: #d2a8ff; font-weight: 500; }
.json-boolean { color: #ff7b72; font-weight: 700; }
.json-null { color: #8b949e; font-style: italic; }
.json-bracket { color: #8b949e; font-weight: 600; }

/* ─── Structured Key Summary Badges ─── */
.summary-pills-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-top: 0.4rem;
    margin-bottom: 0.6rem;
}
.summary-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 0.2rem 0.6rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #24292f;
    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
}
.summary-pill .pill-key {
    color: #57606a;
    font-weight: 500;
}
.summary-pill .pill-val {
    color: #0969da;
    font-weight: 700;
}

/* ─── Role Prompt Cards ─── */
.prompt-role-card {
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    margin-top: 0.5rem;
    margin-bottom: 0.5rem;
}
.prompt-role-card.system { border-left: 4px solid #8250df; }
.prompt-role-card.user { border-left: 4px solid #0969da; }
.role-badge {
    display: inline-block;
    padding: 0.15rem 0.5rem;
    border-radius: 4px;
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.4rem;
}
.role-badge.system { background: rgba(130, 80, 223, 0.12); color: #8250df; }
.role-badge.user { background: rgba(9, 105, 218, 0.12); color: #0969da; }

/* ─── Tool Result Card Items ─── */
.tool-result-item {
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 0.75rem 0.9rem;
    margin-top: 0.4rem;
    margin-bottom: 0.4rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
}
.tool-result-title {
    font-weight: 700;
    font-size: 0.88rem;
    color: #0969da;
    text-decoration: none;
}
.tool-result-title:hover { text-decoration: underline; }
.tool-result-url {
    font-size: 0.73rem;
    color: #57606a;
    word-break: break-all;
    margin-bottom: 0.3rem;
}
.tool-result-snippet {
    font-size: 0.8rem;
    color: #24292f;
    line-height: 1.4;
    background: #f6f8fa;
    padding: 0.4rem 0.6rem;
    border-radius: 4px;
    border: 1px solid #eaeef2;
}

/* ─── Live Activity Indicator ─── */
.live-activity {
    display: flex;
    align-items: center;
    padding: 0.5rem 1rem;
    border-radius: 8px;
    background: rgba(0, 196, 159, 0.1);
    border: 1px solid rgba(0, 196, 159, 0.2);
    color: var(--accent-teal);
    font-weight: 500;
    font-size: 0.9rem;
    margin-bottom: 1rem;
}

/* ─── Metric Card ─── */
.metric-card {
    background: linear-gradient(135deg, rgba(0,196,159,0.08), rgba(0,136,254,0.08));
    border: 1px solid var(--border-glass);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.7rem;
    transition: transform 0.2s ease;
}
.metric-card:hover { transform: translateY(-1px); }
.metric-card .label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}
.metric-card .value {
    font-size: 1.35rem;
    font-weight: 600;
    color: var(--text-primary);
}

/* ─── Source Badge ─── */
.source-badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 9999px;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0.15rem;
}
.source-badge.web { background: rgba(0,196,159,0.15); color: var(--accent-teal); }
.source-badge.arxiv { background: rgba(0,136,254,0.15); color: var(--accent-blue); }
.source-badge.github { background: rgba(255,128,66,0.15); color: var(--accent-orange); }

/* ─── Status Indicator ─── */
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.status-dot.running { background: var(--accent-teal); animation: pulse 1.5s ease-in-out infinite; }
.status-dot.completed { background: var(--success); }
.status-dot.failed { background: var(--error); }
.status-dot.rejected { background: var(--warning); }

/* ─── Hero Header ─── */
.hero-header {
    text-align: center;
    padding: 1.5rem 0 1rem;
}
.hero-header h1 {
    background: linear-gradient(135deg, var(--accent-teal), var(--accent-blue), var(--accent-purple));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0;
}
.hero-header .subtitle {
    color: var(--text-secondary);
    font-size: 0.95rem;
    margin-top: 0.4rem;
}

/* ─── Animations ─── */
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.5; transform: scale(1.15); }
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
.animate-in {
    animation: fadeIn 0.35s ease-out;
}

/* ─── Table Improvements ─── */
.stDataFrame table {
    border-collapse: separate;
    border-spacing: 0;
}
.stDataFrame th {
    background: var(--bg-secondary) !important;
    font-weight: 600;
    text-transform: uppercase;
    font-size: 0.72rem;
    letter-spacing: 0.04em;
}

/* ─── Markdown Comparison Tables & Visuals ─── */
.stMarkdown table {
    width: 100%;
    border-collapse: collapse;
    margin: 1.5rem 0;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.88rem;
}
.stMarkdown th {
    background: rgba(30, 58, 138, 0.5) !important;
    color: #e6edf3 !important;
    padding: 10px 14px;
    font-weight: 600;
    text-align: left;
    border-bottom: 2px solid rgba(0, 196, 159, 0.4);
}
.stMarkdown td {
    padding: 9px 14px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    color: #c9d1d9;
    vertical-align: top;
}
.stMarkdown tr:nth-child(even) {
    background: rgba(255, 255, 255, 0.02);
}
.stMarkdown tr:hover {
    background: rgba(0, 196, 159, 0.05);
}
.stMarkdown img {
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
    margin: 1rem 0;
}
.stMarkdown blockquote {
    border-left: 4px solid var(--accent-teal);
    background: rgba(0, 196, 159, 0.06);
    padding: 0.8rem 1.2rem;
    border-radius: 0 8px 8px 0;
    margin: 1.2rem 0;
}

/* ─── History Run Card ─── */
.run-card {
    background: var(--bg-glass);
    border: 1px solid var(--border-glass);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    cursor: pointer;
    transition: all 0.2s ease;
    position: relative;
}
.run-card:hover {
    border-color: rgba(0, 196, 159, 0.4);
    background: rgba(0, 196, 159, 0.05);
    transform: translateX(2px);
}
.run-card.active {
    border-color: var(--accent-teal);
    background: rgba(0, 196, 159, 0.08);
}
.run-card-query {
    font-size: 0.82rem;
    color: var(--text-primary);
    font-weight: 500;
    margin-bottom: 0.35rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.run-card-meta {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.72rem;
    color: var(--text-secondary);
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 0.12rem 0.5rem;
    border-radius: 9999px;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.status-pill.running {
    background: rgba(0, 196, 159, 0.15);
    color: var(--accent-teal);
}
.status-pill.completed {
    background: rgba(63, 185, 80, 0.15);
    color: var(--success);
}
.status-pill.failed {
    background: rgba(248, 81, 73, 0.15);
    color: var(--error);
}
.status-pill.rejected {
    background: rgba(210, 153, 34, 0.15);
    color: var(--warning);
}

/* ─── Report Viewer ─── */
.report-viewer {
    background: var(--bg-glass);
    border: 1px solid var(--border-glass);
    border-radius: 12px;
    padding: 2rem;
    line-height: 1.75;
    font-size: 0.95rem;
}
.report-viewer h1, .report-viewer h2, .report-viewer h3 {
    color: var(--accent-teal);
    margin-top: 1.5rem;
}

/* ─── Slide-in animation ─── */
@keyframes slideIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ─── Hide Close Button on st.dialog Modal ─── */
[data-testid="stDialog"] button[aria-label="Close"],
[data-testid="stModal"] button[aria-label="Close"],
div[role="dialog"] button[aria-label="Close"],
div[role="dialog"] button[data-testid="stBaseButton-headerNoPadding"],
div[role="dialog"] header button {
    display: none !important;
}

/* ─── Crisp White Professional Landing Panel ─── */
.white-panel {
    background: #ffffff !important;
    border: 1px solid #d0d7de !important;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.06);
    color: #1f2328 !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.white-panel:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.1);
}
.white-panel h4 {
    color: #0969da !important;
    font-weight: 700;
    margin-top: 0;
    margin-bottom: 0.6rem;
    font-size: 1.1rem;
}
.white-panel p {
    color: #57606a !important;
    font-size: 0.9rem;
    line-height: 1.55;
    margin: 0;
}

/* ─── Live Status Bar & Stopwatch Badge ─── */
.status-bar-container {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #ffffff;
    border: 1px solid #0969da;
    border-left: 5px solid #0969da;
    border-radius: 10px;
    padding: 0.75rem 1.2rem;
    margin-bottom: 1rem;
    box-shadow: 0 2px 8px rgba(9, 105, 218, 0.1);
}
.status-bar-text {
    font-weight: 600;
    font-size: 0.92rem;
    color: #1f2328;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.status-bar-text b {
    color: #0969da;
}
.stopwatch-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: #f6f8fa;
    border: 1px solid #d0d7de;
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 700;
    color: #0969da;
}
.stopwatch-badge.running {
    border-color: #3fb950;
    color: #1a7f37;
    background: #dafbe1;
}
.stopwatch-badge.stopped {
    border-color: #8250df;
    color: #8250df;
    background: #f3e8ff;
}

/* ─── Interactive Citation Hovercards ─── */
.citation-badge {
    position: relative;
    display: inline-flex;
    align-items: center;
    cursor: pointer;
    background: rgba(88, 166, 255, 0.15);
    color: #58a6ff;
    border: 1px solid rgba(88, 166, 255, 0.35);
    border-radius: 4px;
    padding: 0.05rem 0.4rem;
    font-size: 0.78rem;
    font-weight: 600;
    text-decoration: none;
    margin: 0 2px;
    transition: all 0.2s ease-in-out;
}
.citation-badge:hover {
    background: rgba(88, 166, 255, 0.3);
    border-color: #58a6ff;
    box-shadow: 0 0 8px rgba(88, 166, 255, 0.4);
}
.citation-tooltip {
    visibility: hidden;
    position: absolute;
    bottom: 130%;
    left: 50%;
    transform: translateX(-50%);
    width: 290px;
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.65rem 0.8rem;
    color: #e6edf3;
    font-size: 0.74rem;
    line-height: 1.35;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.65);
    z-index: 9999;
    opacity: 0;
    transition: opacity 0.2s ease, visibility 0.2s ease;
    pointer-events: none;
    text-align: left;
}
.citation-badge:hover .citation-tooltip {
    visibility: visible;
    opacity: 1;
}
.citation-tooltip .ct-title {
    font-weight: 700;
    color: #58a6ff;
    margin-bottom: 3px;
}
.citation-tooltip .ct-type {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    background: #21262d;
    font-size: 0.68rem;
    color: #8b949e;
    margin-bottom: 4px;
}
.citation-tooltip .ct-snippet {
    color: #c9d1d9;
    font-size: 0.72rem;
    max-height: 80px;
    overflow: hidden;
}

/* ─── Node Execution Waterfall Timeline ─── */
.waterfall-container {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    margin: 0.6rem 0;
}
.waterfall-row {
    display: flex;
    align-items: center;
    margin: 0.35rem 0;
    font-size: 0.78rem;
}
.waterfall-label {
    width: 140px;
    font-weight: 600;
    color: #c9d1d9;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.waterfall-track {
    flex-grow: 1;
    background: #21262d;
    height: 14px;
    border-radius: 4px;
    position: relative;
    overflow: hidden;
    margin: 0 0.8rem;
}
.waterfall-bar {
    height: 100%;
    border-radius: 4px;
    transition: width 0.3s ease;
}
.waterfall-meta {
    width: 90px;
    text-align: right;
    color: #8b949e;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
}
</style>
"""


def inject_theme() -> None:
    """Inject the global CSS theme. Call once at the top of the main app."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


def hero_header(title: str = "DeepResearch Agent", subtitle: str = "") -> None:
    """Render the gradient hero header."""
    sub_html = f'<div class="subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="hero-header"><h1>{title}</h1>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str) -> None:
    """Render a single KPI metric card."""
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def source_badge(source_type: str) -> str:
    """Return an HTML badge for a source type."""
    return f'<span class="source-badge {source_type}">{source_type}</span>'


def status_dot(status: str) -> str:
    """Return an HTML status indicator dot."""
    return f'<span class="status-dot {status}"></span>'


_IST_TZ = timezone(timedelta(hours=5, minutes=30))


def format_ist(dt_input: str | datetime | float | int | None, fmt: str = "%I:%M:%S %p IST") -> str:
    """Convert any UTC/ISO datetime string, float epoch, or datetime object to Indian Standard Time (IST)."""
    if not dt_input:
        return datetime.now(_IST_TZ).strftime(fmt)
    try:
        if isinstance(dt_input, (int, float)):
            dt = datetime.fromtimestamp(dt_input, tz=UTC)
        elif isinstance(dt_input, str):
            s = dt_input.strip()
            if s.isdigit() or (s.replace(".", "", 1).isdigit() and s.count(".") == 1):
                dt = datetime.fromtimestamp(float(s), tz=UTC)
            else:
                s_clean = s.replace("Z", "+00:00")
                dt = datetime.fromisoformat(s_clean)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
        elif isinstance(dt_input, datetime):
            dt = dt_input
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
        else:
            return str(dt_input)
        return dt.astimezone(_IST_TZ).strftime(fmt)
    except Exception:
        return str(dt_input)


def citation_hovercard_html(
    number: int,
    title: str,
    source_type: str,
    url: str,
    snippet: str = "",
) -> str:
    """Return an HTML anchor with an interactive hovercard preview."""
    import html

    safe_title = html.escape(title[:75] + "..." if len(title) > 75 else title)
    safe_url = html.escape(url)
    safe_type = html.escape(source_type.upper())
    safe_snippet = html.escape(snippet[:180] + "..." if len(snippet) > 180 else snippet)

    return (
        f'<a href="{safe_url}" target="_blank" class="citation-badge">[{number}]'
        f'<span class="citation-tooltip">'
        f'<span class="ct-type">{safe_type}</span>'
        f'<div class="ct-title">{safe_title}</div>'
        f'<div class="ct-snippet">{safe_snippet}</div>'
        f"</span></a>"
    )


def node_waterfall_html(executions: list[dict]) -> str:
    """Render an interactive execution waterfall timeline for agent nodes."""
    import html

    if not executions:
        return ""
    max_latency = max((float(e.get("latency_ms") or 1.0) for e in executions), default=1.0) or 1.0
    color_map = {
        "classifier": "#8250df",
        "planner": "#0969da",
        "supervisor": "#1f883d",
        "web_agent": "#00C49F",
        "arxiv_agent": "#0088FE",
        "github_agent": "#FF8042",
        "critic": "#d29922",
        "synthesizer": "#8B5CF6",
        "writer": "#3FB950",
    }
    rows = []
    for exc in executions:
        node = str(exc.get("node_name", "node"))
        safe_node = html.escape(node)
        lat = float(exc.get("latency_ms") or 0.0)
        pct = max(4.0, min(100.0, (lat / max_latency) * 100))
        color = color_map.get(node, "#58a6ff")
        rows.append(
            f'<div class="waterfall-row">'
            f'<div class="waterfall-label" title="{safe_node}">{safe_node}</div>'
            f'<div class="waterfall-track">'
            f'<div class="waterfall-bar" style="width: {pct:.1f}%; background: {color};"></div>'
            f"</div>"
            f'<div class="waterfall-meta">{lat:.0f}ms</div>'
            f"</div>"
        )
    return (
        '<div class="waterfall-container">'
        '<div style="font-weight:700;font-size:0.85rem;color:#e6edf3;margin-bottom:0.5rem;">⏱ Node Execution Latency Waterfall</div>'
        + "".join(rows)
        + "</div>"
    )
