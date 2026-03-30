"""Streamlit interface for 56-1 One Report analysis."""
from datetime import datetime
import html
import json
import tempfile
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional

import streamlit as st

from src.agents.chat_agent import ChatAgent
from src.agents.judge_agent import JudgeAgent
from src.agents.qual_agent import QualAgent
from src.agents.quant_agent import QuantAgent
from src.config import (
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    GEMINI_MODEL,
    LLM_PROVIDER,
    TURBOQUANT_MODEL,
)
from src.ingestion.pdf_loader import SmartPDFLoader
from src.ingestion.vector_store import FinancialVectorStore
from src.tools.retrieval_tools import set_vector_store

st.set_page_config(
    page_title="56-1 Report Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --bbg-bg: #06080b;
        --bbg-bg-soft: #0b0f13;
        --bbg-panel: #11161b;
        --bbg-panel-soft: #151b21;
        --bbg-border: #2a3138;
        --bbg-text: #f4efe7;
        --bbg-dim: #92a0ad;
        --bbg-amber: #ff9f1a;
        --bbg-amber-soft: #ffd089;
        --bbg-green: #7cf29a;
        --bbg-red: #ff6b6b;
        --bbg-yellow: #f2c94c;
        --bbg-blue: #6ea8fe;
    }
    html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background:
            radial-gradient(circle at top right, rgba(255, 159, 26, 0.10), transparent 24%),
            radial-gradient(circle at top left, rgba(110, 168, 254, 0.07), transparent 18%),
            var(--bbg-bg);
        color: var(--bbg-text);
    }
    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(255, 159, 26, 0.08), transparent 8%),
            #090c10;
        border-right: 1px solid var(--bbg-border);
    }
    html, body, [data-testid="stMarkdownContainer"], [data-testid="stText"], label, input, textarea, button {
        font-family: "IBM Plex Mono", "SFMono-Regular", "Menlo", "Monaco", "Consolas", monospace;
    }
    .block-container {
        padding-top: 5rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: var(--bbg-text);
        letter-spacing: 0.02em;
    }
    .stApp p, .stApp li, .stApp label, .stApp span {
        color: var(--bbg-text);
    }
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(180deg, #ffba55 0%, #ff9200 100%);
        color: #140d05;
        border: none;
        border-radius: 6px;
        font-weight: 800;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        box-shadow: 0 10px 24px rgba(255, 146, 0, 0.18);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background: linear-gradient(180deg, #ffc56e 0%, #ffa31a 100%);
        color: #140d05;
    }
    .stButton > button:disabled, .stDownloadButton > button:disabled {
        background: #293039;
        color: #7e8993;
        box-shadow: none;
    }
    [data-testid="stFileUploader"] {
        background: var(--bbg-panel);
        border: 1px dashed var(--bbg-border);
        border-radius: 10px;
        padding: 0.35rem;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #0b1014;
        border: 1px solid var(--bbg-border);
        border-radius: 9px;
        padding: 0.3rem;
    }
    button[data-baseweb="tab"] {
        background: transparent;
        color: var(--bbg-dim);
        border-radius: 6px;
        border: 1px solid transparent;
        font-weight: 700;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--bbg-amber);
        background: rgba(255, 159, 26, 0.12);
        border-color: rgba(255, 159, 26, 0.32);
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, var(--bbg-panel-soft) 0%, #0e1318 100%);
        border: 1px solid var(--bbg-border);
        border-left: 3px solid var(--bbg-amber);
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
    }
    div[data-testid="stMetricLabel"] {
        color: var(--bbg-dim);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetricValue"] {
        color: var(--bbg-text);
    }
    div[data-testid="stMetricDelta"] {
        color: var(--bbg-amber);
    }
    [data-testid="stExpander"], [data-testid="stAlert"] {
        background: var(--bbg-panel);
        border: 1px solid var(--bbg-border);
        border-radius: 8px;
    }
    [data-testid="stChatMessage"] {
        background: var(--bbg-panel);
        border: 1px solid var(--bbg-border);
        border-radius: 8px;
        padding: 0.35rem 0.55rem;
    }
    [data-testid="stMarkdownContainer"] code {
        color: var(--bbg-amber-soft);
        background: rgba(255, 159, 26, 0.10);
        padding: 0.1rem 0.22rem;
        border-radius: 4px;
    }
    .terminal-hero {
        background:
            linear-gradient(135deg, rgba(255, 159, 26, 0.06), transparent 28%),
            linear-gradient(180deg, #10151a 0%, #0a0e12 100%);
        border: 1px solid var(--bbg-border);
        border-radius: 18px;
        padding: 1.1rem 1.15rem 1rem 1.15rem;
        margin-bottom: 1rem;
        box-shadow: 0 18px 50px rgba(0, 0, 0, 0.25);
        width: 100%;
        box-sizing: border-box;
        overflow: hidden;
    }
    .terminal-hero-kicker {
        color: var(--bbg-amber);
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        margin-bottom: 0.4rem;
        font-weight: 800;
    }
    .terminal-hero-title {
        margin: 0;
        font-size: clamp(1.45rem, 4vw, 2.35rem);
        color: var(--bbg-text);
        line-height: 1.05;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .terminal-hero-sub {
        margin-top: 0.45rem;
        color: var(--bbg-dim);
        font-size: 0.84rem;
        line-height: 1.4;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .ticker-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(min(160px, 100%), 1fr));
        gap: 0.7rem;
        margin-top: 1rem;
        align-items: stretch;
    }
    .ticker-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.00));
        border: 1px solid var(--bbg-border);
        border-radius: 10px;
        padding: 0.75rem 0.8rem;
        min-height: 90px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
    }
    .ticker-label {
        color: var(--bbg-dim);
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.45rem;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .ticker-value {
        font-size: 1.12rem;
        font-weight: 800;
        color: var(--bbg-text);
        line-height: 1.15;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .ticker-sub {
        margin-top: 0.3rem;
        color: var(--bbg-dim);
        font-size: 0.78rem;
        overflow-wrap: anywhere;
        word-break: break-word;
    }
    .terminal-hero-welcome {
        max-width: 980px;
        margin-left: auto;
        margin-right: auto;
    }
    .tone-positive { color: var(--bbg-green); }
    .tone-negative { color: var(--bbg-red); }
    .tone-mixed { color: var(--bbg-yellow); }
    .tone-neutral { color: var(--bbg-blue); }
    .panel-heading {
        margin: 0.4rem 0 0.85rem 0;
    }
    .panel-kicker {
        color: var(--bbg-amber);
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 800;
    }
    .panel-title {
        color: var(--bbg-text);
        font-size: 1rem;
        margin-top: 0.22rem;
        font-weight: 700;
    }
    .data-card {
        background: linear-gradient(180deg, var(--bbg-panel-soft) 0%, #0d1217 100%);
        border: 1px solid var(--bbg-border);
        border-left: 3px solid var(--bbg-amber);
        border-radius: 10px;
        padding: 0.85rem 0.9rem;
        min-height: 118px;
        margin-bottom: 0.75rem;
    }
    .data-card.empty {
        border-left-color: #52606d;
        opacity: 0.78;
    }
    .data-card.positive { border-left-color: var(--bbg-green); }
    .data-card.negative { border-left-color: var(--bbg-red); }
    .data-card.mixed, .data-card.neutral { border-left-color: var(--bbg-yellow); }
    .data-card-label {
        color: var(--bbg-dim);
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.55rem;
    }
    .data-card-value {
        color: var(--bbg-text);
        font-size: 1.25rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .data-card-footer {
        display: flex;
        justify-content: space-between;
        gap: 0.6rem;
        margin-top: 0.75rem;
        font-size: 0.76rem;
    }
    .data-card-delta {
        font-weight: 700;
    }
    .data-card-pages {
        color: var(--bbg-dim);
        text-align: right;
    }
    .verdict-box {
        padding: 1.5rem;
        border-radius: 14px;
        text-align: left;
        margin: 1rem 0;
        border-left-width: 6px;
        border-left-style: solid;
        box-shadow: 0 18px 40px rgba(0,0,0,0.18);
    }
    .verdict-positive {
        background: linear-gradient(180deg, #0f1612 0%, #0b110d 100%);
        border: 1px solid rgba(124, 242, 154, 0.25);
        border-left-color: var(--bbg-green);
    }
    .verdict-negative {
        background: linear-gradient(180deg, #180f11 0%, #100a0b 100%);
        border: 1px solid rgba(255, 107, 107, 0.25);
        border-left-color: var(--bbg-red);
    }
    .verdict-mixed {
        background: linear-gradient(180deg, #17140b 0%, #110f09 100%);
        border: 1px solid rgba(242, 201, 76, 0.28);
        border-left-color: var(--bbg-amber);
    }
    .verdict-box h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--bbg-text);
    }
    .verdict-box p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
        color: var(--bbg-dim);
    }
    .db-card {
        background: var(--bbg-panel);
        border: 1px solid var(--bbg-border);
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0 1rem 0;
    }
    .db-card-header {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid var(--bbg-border);
    }
    .db-card-header .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--bbg-green);
    }
    .db-card-header .status-dot.empty {
        background: #697684;
    }
    .db-card-header span {
        font-weight: 600;
        font-size: 0.9rem;
        color: var(--bbg-text);
    }
    .db-card-content {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        font-size: 0.85rem;
    }
    .db-card-content .label {
        color: var(--bbg-dim);
    }
    .db-card-content .value {
        color: var(--bbg-text);
        font-weight: 500;
        text-align: right;
    }
    .db-card-source {
        margin-top: 0.75rem;
        padding-top: 0.75rem;
        border-top: 1px solid var(--bbg-border);
        font-size: 0.8rem;
        color: var(--bbg-dim);
        word-break: break-all;
    }
    .db-empty {
        background: var(--bbg-panel);
        border: 1px dashed var(--bbg-border);
        border-radius: 8px;
        padding: 1.5rem 1rem;
        text-align: center;
        margin: 0.5rem 0 1rem 0;
    }
    .db-empty-icon {
        font-size: 2rem;
        margin-bottom: 0.5rem;
        opacity: 0.5;
    }
    .db-empty-text {
        font-size: 0.85rem;
        color: var(--bbg-dim);
    }
    .section-header {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--bbg-amber);
        margin: 1.5rem 0 0.75rem 0;
        font-weight: 600;
    }
    .memo-shell {
        background: linear-gradient(180deg, #12171d 0%, #0d1116 100%);
        border: 1px solid var(--bbg-border);
        border-radius: 16px;
        padding: 1.25rem 1.25rem 0.5rem 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
    }
    .memo-kicker {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--bbg-amber);
        margin-bottom: 0.35rem;
        font-weight: 700;
    }
    .memo-title {
        font-size: 1.65rem;
        line-height: 1.1;
        margin: 0;
        color: var(--bbg-text);
    }
    .memo-meta {
        color: var(--bbg-dim);
        font-size: 0.88rem;
        margin: 0.5rem 0 1rem 0;
    }
    @media (max-width: 900px) {
        .ticker-grid {
            grid-template-columns: repeat(auto-fit, minmax(min(140px, 100%), 1fr));
        }
        .terminal-hero-title {
            font-size: clamp(1.3rem, 5vw, 1.75rem);
        }
        .terminal-hero {
            padding: 0.95rem 1rem 0.95rem 1rem;
        }
    }
    @media (max-width: 640px) {
        .terminal-hero {
            padding: 0.85rem 0.9rem 0.9rem 0.9rem;
            border-radius: 14px;
        }
        .terminal-hero-kicker {
            letter-spacing: 0.07em;
        }
        .ticker-grid {
            gap: 0.55rem;
        }
        .ticker-card {
            padding: 0.65rem 0.7rem;
            min-height: 82px;
        }
        .ticker-value {
            font-size: 1rem;
        }
        .ticker-sub {
            font-size: 0.74rem;
        }
    }
</style>
""",
    unsafe_allow_html=True,
)


def init_session() -> None:
    """Initialize session state."""
    defaults = {
        "report_loaded": False,
        "vector_store": None,
        "analysis_result": None,
        "quant_result": None,
        "qual_result": None,
        "chat_history": [],
        "chat_suggestions": ChatAgent.suggest_followups(),
        "pending_chat_question": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_analysis_state() -> None:
    """Reset analysis results while keeping the loaded report."""
    st.session_state.analysis_result = None
    st.session_state.quant_result = None
    st.session_state.qual_result = None


def reset_chat_state() -> None:
    """Reset chat history and suggested questions."""
    st.session_state.chat_history = []
    st.session_state.chat_suggestions = ChatAgent.suggest_followups()
    st.session_state.pending_chat_question = None


@st.cache_resource
def get_quant_agent() -> QuantAgent:
    """Create and cache the quant agent for this Streamlit process."""
    return QuantAgent()


@st.cache_resource
def get_qual_agent() -> QualAgent:
    """Create and cache the qual agent for this Streamlit process."""
    return QualAgent()


@st.cache_resource
def get_judge_agent() -> JudgeAgent:
    """Create and cache the judge agent for this Streamlit process."""
    return JudgeAgent()


@st.cache_resource
def get_chat_agent() -> ChatAgent:
    """Create and cache the chat agent for this Streamlit process."""
    return ChatAgent()


def check_existing_db():
    """Check whether a persisted vector index already exists."""
    try:
        vs = FinancialVectorStore(load_embeddings=False)
        if vs.has_data():
            return vs, vs.get_metadata()
        return None, None
    except Exception:
        return None, None


def render_html_block(body: str) -> None:
    """Render raw HTML directly without markdown parsing."""
    st.html(dedent(body).strip())


def format_metric_value(metric: Optional[Dict[str, Any]]) -> str:
    """Format a metric value for UI display."""
    if not isinstance(metric, dict):
        return "N/A"

    current = metric.get("current_year")
    if isinstance(current, dict):
        value = current.get("value")
        unit = str(current.get("unit", "")).strip()
    else:
        value = current
        unit = ""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if "%" in unit:
        return f"{numeric:.1f}%"
    if unit.lower() == "x":
        return f"{numeric:.2f}x"
    if unit:
        if numeric.is_integer():
            return f"{numeric:,.0f} {unit}"
        return f"{numeric:,.2f} {unit}"
    if numeric.is_integer():
        return f"{numeric:,.0f}"
    return f"{numeric:,.2f}"


def format_metric_delta(metric: Optional[Dict[str, Any]]) -> Optional[str]:
    """Format a metric delta or growth value."""
    if not isinstance(metric, dict):
        return None

    delta = metric.get("change_percent", metric.get("growth_percent"))
    try:
        numeric = float(delta)
    except (TypeError, ValueError):
        return None
    return f"{numeric:+.1f}%"


def source_summary(sources: List[Dict[str, Any]]) -> str:
    """Summarize source citations into a short caption."""
    pages = []
    for source in sources[:3]:
        page = source.get("page")
        if page is None:
            continue
        pages.append(f"p.{page}")
    return ", ".join(dict.fromkeys(pages))


def get_report_label() -> str:
    """Best-effort label for the currently loaded report."""
    store = st.session_state.get("vector_store")
    if store is not None:
        try:
            metadata = store.get_metadata()
            source = metadata.get("source")
            if source and source != "Unknown":
                return Path(str(source)).name
        except Exception:
            pass
    return "Indexed Report"


def tone_class(value: str) -> str:
    """Map a semantic label to a terminal tone class."""
    normalized = str(value).strip().upper()
    if normalized in {"POSITIVE", "ALIGNED", "LOW", "READY", "INDEXED", "LOADED"}:
        return "positive"
    if normalized in {"NEGATIVE", "MISMATCH", "ERROR", "EMPTY", "HIGH"}:
        return "negative"
    if normalized in {"MIXED", "WATCH", "MEDIUM", "RE-INDEX REQUIRED"}:
        return "mixed"
    return "neutral"


def render_terminal_header(
    report_label: str,
    runtime_model: str,
    db_meta: Optional[Dict[str, Any]],
) -> None:
    verdict = st.session_state.get("analysis_result") or {}
    quant = st.session_state.get("quant_result") or {}
    qual = st.session_state.get("qual_result") or {}

    if verdict:
        status_value = "LIVE ANALYSIS"
        status_sub = str(verdict.get("confidence", "unknown")).upper()
    elif st.session_state.get("report_loaded"):
        status_value = "INDEX LOADED"
        status_sub = "READY"
    elif db_meta:
        status_value = "INDEX AVAILABLE"
        status_sub = "LOAD REQUIRED"
    else:
        status_value = "AWAITING INPUT"
        status_sub = "NO INDEX"

    quant_value = str(quant.get("overall_financial_health", "WAIT")).upper()
    qual_value = str(qual.get("overall_sentiment", "WAIT")).upper()
    verdict_value = str(verdict.get("final_signal", "WAIT")).upper()
    doc_value = f"{db_meta.get('financial_docs', 0)}/{db_meta.get('narrative_docs', 0)}" if db_meta else "0/0"
    doc_sub = "FIN/NARR CHUNKS"

    cards = [
        ("Status", status_value, status_sub),
        ("Quant", quant_value, str(quant.get("trend_classification", "pending")).upper()),
        ("Qual", qual_value, str(qual.get("risk_factors", {}).get("severity", "pending")).upper() if isinstance(qual.get("risk_factors"), dict) else "PENDING"),
        ("Verdict", verdict_value, str(verdict.get("confidence", "pending")).upper()),
        ("Index", doc_value, doc_sub),
    ]

    ticker_cards = []
    for label, value, sub in cards:
        ticker_cards.append(
            (
                f'<div class="ticker-card">'
                f'<div class="ticker-label">{html.escape(label)}</div>'
                f'<div class="ticker-value tone-{tone_class(value)}">{html.escape(value)}</div>'
                f'<div class="ticker-sub">{html.escape(sub)}</div>'
                f'</div>'
            )
        )

    render_html_block(
        f"""
        <div class="terminal-hero">
            <h1 class="terminal-hero-title">{html.escape(report_label)}</h1>
            <div class="terminal-hero-sub">
                MODEL // {html.escape(LLM_PROVIDER.upper())} · {html.escape(runtime_model)}
                <br>
                EMBEDDINGS // {html.escape(EMBEDDING_PROVIDER.upper())} · {html.escape(EMBEDDING_MODEL)}
            </div>
            <div class="ticker-grid">{''.join(ticker_cards)}</div>
        </div>
        """
    )


def render_section_heading(title: str, kicker: str) -> None:
    """Render a compact terminal section heading."""
    render_html_block(
        f"""
        <div class="panel-heading">
            <div class="panel-kicker">{html.escape(kicker)}</div>
            <div class="panel-title">{html.escape(title)}</div>
        </div>
        """
    )


def summarize_metric_for_memo(label: str, metric: Optional[Dict[str, Any]]) -> str:
    """Render one metric as a compact memo bullet."""
    if not isinstance(metric, dict):
        return f"- {label}: not available"

    value = format_metric_value(metric)
    delta = format_metric_delta(metric)
    source = source_summary(metric.get("sources", []))

    parts = [f"- {label}: {value}"]
    if delta:
        parts.append(f"({delta})")
    if source:
        parts.append(source)
    return " ".join(parts)


def build_investment_memo(
    quant_result: Optional[Dict[str, Any]],
    qual_result: Optional[Dict[str, Any]],
    verdict_result: Optional[Dict[str, Any]],
    report_label: str,
) -> str:
    """Build a downloadable investment memo in Markdown."""
    quant = quant_result or {}
    qual = qual_result or {}
    verdict = verdict_result or {}

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    signal = str(verdict.get("final_signal", "UNKNOWN")).upper()
    confidence = str(verdict.get("confidence", "unknown")).upper()
    trend = str(verdict.get("trend_classification", "unknown")).upper()
    summary = str(verdict.get("summary", "No final summary available.")).strip()
    recommendation = str(
        verdict.get("recommendation", "Further diligence is required before taking action.")
    ).strip()

    positives = verdict.get("key_findings", {}).get("positives", []) if isinstance(verdict.get("key_findings"), dict) else []
    negatives = verdict.get("key_findings", {}).get("negatives", []) if isinstance(verdict.get("key_findings"), dict) else []
    watch_items = verdict.get("key_findings", {}).get("watch_items", []) if isinstance(verdict.get("key_findings"), dict) else []
    analyst_concerns = qual.get("analyst_concerns", []) if isinstance(qual, dict) else []

    diligence_gaps = []
    for label, key in (
        ("Operating margin", "operating_margin"),
        ("Operating cash flow", "operating_cash_flow"),
        ("Free cash flow", "free_cash_flow"),
        ("OCF / net income", "ocf_to_net_income"),
    ):
        if not quant.get(key):
            diligence_gaps.append(f"Missing {label.lower()} in the extracted analysis.")

    if quant.get("error"):
        diligence_gaps.append(f"Quant output issue: {quant['error']}")
    if qual.get("error"):
        diligence_gaps.append(f"Qual output issue: {qual['error']}")
    if verdict.get("error"):
        diligence_gaps.append(f"Judge output issue: {verdict['error']}")
    if not diligence_gaps:
        diligence_gaps.append("Reconcile the strongest positive signal with management credibility before sizing exposure.")

    memo_lines = [
        "# Investment Memo",
        "",
        f"- Report: {report_label}",
        f"- Generated: {generated_at}",
        f"- Final signal: {signal}",
        f"- Confidence: {confidence}",
        f"- Trend: {trend}",
        "",
        "## Executive Summary",
        summary,
        "",
        recommendation,
        "",
        "## Financial Snapshot",
        summarize_metric_for_memo("Revenue", quant.get("revenue")),
        summarize_metric_for_memo("Net profit", quant.get("net_profit")),
        summarize_metric_for_memo("Gross margin", quant.get("gross_margin")),
        summarize_metric_for_memo("ROE", quant.get("roe")),
        summarize_metric_for_memo("Current ratio", quant.get("current_ratio")),
        summarize_metric_for_memo("Debt / equity", quant.get("debt_to_equity")),
        summarize_metric_for_memo("Operating cash flow", quant.get("operating_cash_flow")),
        summarize_metric_for_memo("Free cash flow", quant.get("free_cash_flow")),
        "",
        "## Narrative Readthrough",
        f"- Overall sentiment: {qual.get('overall_sentiment', 'UNKNOWN')}",
        f"- CEO tone: {qual.get('ceo_message', {}).get('tone', 'unknown') if isinstance(qual.get('ceo_message'), dict) else 'unknown'}",
        f"- Disconnect detected: {qual.get('ceo_message', {}).get('disconnect_detected', False) if isinstance(qual.get('ceo_message'), dict) else False}",
        f"- Risk severity: {qual.get('risk_factors', {}).get('severity', 'UNKNOWN') if isinstance(qual.get('risk_factors'), dict) else 'UNKNOWN'}",
        f"- Mitigation quality: {qual.get('risk_factors', {}).get('mitigation_quality', 'unknown') if isinstance(qual.get('risk_factors'), dict) else 'unknown'}",
        "",
        "## What Supports The Case",
    ]

    for item in positives[:4] or ["No strong positive findings were produced."]:
        memo_lines.append(f"- {item}")

    memo_lines.extend(["", "## What Could Break The Case"])
    for item in (negatives + watch_items + analyst_concerns)[:6] or ["No explicit risks were produced."]:
        memo_lines.append(f"- {item}")

    memo_lines.extend(["", "## Evidence Base"])
    for source in (quant.get("sources", [])[:3] if isinstance(quant.get("sources"), list) else []):
        memo_lines.append(f"- Quant: p.{source.get('page', 'unknown')} {source.get('item', 'Report excerpt')}")
    for source in (qual.get("source_quotes", [])[:3] if isinstance(qual.get("source_quotes"), list) else []):
        memo_lines.append(f"- Qual: p.{source.get('page', 'unknown')} {source.get('section', 'Report excerpt')}")

    memo_lines.extend(["", "## Diligence Gaps"])
    for item in diligence_gaps[:5]:
        memo_lines.append(f"- {item}")

    memo_lines.extend(
        [
            "",
            "## Decision Use",
            "- Use this memo for screening and discussion framing, not as a final investment committee document.",
            "- Validate cash conversion, liquidity, and the qualitative risk narrative before increasing exposure.",
        ]
    )

    return "\n".join(memo_lines).strip() + "\n"


def display_investment_memo(memo_markdown: str, report_label: str) -> None:
    """Render the memo preview tab."""
    render_html_block(
        f"""
        <div class="memo-shell">
            <div class="memo-kicker">Downloadable Output</div>
            <h2 class="memo-title">Investment Memo</h2>
            <p class="memo-meta">{report_label} · Structured from quant, qual, and verdict outputs</p>
        </div>
        """
    )
    st.markdown(memo_markdown)


def display_sources(sources: List[Dict[str, Any]], label: str = "Sources") -> None:
    """Render source citations in an expander."""
    if not sources:
        return

    with st.expander(label):
        for source in sources:
            page = source.get("page", "unknown")
            item = source.get("item") or source.get("section") or source.get("category") or "Report excerpt"
            st.markdown(f"- p.{page}: {item}")
            if source.get("quote"):
                st.caption(source["quote"])
            elif source.get("content"):
                st.caption(str(source["content"])[:260])


def render_metric_card(label: str, metric: Optional[Dict[str, Any]]) -> None:
    """Render a single metric card."""
    if not isinstance(metric, dict):
        render_html_block(
            f"""
            <div class="data-card empty">
                <div class="data-card-label">{html.escape(label)}</div>
                <div class="data-card-value">N/A</div>
                <div class="data-card-footer">
                    <span class="data-card-delta tone-neutral">NO SIGNAL</span>
                    <span class="data-card-pages">No source</span>
                </div>
            </div>
            """
        )
        return

    sentiment = str(metric.get("sentiment", "neutral")).lower()
    pages = source_summary(metric.get("sources", [])) or "No source"
    delta = format_metric_delta(metric) or "No delta"
    render_html_block(
        f"""
        <div class="data-card {html.escape(sentiment)}">
            <div class="data-card-label">{html.escape(label)}</div>
            <div class="data-card-value">{html.escape(format_metric_value(metric))}</div>
            <div class="data-card-footer">
                <span class="data-card-delta tone-{tone_class(sentiment)}">{html.escape(delta)}</span>
                <span class="data-card-pages">{html.escape(pages)}</span>
            </div>
        </div>
        """
    )


def display_quant(result: Dict[str, Any]) -> None:
    """Render the quantitative analysis view."""
    if "error" in result:
        st.error(result["error"])
        if result.get("raw"):
            with st.expander("Raw quant response"):
                st.text(result["raw"])
        return

    groups = [
        ("Core Performance", [("Revenue", "revenue"), ("Net Profit", "net_profit"), ("Debt / Equity", "debt_to_equity")]),
        ("Margins & Returns", [("Gross Margin", "gross_margin"), ("Operating Margin", "operating_margin"), ("ROE", "roe")]),
        ("Liquidity & Cash Flow", [("Current Ratio", "current_ratio"), ("Operating Cash Flow", "operating_cash_flow"), ("Free Cash Flow", "free_cash_flow")]),
    ]

    for title, metrics in groups:
        render_section_heading(title, "Market Board")
        columns = st.columns(3)
        for column, (label, key) in zip(columns, metrics):
            with column:
                render_metric_card(label, result.get(key))

    extra_col1, extra_col2 = st.columns(2)
    with extra_col1:
        st.markdown("**Net Margin**")
        render_metric_card("Net Margin", result.get("net_margin"))
    with extra_col2:
        st.markdown("**OCF / Net Income**")
        render_metric_card("OCF / Net Income", result.get("ocf_to_net_income"))

    health = str(result.get("overall_financial_health", "unknown")).upper()
    trend = str(result.get("trend_classification", "stable")).upper()
    health_color = {"POSITIVE": "green", "NEGATIVE": "red", "MIXED": "orange"}.get(health, "gray")
    render_section_heading("Desk Readout", "Terminal Summary")
    status_col1, status_col2 = st.columns(2)
    with status_col1:
        st.markdown(f"**Overall Health:** :{health_color}[{health}]")
    with status_col2:
        st.markdown(f"**Trend:** {trend}")

    accrual = result.get("accrual_quality", {})
    if isinstance(accrual, dict):
        assessment = str(accrual.get("assessment", "unknown")).upper()
        note = accrual.get("note", "")
        st.info(f"Accrual quality: {assessment}. {note}")

    if result.get("notes"):
        st.caption(result["notes"])

    display_sources(result.get("sources", []), label="Quant Sources")


def display_qual(result: Dict[str, Any]) -> None:
    """Render the qualitative analysis view."""
    if "error" in result:
        st.error(result["error"])
        if result.get("raw_response"):
            with st.expander("Raw qual response"):
                st.text(result["raw_response"])
        return

    render_section_heading("Narrative Signals", "Management Readthrough")

    overall = str(result.get("overall_sentiment", "UNKNOWN")).upper()
    confidence = float(result.get("confidence_score", 0) or 0)
    color = {"POSITIVE": "green", "NEGATIVE": "red", "MIXED": "orange"}.get(overall, "gray")

    col_sent, col_conf, col_consistency = st.columns([2, 1, 1])
    with col_sent:
        st.markdown(f"**Sentiment:** :{color}[{overall}]")
    with col_conf:
        st.markdown(f"**Confidence:** {confidence:.0%}")
    with col_consistency:
        st.markdown(f"**Consistency:** {result.get('consistency_with_numbers', 'UNKNOWN')}")

    if result.get("corporate_speak_detected"):
        st.warning("Corporate speak patterns detected in narrative sections.")

    ceo_col, risk_col = st.columns(2)
    with ceo_col:
        render_section_heading("CEO / Management Message", "Tone Check")
        ceo = result.get("ceo_message", {})
        if isinstance(ceo, dict):
            st.markdown(f"Tone: **{ceo.get('tone', 'unknown').capitalize()}**")
            if ceo.get("disconnect_detected"):
                st.error("Management tone appears disconnected from the underlying performance.")
            for claim in ceo.get("key_claims", [])[:3]:
                st.markdown(f"- {claim}")
            if ceo.get("hidden_negatives"):
                with st.expander("Hidden negatives"):
                    for item in ceo["hidden_negatives"]:
                        st.markdown(f"- {item}")
            display_sources(ceo.get("source_quotes", []), label="CEO Quotes")

    with risk_col:
        render_section_heading("Risk Assessment", "Stress Factors")
        risks = result.get("risk_factors", {})
        if isinstance(risks, dict):
            severity = str(risks.get("severity", "unknown")).upper()
            sev_color = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}.get(severity, "gray")
            st.markdown(f"Severity: :{sev_color}[{severity}]")
            st.markdown(f"Management response: **{risks.get('management_response', 'unknown')}**")
            st.markdown(f"Mitigation quality: **{risks.get('mitigation_quality', 'unknown')}**")
            for risk in risks.get("key_risks", [])[:4]:
                st.markdown(f"- {risk}")
            if risks.get("red_flags"):
                with st.expander("Red flags"):
                    for flag in risks["red_flags"]:
                        st.markdown(f"- {flag}")
            display_sources(risks.get("source_quotes", []), label="Risk Quotes")

    thai_patterns = result.get("thai_patterns_detected", [])
    if thai_patterns:
        with st.expander("Thai Corporate-Speak Patterns"):
            for pattern in thai_patterns:
                st.markdown(
                    f"- `{pattern.get('pattern', '')}` on p.{pattern.get('page', 'unknown')}: "
                    f"{pattern.get('interpretation', '')}"
                )
                if pattern.get("quote"):
                    st.caption(pattern["quote"])

    kw = result.get("keyword_validation", {})
    if kw:
        with st.expander("Keyword Validation"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Positive", kw.get("positive_keywords_found", 0))
            with c2:
                st.metric("Negative", kw.get("negative_keywords_found", 0))
            with c3:
                st.metric("Ratio", f"{kw.get('sentiment_ratio', 0.5):.0%}")

    if result.get("analyst_concerns"):
        st.markdown("**Analyst Concerns**")
        for concern in result["analyst_concerns"]:
            st.markdown(f"- {concern}")

    if result.get("reasoning"):
        st.caption(result["reasoning"])

    display_sources(result.get("source_quotes", []), label="Qual Sources")


def display_verdict(result: Dict[str, Any]) -> None:
    """Render the final synthesized verdict."""
    if "error" in result:
        st.error(result["error"])
        return

    render_section_heading("Terminal Verdict", "Decision Engine")
    signal = str(result.get("final_signal", "UNKNOWN")).upper()
    confidence = str(result.get("confidence", "unknown")).upper()
    trend = str(result.get("trend_classification", "stable")).upper()

    css_class = {
        "POSITIVE": "verdict-positive",
        "NEGATIVE": "verdict-negative",
        "MIXED": "verdict-mixed",
    }.get(signal, "")

    render_html_block(
        f"""
        <div class="verdict-box {css_class}">
            <h1>{signal}</h1>
            <p>Confidence: {confidence} · Trend: {trend}</p>
        </div>
        """
    )

    if result.get("summary"):
        st.markdown(f"> {result['summary']}")

    findings = result.get("key_findings", {})
    if isinstance(findings, dict):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Positives**")
            for item in findings.get("positives", []) or ["-"]:
                st.markdown(f"- {item}")
        with col2:
            st.markdown("**Negatives**")
            for item in findings.get("negatives", []) or ["-"]:
                st.markdown(f"- {item}")
        with col3:
            st.markdown("**Watch Items**")
            for item in findings.get("watch_items", []) or ["-"]:
                st.markdown(f"- {item}")

    consistency = result.get("consistency_check", {})
    if isinstance(consistency, dict):
        if consistency.get("is_aligned"):
            st.success("Numbers and narrative are broadly aligned.")
        else:
            st.warning(consistency.get("discrepancy_notes", "A material discrepancy was flagged."))

    accrual = result.get("accrual_quality_check", {})
    if isinstance(accrual, dict):
        st.info(
            f"Accrual quality: {str(accrual.get('status', 'unknown')).upper()} · "
            f"{accrual.get('note', '')}"
        )

    if result.get("recommendation"):
        with st.expander("Full Recommendation"):
            st.write(result["recommendation"])


def queue_chat_question(question: str) -> None:
    """Store a follow-up question for the next rerun."""
    st.session_state.pending_chat_question = question


def process_chat_question(question: str) -> None:
    """Run the chat agent for one user turn."""
    answer = get_chat_agent().ask(question, st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "user", "content": question})
    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer["answer"],
            "sources": answer.get("sources", []),
            "suggested_followups": answer.get("suggested_followups", []),
        }
    )

    if answer.get("suggested_followups"):
        st.session_state.chat_suggestions = answer["suggested_followups"]


def render_chat_tab() -> None:
    """Render the interactive report Q&A tab."""
    render_section_heading("Ask The Report", "Interactive Console")
    st.caption("Grounded Q&A over the indexed filing with citation-aware responses.")

    suggestions = st.session_state.chat_suggestions or ChatAgent.suggest_followups(
        quant_result=st.session_state.quant_result,
        qual_result=st.session_state.qual_result,
    )

    if suggestions:
        st.caption("Suggested questions")
        suggestion_columns = st.columns(2)
        for index, suggestion in enumerate(suggestions[:4]):
            with suggestion_columns[index % 2]:
                if st.button(suggestion, key=f"suggested-question-{index}", use_container_width=True):
                    queue_chat_question(suggestion)
                    st.rerun()

    pending_question = st.session_state.pending_chat_question
    if pending_question:
        st.session_state.pending_chat_question = None
        with st.spinner("Searching the report..."):
            process_chat_question(pending_question)
        st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                sources = message.get("sources", [])
                if sources:
                    display_sources(sources, label="Supporting Sources")

    question = st.chat_input("Ask the report...")
    if question:
        with st.spinner("Searching the report..."):
            process_chat_question(question)
        st.rerun()


def main() -> None:
    """Run the Streamlit app."""
    init_session()
    existing_vs, db_meta = check_existing_db()
    report_label = get_report_label()
    if report_label == "Indexed Report" and db_meta and db_meta.get("source") not in {None, "Unknown"}:
        report_label = Path(str(db_meta["source"])).name
    investment_memo = ""
    if st.session_state.analysis_result:
        investment_memo = build_investment_memo(
            st.session_state.quant_result,
            st.session_state.qual_result,
            st.session_state.analysis_result,
            report_label=report_label,
        )

    runtime_model = TURBOQUANT_MODEL if LLM_PROVIDER.lower() == "turboquant" else GEMINI_MODEL
    render_terminal_header(report_label, runtime_model, db_meta)

    with st.sidebar:
        render_html_block('<div class="section-header">Database</div>')

        if existing_vs and db_meta:
            source_name = Path(db_meta["source"]).name if db_meta["source"] != "Unknown" else "Unknown"
            index_compatible = db_meta.get("index_compatible", True)
            status_label = "Ready" if index_compatible else "Re-index required"
            status_class = "" if index_compatible else " empty"
            embedding_label = (
                f"{db_meta.get('embedding_provider', 'unknown')}"
                f" / {db_meta.get('embedding_model', 'unknown')}"
            )

            render_html_block(
                f"""
                <div class="db-card">
                    <div class="db-card-header">
                        <div class="status-dot{status_class}"></div>
                        <span>{status_label}</span>
                    </div>
                    <div class="db-card-content">
                        <div class="label">Financial</div>
                        <div class="value">{db_meta['financial_docs']} docs</div>
                        <div class="label">Narrative</div>
                        <div class="value">{db_meta['narrative_docs']} docs</div>
                    </div>
                    <div class="db-card-source">Source: {source_name}<br>Embeddings: {embedding_label}</div>
                </div>
                """
            )

            if not index_compatible and db_meta.get("index_message"):
                st.warning(db_meta["index_message"])

            col1, col2 = st.columns(2)
            with col1:
                if st.button(
                    "Load",
                    type="primary",
                    use_container_width=True,
                    disabled=not index_compatible,
                ):
                    with st.spinner("Loading vector index..."):
                        vs = FinancialVectorStore()
                        set_vector_store(vs)
                        st.session_state.report_loaded = True
                        st.session_state.vector_store = vs
                        reset_analysis_state()
                        reset_chat_state()
                    st.rerun()
            with col2:
                if st.button("Clear", type="secondary", use_container_width=True):
                    existing_vs.clear_all()
                    st.session_state.report_loaded = False
                    st.session_state.vector_store = None
                    reset_analysis_state()
                    reset_chat_state()
                    st.rerun()
        else:
            render_html_block(
                """
                <div class="db-empty">
                    <div class="db-empty-icon">📄</div>
                    <div class="db-empty-text">No data indexed<br>Upload a report to begin</div>
                </div>
                """
            )

        render_html_block('<div class="section-header">Upload Report</div>')
        uploaded = st.file_uploader("PDF Report", type=["pdf"], label_visibility="collapsed")

        if uploaded:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            st.caption(uploaded.name)

            if st.button("Index Document", type="primary", use_container_width=True):
                with st.spinner(
                    "Processing report with "
                    f"{EMBEDDING_PROVIDER}/{EMBEDDING_MODEL} embeddings and rebuilding the index..."
                ):
                    try:
                        loader = SmartPDFLoader(tmp_path)
                        fin_docs, nar_docs = loader.load_and_split()

                        for doc in fin_docs + nar_docs:
                            doc.metadata["source"] = uploaded.name
                            doc.metadata["filename"] = uploaded.name

                        vs = FinancialVectorStore()
                        vs.clear_all()
                        vs.add_financial_documents(fin_docs)
                        vs.add_narrative_documents(nar_docs)

                        set_vector_store(vs)
                        st.session_state.report_loaded = True
                        st.session_state.vector_store = vs
                        reset_analysis_state()
                        reset_chat_state()

                        st.success(f"Indexed {len(fin_docs) + len(nar_docs)} chunks.")
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        render_html_block('<div class="section-header">Analysis</div>')
        if st.session_state.report_loaded:
            if st.button("Run Analysis", type="primary", use_container_width=True):
                with st.spinner(f"Running quant, qual, and judge agents with {LLM_PROVIDER}..."):
                    try:
                        st.session_state.quant_result = get_quant_agent().analyze()
                        st.session_state.qual_result = get_qual_agent().analyze()
                        st.session_state.analysis_result = get_judge_agent().analyze(
                            st.session_state.quant_result,
                            st.session_state.qual_result,
                        )
                        st.session_state.chat_suggestions = ChatAgent.suggest_followups(
                            quant_result=st.session_state.quant_result,
                            qual_result=st.session_state.qual_result,
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
        else:
            st.button("Run Analysis", disabled=True, use_container_width=True)
            st.caption("Load or index a report first.")

        if st.session_state.analysis_result:
            render_html_block('<div class="section-header">Export</div>')
            export_payload = {
                "quant": st.session_state.quant_result,
                "qual": st.session_state.qual_result,
                "verdict": st.session_state.analysis_result,
                "investment_memo_markdown": investment_memo,
                "chat_history": st.session_state.chat_history,
            }
            export_col1, export_col2 = st.columns(2)
            with export_col1:
                st.download_button(
                    "Download JSON",
                    data=json.dumps(export_payload, indent=2, default=str),
                    file_name="analysis.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with export_col2:
                st.download_button(
                    "Download Memo",
                    data=investment_memo,
                    file_name="investment_memo.md",
                    mime="text/markdown",
                    use_container_width=True,
                )

    if st.session_state.analysis_result:
        display_verdict(st.session_state.analysis_result)
        st.markdown("---")

    if st.session_state.report_loaded:
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            ["Quantitative", "Qualitative", "Investment Memo", "Raw", "💬 Ask the Report"]
        )

        with tab1:
            if st.session_state.quant_result:
                display_quant(st.session_state.quant_result)
            else:
                st.info("Run analysis to populate quantitative metrics.")

        with tab2:
            if st.session_state.qual_result:
                display_qual(st.session_state.qual_result)
            else:
                st.info("Run analysis to populate narrative findings.")

        with tab3:
            if investment_memo:
                display_investment_memo(investment_memo, report_label)
            else:
                st.info("Run analysis to generate the investment memo.")

        with tab4:
            if st.session_state.quant_result or st.session_state.qual_result or st.session_state.analysis_result:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Quant Output**")
                    st.json(st.session_state.quant_result)
                with col2:
                    st.markdown("**Qual Output**")
                    st.json(st.session_state.qual_result)
                st.markdown("**Judge Output**")
                st.json(st.session_state.analysis_result)
                if st.session_state.chat_history:
                    st.markdown("**Chat History**")
                    st.json(st.session_state.chat_history)
            else:
                st.info("Analysis and chat output will appear here.")

        with tab5:
            render_chat_tab()

    else:
        render_html_block(
            """
            <div class="terminal-hero terminal-hero-welcome">
                <div class="terminal-hero-kicker">Workflow</div>
                <h2 class="terminal-hero-title">Index. Analyze. Interrogate.</h2>
                <div class="terminal-hero-sub">
                    Upload a Thai 56-1 One Report, build the hybrid retrieval index, run the quant / qual / judge stack, then export an investment memo or interrogate the filing in chat.
                </div>
                <div class="ticker-grid" style="margin-top:0.9rem;">
                    <div class="ticker-card">
                        <div class="ticker-label">Quant</div>
                        <div class="ticker-value tone-positive">Financials</div>
                        <div class="ticker-sub">Margins, leverage, accrual quality</div>
                    </div>
                    <div class="ticker-card">
                        <div class="ticker-label">Qual</div>
                        <div class="ticker-value tone-mixed">Narrative</div>
                        <div class="ticker-sub">Tone, risk, corporate-speak patterns</div>
                    </div>
                    <div class="ticker-card">
                        <div class="ticker-label">Judge</div>
                        <div class="ticker-value tone-neutral">Verdict</div>
                        <div class="ticker-sub">Consistency and final signal</div>
                    </div>
                    <div class="ticker-card">
                        <div class="ticker-label">Memo</div>
                        <div class="ticker-value tone-neutral">Download</div>
                        <div class="ticker-sub">Markdown memo plus JSON export</div>
                    </div>
                    <div class="ticker-card">
                        <div class="ticker-label">Chat</div>
                        <div class="ticker-value tone-neutral">Console</div>
                        <div class="ticker-sub">Grounded Q&amp;A with page citations</div>
                    </div>
                </div>
            </div>
            """
        )


if __name__ == "__main__":
    main()
