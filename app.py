import os
import sys
from pathlib import Path

# Ensure repo root is on sys.path
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from config import (
    APP_LOG_FILE, LLM_LOG_FILE, APP_LOG_MAX_BYTES, LLM_LOG_MAX_BYTES, LOG_BACKUP_COUNT,
    RAG_INDICES_DIR, VALID_DOMAINS,
)
from logging_config.setup import configure_logging, get_logger

# Initialize logging immediately
configure_logging(APP_LOG_FILE, LLM_LOG_FILE, APP_LOG_MAX_BYTES, LLM_LOG_MAX_BYTES, LOG_BACKUP_COUNT)
logger = get_logger("app")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Velocity — Multi-Domain AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.thinking-box { background:#f0f2f6; border-left:4px solid #4a90d9; padding:0.75rem 1rem; border-radius:4px; font-size:0.85em; }
.domain-badge { display:inline-block; background:#e8f4fd; border:1px solid #b3d9f7; border-radius:12px; padding:2px 10px; font-size:0.8em; margin:2px; }
.step-done { color:#28a745; }
.step-running { color:#fd7e14; }
.step-failed { color:#dc3545; }
</style>
""", unsafe_allow_html=True)


# ── Startup: ensure RAG indices exist ─────────────────────────────────────────
@st.cache_resource(show_spinner="Building knowledge indices… (first run only)")
def _ensure_indices():
    from rag.loader import preload_all_indices
    from rag.indexer import build_all_indices

    any_missing = any(
        not (RAG_INDICES_DIR / domain / "index.faiss").exists()
        for domain in VALID_DOMAINS
    )
    if any_missing:
        logger.info("RAG indices missing — building now...")
        build_all_indices()
    preload_all_indices()
    logger.info("RAG indices ready.")
    return True


# ── Startup: compile LangGraph ────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing Velocity…")
def _get_graph():
    from supervisor.graph import build_graph
    return build_graph()


def _init_session():
    if "velocity_state" not in st.session_state:
        st.session_state.velocity_state = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "thinking_traces" not in st.session_state:
        st.session_state.thinking_traces = []


def _read_log_tail(path: str, n: int = 80) -> str:
    try:
        p = Path(path)
        if not p.exists():
            return "(No log file yet)"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception as e:
        return f"(Could not read log: {e})"


def _render_sidebar():
    st.sidebar.title("⚡ Velocity")
    st.sidebar.caption("Multi-Domain Intelligence System")
    st.sidebar.divider()

    if st.sidebar.button("🗑️ New Conversation"):
        st.session_state.velocity_state = None
        st.session_state.chat_history = []
        st.session_state.thinking_traces = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("📋 System Logs")

    log_level = st.sidebar.selectbox(
        "Filter level", ["ALL", "INFO", "WARNING", "ERROR"], index=0
    )
    refresh = st.sidebar.button("🔄 Refresh Logs")

    log_content = _read_log_tail(APP_LOG_FILE)
    if log_level != "ALL":
        filtered = [l for l in log_content.splitlines() if log_level in l or not l.strip()]
        log_content = "\n".join(filtered[-60:])

    st.sidebar.text_area("velocity.log", value=log_content, height=250, disabled=True, key="log_main")

    with st.sidebar.expander("🤖 LLM Calls Log"):
        llm_content = _read_log_tail(LLM_LOG_FILE, n=30)
        st.text_area("llm_calls.log", value=llm_content, height=200, disabled=True, key="log_llm")

    st.sidebar.divider()
    st.sidebar.subheader("🏷️ Domains")
    for d in VALID_DOMAINS:
        icons = {"health": "🏥", "finance": "💰", "sports": "⚽", "videogames": "🎮"}
        st.sidebar.markdown(f"{icons.get(d, '🔵')} **{d.title()}**")


def _render_thinking_trace(trace: list, message_idx: int):
    if not trace:
        return
    with st.expander(f"🧠 Supervisor Thinking (message {message_idx + 1})", expanded=False):
        for i, step in enumerate(trace, 1):
            st.markdown(f"**{i}.** {step}")


def _process_message(user_input: str) -> None:
    from supervisor.graph import get_initial_state, continue_state, run_graph

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    logger.info(f"User message: {user_input[:80]}")

    with st.spinner("Velocity is thinking..."):
        if st.session_state.velocity_state is None:
            state = get_initial_state(user_input)
        else:
            state = continue_state(st.session_state.velocity_state, user_input)

        result_state = run_graph(state)
        st.session_state.velocity_state = result_state

    # Extract AI response from messages
    ai_messages = [
        m for m in result_state.get("messages", [])
        if isinstance(m, AIMessage)
    ]
    if ai_messages:
        response_text = ai_messages[-1].content
    else:
        response_text = result_state.get("final_answer", "I could not generate a response.")

    trace = result_state.get("thinking_trace", [])
    st.session_state.chat_history.append({"role": "assistant", "content": response_text})
    st.session_state.thinking_traces.append(trace)

    logger.info(f"Response generated: {response_text[:80]}")


def main():
    _init_session()
    _render_sidebar()

    # Run startup (cached)
    try:
        _ensure_indices()
        _get_graph()
    except Exception as e:
        st.error(f"Startup error: {e}. Check your ANTHROPIC_API_KEY and dependencies.")
        logger.error(f"Startup error: {e}", exc_info=True)
        return

    # ── Header ─────────────────────────────────────────────────────────────────
    col1, col2 = st.columns([8, 2])
    with col1:
        st.title("⚡ Velocity")
        st.caption("Ask about Health · Finance · Sports · Video Games")
    with col2:
        st.markdown("")

    st.divider()

    # ── Chat history ───────────────────────────────────────────────────────────
    assistant_message_count = 0
    for i, message in enumerate(st.session_state.chat_history):
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(message["content"])
                # Show thinking trace for each assistant message
                trace_idx = assistant_message_count
                if trace_idx < len(st.session_state.thinking_traces):
                    _render_thinking_trace(
                        st.session_state.thinking_traces[trace_idx], trace_idx
                    )
            assistant_message_count += 1

    # ── Chat input ─────────────────────────────────────────────────────────────
    placeholder_text = (
        "Ask anything — e.g., 'What is the average BMI of diabetic patients?' "
        "or 'Show my spending by category for ACC-101'"
    )
    if user_input := st.chat_input(placeholder_text):
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                _process_message(user_input)
            # Show the latest response
            if st.session_state.chat_history:
                latest = st.session_state.chat_history[-1]
                if latest["role"] == "assistant":
                    st.markdown(latest["content"])
                    latest_trace = st.session_state.thinking_traces[-1] if st.session_state.thinking_traces else []
                    _render_thinking_trace(latest_trace, len(st.session_state.thinking_traces) - 1)

        st.rerun()


if __name__ == "__main__":
    main()
