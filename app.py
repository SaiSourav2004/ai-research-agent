# =============================================================================
# AI Research Assistant Agent — Streamlit Web Interface
# Renders live agent execution steps, observability KPIs, citation verification,
# and downloadable Markdown research reports.
# =============================================================================

# Standard library import for timestamped report filenames
from datetime import datetime

# Streamlit framework for the interactive web application
import streamlit as st

# Core research orchestrator from agent.py
from agent import run_research_agent

# Configure page metadata and wide viewport layout
st.set_page_config(
    page_title="AI Research Assistant Agent",
    page_icon=":material/travel_explore:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for metric cards, architecture badges, and readable report spacing
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        [data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 12px;
            padding: 14px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: #94A3B8;
            font-size: 0.85rem;
        }
        .hero-badge {
            display: inline-block;
            background-color: #1E293B;
            color: #A5B4FC;
            border: 1px solid #312E81;
            border-radius: 999px;
            padding: 3px 12px;
            font-size: 0.78rem;
            font-weight: 500;
            margin-right: 6px;
            margin-bottom: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Initialize session state keys so results persist across widget interactions
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_query", "")
st.session_state.setdefault("query_input", "")

# =============================================================================
# Sidebar: Controls, Preset Topics & System Architecture Summary
# =============================================================================
with st.sidebar:
    st.markdown("### Research Controls")

    # Controls the maximum number of Observe-Act-Decide cycles
    max_steps = st.slider(
        "Max research steps",
        min_value=2,
        max_value=8,
        value=5,
        help="Upper bound on Decide -> Act -> Observe iterations before synthesizing the report.",
    )

    st.divider()
    st.markdown("### Sample Research Topics")

    # Preset benchmark prompts for one-click demonstrations
    samples = [
        (
            "GraphRAG vs Vector RAG",
            "Compare GraphRAG vs traditional Vector RAG in production: benchmarks, costs, and when to use each.",
        ),
        (
            "MCP vs REST APIs",
            "Evaluate Model Context Protocol (MCP) vs traditional REST APIs for enterprise AI agents in 2026.",
        ),
        (
            "LLM Inference Engines",
            "Compare vLLM, SGLang, and TensorRT-LLM for serving open-weight LLMs: throughput, latency, and hardware trade-offs.",
        ),
    ]
    for idx, (label, prompt) in enumerate(samples):
        if st.button(label, key=f"sample_{idx}", width="stretch"):
            st.session_state["query_input"] = prompt

    st.divider()
    st.markdown("### Architecture")
    st.caption(
        "**Loop:** Pure Python Observe-Act-Decide  \n"
        "**Model:** Google Gemini (`google-genai`) + 503/429 fallback  \n"
        "**Tools:** Parallel Tavily Search & BeautifulSoup  \n"
        "**Guardrails:** URL deduplication & citation verification"
    )

# =============================================================================
# Main Header & Research Input Form
# =============================================================================
st.title("AI Research Assistant Agent")
st.markdown(
    """
    <div>
        <span class="hero-badge">Pure Python Agent Loop</span>
        <span class="hero-badge">Parallel Tool Execution</span>
        <span class="hero-badge">Citation Verification</span>
        <span class="hero-badge">Token & Latency Telemetry</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Decomposes complex topics into sub-questions, executes concurrent live web searches and "
    "deep page reads, cross-checks conflicting claims, and produces verified Markdown reports."
)

# Input form grouping the prompt area and submit button
with st.form("research_form", border=True):
    user_query = st.text_area(
        "Research question",
        key="query_input",
        placeholder="Ask a technical, architectural, or market comparison question...",
        height=96,
    )
    action_col, hint_col = st.columns([1, 2.5], vertical_alignment="center")
    with action_col:
        submitted = st.form_submit_button(
            "Start research",
            type="primary",
            icon=":material/search:",
            width="stretch",
        )
    with hint_col:
        st.caption("Tip: Pick a sample prompt from the sidebar or enter your own multi-part topic.")

# =============================================================================
# Agent Execution & Live Step Streaming
# =============================================================================
if submitted:
    cleaned_query = user_query.strip()
    if not cleaned_query:
        st.warning("Please enter a research topic before starting.")
    else:
        with st.status("Running autonomous research...", expanded=True) as status:
            try:
                # Callback invoked on the main thread to stream live progress into Streamlit
                def stream_step_to_ui(message: str):
                    st.write(message)

                result = run_research_agent(
                    user_query=cleaned_query,
                    max_steps=max_steps,
                    on_step=stream_step_to_ui,
                )

                # Save results in session state to preserve output across reruns
                st.session_state["last_result"] = result
                st.session_state["last_query"] = cleaned_query

                metrics = result.get("metrics", {})
                citations = result.get("citations", {})
                status.update(
                    label=(
                        f"Completed in {metrics.get('latency_seconds', 0.0):.1f}s • "
                        f"{metrics.get('total_tokens', 0):,} tokens • "
                        f"{citations.get('verified_count', 0)}/{citations.get('total_cited', 0)} citations verified"
                    ),
                    state="complete",
                    expanded=False,
                )
            except Exception as e:
                status.update(label="Research failed", state="error", expanded=True)
                st.error(f"An error occurred during research: {e}")

# =============================================================================
# Results Dashboard: Telemetry Bar, Report, Execution Trace & Sources
# =============================================================================
if st.session_state["last_result"]:
    result = st.session_state["last_result"]
    steps_log = result.get("steps_log", [])
    visited_urls = result.get("visited_urls", [])
    report_md = result.get("report", "")
    metrics = result.get("metrics", {})
    citations = result.get("citations", {})

    # Telemetry KPI bar summarizing execution efficiency and grounding quality
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric("Tool calls", len(steps_log))
    with k2:
        st.metric("Deep-read URLs", len(visited_urls))
    with k3:
        st.metric(
            "Citations verified",
            f"{citations.get('verified_count', 0)} / {citations.get('total_cited', 0)}",
            help="Count of report URLs deterministically matched against gathered tool outputs.",
        )
    with k4:
        st.metric(
            "Total tokens",
            f"{metrics.get('total_tokens', 0):,}",
            help=(
                f"Input: {metrics.get('input_tokens', 0):,} | "
                f"Output: {metrics.get('output_tokens', 0):,}"
            ),
        )
    with k5:
        st.metric("Runtime", f"{metrics.get('latency_seconds', 0.0):.1f}s")

    st.write("")

    # Tabbed presentation separating the final report from execution internals
    tab_report, tab_trace, tab_sources = st.tabs(
        ["Final report", "Execution trace", "Verified sources"]
    )

    with tab_report:
        header_col, download_col = st.columns([3, 1], vertical_alignment="center")
        with header_col:
            st.caption(f"**Topic:** {st.session_state['last_query']}")
        with download_col:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M")
            st.download_button(
                label="Download .md",
                data=report_md,
                file_name=f"research_report_{timestamp}.md",
                mime="text/markdown",
                icon=":material/download:",
                on_click="ignore",
                width="stretch",
            )

        with st.container(border=True):
            st.markdown(report_md)

    with tab_trace:
        if steps_log:
            for idx, entry in enumerate(steps_log, start=1):
                with st.container(border=True):
                    top_left, top_right = st.columns([3, 1])
                    with top_left:
                        st.markdown(f"**#{idx} • Step {entry['step']} — `{entry['tool']}`**")
                    with top_right:
                        st.caption(
                            f"`{entry['chars_returned']:,}` chars • `{entry.get('duration_seconds', 0.0):.2f}s`"
                        )
                    st.code(str(entry["args"]), language="python")
        else:
            st.info("No external tool calls were required for this query.")

    with tab_sources:
        verified_urls = citations.get("verified_urls", [])
        unverified_urls = citations.get("unverified_urls", [])

        st.markdown("#### Verified Cited URLs")
        if verified_urls:
            for url in verified_urls:
                st.markdown(f"- :material/check_circle: [{url}]({url})")
        else:
            st.info("No Markdown links were cited in this report.")

        if unverified_urls:
            st.markdown("#### Unverified URLs (Not Seen in Tool Outputs)")
            for url in unverified_urls:
                st.markdown(f"- :material/warning: [{url}]({url})")

        st.divider()
        st.markdown("#### Deep-Read Webpages")
        if visited_urls:
            for url in visited_urls:
                st.markdown(f"- :material/article: [{url}]({url})")
        else:
            st.info("No full webpages were deep-read during this run.")