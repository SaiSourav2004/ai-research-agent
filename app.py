# Standard library import for generating clean timestamps on downloaded report filenames
from datetime import datetime

# Streamlit framework for building the interactive web interface
import streamlit as st

# Import our core research orchestrator from agent.py
from agent import run_research_agent

# 1. Configure page title, icon, and wide layout (must be the first Streamlit command)
st.set_page_config(
    page_title="AI Research Assistant Agent",
    page_icon=":material/travel_explore:",
    layout="wide",
)

# 2. Initialize Session State keys in one place so results persist across widget interactions
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("last_query", "")
st.session_state.setdefault("query_input", "")

# 3. Sidebar: agent controls, quick sample prompts, and system overview
with st.sidebar:
    st.header("Research settings")

    # Control the Observe-Act-Decide loop budget
    max_steps = st.slider(
        "Max research steps",
        min_value=2,
        max_value=8,
        value=5,
        help="Maximum number of Decide -> Act -> Observe cycles before forcing report synthesis.",
    )

    st.divider()
    st.subheader("Sample research topics")

    # One-click sample prompts for quick testing and demos
    samples = [
        "Compare GraphRAG vs traditional Vector RAG in production: benchmarks, costs, and when to use each.",
        "Evaluate Model Context Protocol (MCP) vs traditional REST APIs for enterprise AI agents in 2026.",
        "Compare vLLM, SGLang, and TensorRT-LLM for serving open-weight LLMs: throughput, latency, and hardware trade-offs.",
    ]
    for idx, sample in enumerate(samples):
        if st.button(f"Load sample {idx + 1}", key=f"sample_{idx}", width="stretch"):
            st.session_state["query_input"] = sample

    st.divider()
    st.caption(
        "Architecture: Pure Python Observe-Act-Decide loop • Google Gemini native Function Calling • "
        "Tavily Search • BeautifulSoup • Automatic 503/429 model fallback."
    )

# 4. Main Header
st.title("AI Research Assistant Agent")
st.caption(
    "Autonomous multi-step web research agent that plans sub-questions, cross-checks live sources, "
    "and generates cited Markdown reports."
)

# 5. Input Form: batches the text box and submit button so typing doesn't trigger reruns
with st.form("research_form"):
    user_query = st.text_area(
        "Research topic",
        key="query_input",
        placeholder="Enter a technical, market, or comparative research question...",
        height=100,
    )
    submitted = st.form_submit_button(
        "Start research",
        type="primary",
        icon=":material/search:",
    )

# 6. Execution Block: runs the agent and streams live updates into st.status
if submitted:
    cleaned_query = user_query.strip()
    if not cleaned_query:
        st.warning("Please enter a research topic before starting.")
    else:
        with st.status("Running autonomous research...", expanded=True) as status:
            try:
                # Callback passed into agent.py so every tool call appears live in the UI
                def stream_step_to_ui(message: str):
                    st.write(message)

                result = run_research_agent(
                    user_query=cleaned_query,
                    max_steps=max_steps,
                    on_step=stream_step_to_ui,
                )

                # Save results to Session State so they survive reruns
                st.session_state["last_result"] = result
                st.session_state["last_query"] = cleaned_query

                status.update(
                    label="Research complete!",
                    state="complete",
                    expanded=False,
                )
            except Exception as e:
                status.update(label="Research failed", state="error", expanded=True)
                st.error(f"An error occurred during research: {e}")

# 7. Results Display: renders metrics, download button, report, execution trace, and sources
if st.session_state["last_result"]:
    result = st.session_state["last_result"]
    steps_log = result.get("steps_log", [])
    visited_urls = result.get("visited_urls", [])
    report_md = result.get("report", "")

    # Top KPI summary bar
    col1, col2, col3, col4 = st.columns([1, 1, 1, 1.5])
    with col1:
        st.metric("Total tool calls", len(steps_log))
    with col2:
        st.metric("Deep-read URLs", len(visited_urls))
    with col3:
        unique_steps = len({item["step"] for item in steps_log})
        st.metric("Agent steps", unique_steps)
    with col4:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        st.download_button(
            label="Download Markdown report",
            data=report_md,
            file_name=f"research_report_{timestamp}.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
            width="stretch",
        )

    # Tabbed view separating the clean final report from the behind-the-scenes agent trace
    tab_report, tab_trace, tab_sources = st.tabs(
        ["Final report", "Execution trace", "Deep-read sources"]
    )

    with tab_report:
        st.markdown(report_md)

    with tab_trace:
        if steps_log:
            for idx, entry in enumerate(steps_log, start=1):
                st.markdown(
                    f"**#{idx} (Step {entry['step']}) — `{entry['tool']}`**  \n"
                    f"Args: `{entry['args']}`  \n"
                    f"Returned: `{entry['chars_returned']:,}` characters"
                )
        else:
            st.info("No external tool calls were required for this query.")

    with tab_sources:
        if visited_urls:
            for url in visited_urls:
                st.markdown(f"- [{url}]({url})")
        else:
            st.info("No full webpages were deep-read (report synthesized from search snippets).")