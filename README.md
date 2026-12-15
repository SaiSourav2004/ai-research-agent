# AI Research Assistant Agent

**Live Demo:** [ai-research-agent-by-sai-sourav.streamlit.app](https://ai-research-agent-by-sai-sourav.streamlit.app/)

An autonomous, multi-step AI Research Assistant Agent built in **pure Python** using the official Google Gemini SDK (`google-genai`), native Function Calling, Tavily Search, BeautifulSoup, and Streamlit. Given a complex technical or comparative topic, the agent plans sub-questions, executes parallel web searches and multi-domain page reads, cross-checks conflicting claims, verifies citations deterministically, and generates a downloadable Markdown report.

---

## Key Features

- **4-Phase Autonomous Research Workflow:** Decomposes queries into sub-questions, runs parallel web searches, deep-reads 3–4 authoritative pages across distinct domains, and synthesizes structured comparisons with a dedicated section for conflicting claims, trade-offs, and evidence gaps.
- **Pure-Python Observe-Act-Decide Loop:** Disables automatic function calling (`AutomaticFunctionCallingConfig(disable=True)`) to retain explicit control over conversation state, parallel tool batching, and step budgets without relying on heavy agent frameworks.
- **Parallel Tool Execution:** Runs batched I/O-bound `search_web` and `read_webpage` calls concurrently using `concurrent.futures.ThreadPoolExecutor`, keeping URL deduplication thread-safe on the main thread while preserving observation order.
- **Deterministic Citation Verification:** Captures every URL returned by search and scraping tools (`known_urls`), parses all inline and reference Markdown links in the final report, and flags any unverified URLs directly in the UI.
- **Token & Latency Telemetry:** Tracks end-to-end wall-clock runtime (`time.perf_counter()`), per-tool execution latency, and aggregated input/output/total token consumption (`usage_metadata`) across every Gemini turn.
- **Production Reliability Guardrails:**
  - **Multi-Model Failover:** Automatically rotates across `gemini-4-hydrogen`, `gemini-3.8-flash`, and `gemini-3.5-flash-lite` on `503` overload or `429` rate-limit errors.
  - **Normalized URL Deduplication:** Tracks `visited_urls` to prevent redundant page scrapes.
  - **Tool-Free Synthesis Fallback:** Switches to a tool-free `GenerateContentConfig` when `max_steps` is reached so the agent always produces a complete final report.
  - **Fault-Tolerant Tool Execution:** Captures HTTP errors, timeouts, and bad arguments inside `execute_tool_safely` and feeds error observations back to the model so it can recover gracefully.
- **Themed Streamlit Dashboard:** Features a custom dark-slate UI (`.streamlit/config.toml`), real-time step streaming via a decoupled `on_step` callback, KPI telemetry cards, an inspectable execution trace, a verified-sources tab, and one-click `.md` export.

---

## System Architecture

```text
+---------------------------------------------------------------------------+
|  1. Presentation Layer (app.py + .streamlit/config.toml)                  |
|     - Dark-slate Streamlit dashboard, step slider & benchmark prompts     |
|     - Live step streaming via decoupled `on_step` callback                |
|     - Telemetry KPIs, tabbed report/trace/sources view & .md export       |
+-------------------------------------+-------------------------------------+
                                      |
                                      v
+---------------------------------------------------------------------------+
|  2. Orchestration Layer (agent.py - Observe-Act-Decide Loop)              |
|     - Stateful `messages` history & bounded `max_steps` execution         |
|     - ThreadPoolExecutor for concurrent I/O-bound tool execution          |
|     - Normalized URL deduplication & tool-free synthesis fallback         |
|     - Token/latency aggregation & deterministic URL citation checker      |
+-------------------------------------+-------------------------------------+
                                      |
                    +-----------------+-----------------+
                    v                                   v
+-----------------------------------+ +-------------------------------------+
|  3. Reasoning Layer (Gemini SDK)  | |  4. Tool Layer (tools.py)           |
|     - `google-genai` client       | |     - `search_web`: Tavily API      |
|     - Native Function Calling     | |     - `read_webpage`: requests +    |
|     - 503/429 multi-model failover| |       BeautifulSoup HTML cleaner    |
+-----------------------------------+ +-------------------------------------+
```

### Why Pure Python?

For a single-agent research workflow, writing the Observe-Act-Decide loop directly on top of `google-genai` eliminates unnecessary framework abstraction while giving complete control over parallel tool scheduling, `429`/`503` model failover, token/latency accounting, and deterministic citation verification—keeping the entire codebase lightweight, inspectable, and easy to maintain.

---

## Project Structure

```text
ai-research-agent/
├── .streamlit/
│   └── config.toml     # Custom dark-slate Streamlit UI theme
├── app.py              # Streamlit web interface, KPI dashboard & live trace viewer
├── agent.py            # Observe-Act-Decide loop, parallel tools, failover & verification
├── tools.py            # Tavily web search & BeautifulSoup webpage text extractor
├── pyproject.toml      # Application metadata and dependency specification (`uv`)
├── uv.lock             # Locked dependency graph for reproducible builds
├── requirements.txt    # Standard pip-compatible dependencies
└── README.md           # Project documentation
```

---

## Quickstart

### 1. Prerequisites
- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- API keys for **Google Gemini** (`GEMINI_API_KEY`) and **Tavily** (`TAVILY_API_KEY`)

### 2. Clone the Repository
```bash
git clone [https://github.com/SaiSourav2004/ai-research-agent.git](https://github.com/SaiSourav2004/ai-research-agent.git)
cd ai-research-agent
```

### 3. Install Dependencies
Using `uv`:
```bash
uv sync
```

Or using `pip`:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

*(For Streamlit Community Cloud deployments, add these two keys as root-level TOML strings under **Manage app → Settings → Secrets**.)*

### 5. Run the Application
Launch the Streamlit web interface:
```bash
uv run streamlit run app.py
```

Or run the agent directly from the command line:
```bash
uv run agent.py
```

---

## Future Scope

- **Offline Evaluation Harness (`eval.py`):** Automate multi-query benchmarking across fixed technical prompts to track P95 latency, token efficiency, and citation verification rates across prompt revisions.
- **Persistent Run History:** Store past research reports and telemetry snapshots locally (SQLite) for side-by-side comparison.

---

## Author

**Sai Sourav Panigrahi**  
- GitHub: [@SaiSourav2004](https://github.com/SaiSourav2004)  
- LinkedIn: [saisourav-panigrahi](https://www.linkedin.com/in/saisourav-panigrahi)  
- Medium: [@panigrahisaisourav](https://medium.com/@panigrahisaisourav)