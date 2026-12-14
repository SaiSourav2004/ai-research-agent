# AI Research Assistant Agent

An autonomous AI Research Assistant Agent built in Python using the official Google Gemini SDK (`google-genai`), native Function Calling, Tavily Search, BeautifulSoup, and Streamlit. Given a complex research question, the agent decomposes the topic into sub-questions, searches the live web, deep-reads high-value pages, cross-checks conflicting claims, and generates a cited Markdown report.

---

## Key Features

- **4-Phase Autonomous Research Workflow:** Plans targeted sub-questions, gathers multi-source search snippets, extracts full-page evidence from authoritative URLs, and synthesizes structured comparisons with inline citations and a `References` section.
- **Explicit Observe-Act-Decide Loop:** Disables automatic function calling (`AutomaticFunctionCallingConfig(disable=True)`) to maintain deterministic control over conversation state, parallel tool calls, and token budgets.
- **Resilient Multi-Model Fallback:** Automatically rotates across `gemini-4-hydrogen`, `gemini-3.8-flash`, and `gemini-3.5-flash-lite` when encountering temporary `503` overload or `429` rate-limit responses.
- **Deterministic Guardrails:**
  - **Normalized URL Deduplication:** Tracks visited URLs in Python (`visited_urls`) to block redundant webpage scrapes.
  - **Tool-Free Synthesis Fallback:** Switches to a tool-free `GenerateContentConfig` if `max_steps` is reached, ensuring the model produces a complete text report rather than requesting additional tool calls.
  - **Fault-Tolerant Tool Execution:** Catches HTTP errors, timeouts, and invalid arguments inside tools and returns structured error strings as observations so the agent can recover and query alternative sources.
- **Interactive Streamlit Interface:** Streams live agent steps in real time via a decoupled `on_step` callback, displays KPI metrics, exposes the full tool execution trace, and supports one-click `.md` report downloads.

---

## System Architecture

```text
+-----------------------------------------------------------------------+
|  1. Presentation Layer (app.py - Streamlit UI)                        |
|     - Topic input form, step budget slider & sample prompts           |
|     - Live step streaming via decoupled `on_step` callback            |
|     - Tabbed report viewer, execution trace & Markdown export         |
+-----------------------------------+-----------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  2. Orchestration Layer (agent.py - Observe-Act-Decide Loop)          |
|     - Stateful `messages` history & `max_steps` execution bound       |
|     - Parallel `function_calls` batching & `FunctionResponse` packing |
|     - Normalized URL deduplication & tool-free synthesis fallback     |
+-----------------------------------+-----------------------------------+
                                    |
                  +-----------------+-----------------+
                  v                                   v
+-----------------------------------+ +---------------------------------+
|  3. Reasoning Layer (Gemini SDK)  | |  4. Tool Layer (tools.py)       |
|     - `google-genai` client       | |     - `search_web`: Tavily API  |
|     - Native Function Calling     | |     - `read_webpage`: requests  |
|     - 503/429 model fallback      | |       + BeautifulSoup cleaner   |
+-----------------------------------+ +---------------------------------+
```

### Why Pure Python?

Rather than hiding orchestration behind high-level agent abstractions, the execution loop is implemented directly on top of the `google-genai` SDK. This keeps the codebase lightweight and gives explicit control over turn-order state management, HTML clutter stripping (`<script>`, `<style>`, `<nav>`, `<footer>`) with character caps for token efficiency, and deterministic fallback behavior when step limits are reached.

---

## Project Structure

```text
ai-research-agent/
├── app.py              # Streamlit web interface with live execution streaming & export
├── agent.py            # Observe-Act-Decide agent loop, model fallback & state guardrails
├── tools.py            # External tools: Tavily web search & BeautifulSoup text extractor
├── pyproject.toml      # Project configuration and dependencies
├── uv.lock             # Locked dependency graph for reproducible environments
└── requirements.txt    # Standard pip-compatible dependency list
```

---

## Quickstart

### 1. Prerequisites
- Python 3.11 or higher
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
Create a `.env` file in the project root and add your API keys:
```env
GEMINI_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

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

## Roadmap

- **Token & Cost Observability:** Aggregate `usage_metadata` token counts across steps to display per-run token and cost metrics in the UI.
- **Concurrent Tool Execution:** Run parallel `search_web` and `read_webpage` calls concurrently with `concurrent.futures.ThreadPoolExecutor` to reduce wall-clock research latency.
- **Automated Citation Verification & Evals:** Add an evaluation harness (`eval.py`) to verify cited URLs against gathered tool outputs and benchmark latency and grounding accuracy across test queries.

---

## Author

**Sai Sourav Panigrahi**  
- GitHub: [@SaiSourav2004](https://github.com/SaiSourav2004)  
- LinkedIn: [saisourav-panigrahi](https://www.linkedin.com/in/saisourav-panigrahi)  
- Medium: [@panigrahisaisourav](https://medium.com/@panigrahisaisourav)