# =============================================================================
# AI Research Assistant Agent — Core Orchestration Engine
# Implements a bounded Observe-Act-Decide loop with parallel tool execution,
# automatic 503/429 model failover, token/latency tracking, and citation checks.
# =============================================================================

# Standard library imports for concurrency, environment access, regex, and timing
import concurrent.futures
import os
import re
import time

# Load secret API keys from the local .env file
from dotenv import load_dotenv

# Official Google GenAI SDK imports for client, API exceptions, and message types
from google import genai
from google.genai import errors, types

# External tool functions implemented in tools.py
from tools import read_webpage, search_web

# Load environment variables from .env into os.environ
load_dotenv()

# Verify that GEMINI_API_KEY is available before initializing the API client
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY is missing. Please add it to your .env file.")

# Initialize the Gemini client (reads GEMINI_API_KEY automatically from the environment)
client = genai.Client()

# Ordered model list for primary reasoning and automatic failover on 503/429 errors
MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

# Registry mapping tool names exposed to Gemini to executable Python functions
TOOL_MAP = {
    "search_web": search_web,
    "read_webpage": read_webpage,
}

# Regular expressions for extracting raw URLs from tool outputs and Markdown links from reports
RAW_URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"'`]+")
MARKDOWN_LINK_PATTERN = re.compile(r"\[[^\]]+\]\((https?://[^)\s]+)\)")

# System instructions governing the agent's 4-phase research workflow,
# parallel multi-domain deep reading, and strict verbatim citation rules
SYSTEM_PROMPT = """
You are an autonomous AI Research Assistant Agent.
Follow this disciplined 4-phase research workflow:

Phase 1 - Plan: Decompose the user's topic into 2-3 focused sub-questions.
Phase 2 - Search: Run 2-3 targeted `search_web` queries in parallel to gather diverse sources.
Phase 3 - Deep Read: Call `read_webpage` in parallel on 3-4 authoritative URLs from DIFFERENT domains to extract concrete numbers, benchmarks, or technical details. Prioritize official documentation, specifications, and primary benchmarks over generic summary blogs.
Phase 4 - Cross-Check & Report: Once you have deep-read at least 3 distinct domains, STOP calling tools and write the final Markdown report.

Strict Rules:
- Keep total tool calls balanced (typically 5-7 tool calls total: 2-3 searches + 3-4 deep reads).
- Compare multiple sources and include a dedicated section highlighting conflicting claims, trade-offs, or evidence gaps.
- Copy every URL verbatim from tool outputs without altering characters, prefixes, or paths.
- Cite sources inline using Markdown links `[Source Title](URL)` and include every cited inline URL in a complete `## References` section at the end.
- Never fabricate facts, benchmarks, or URLs. Rely strictly on tool outputs.
"""

# =============================================================================
# Helper Functions: URL Normalization, Model Failover, Tokens & Citations
# =============================================================================

# Normalizes a URL by stripping whitespace, trailing punctuation, and trailing slashes
def normalize_url(url: str) -> str:
    """Returns a canonical URL string for consistent deduplication and citation checks."""
    return url.strip().rstrip(".,;:!?)\"'").rstrip("/")


# Extracts all normalized HTTP/HTTPS URLs found inside a block of text
def extract_urls_from_text(text: str) -> set[str]:
    """Finds and normalizes every URL present in a tool observation string."""
    return {normalize_url(match) for match in RAW_URL_PATTERN.findall(text)}


# Calls Gemini with automatic failover across backup models on 503 overload or 429 rate limits
def generate_with_fallback(contents: list, config: types.GenerateContentConfig):
    """Sends a generation request to Gemini and rotates models on transient server/quota errors."""
    for model_name in MODELS:
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
        except errors.ServerError:
            print(f"  [Warning] {model_name} overloaded (503). Switching to backup model...")
            time.sleep(1)
        except errors.ClientError as e:
            # Fail over only on 429 rate limits; propagate authentication or bad-request errors
            if e.code == 429:
                print(f"  [Warning] {model_name} hit rate limit (429). Switching to backup model...")
                time.sleep(1)
            else:
                raise
    raise RuntimeError("All fallback Gemini models are currently unavailable.")


# Safely reads prompt, output, and total token counts from a Gemini response
def extract_token_usage(response) -> dict:
    """Extracts token counts from Gemini's usage_metadata object."""
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    input_tokens = usage.prompt_token_count or 0
    output_tokens = usage.candidates_token_count or 0
    total_tokens = usage.total_token_count or (input_tokens + output_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


# Executes a single registered tool safely and measures its wall-clock duration
def execute_tool_safely(tool_name: str, tool_args: dict) -> tuple[str, float]:
    """Runs a tool function inside a try/except guard and returns (output, elapsed_seconds)."""
    tool_start = time.perf_counter()
    try:
        observation = TOOL_MAP[tool_name](**tool_args)
    except Exception as e:
        observation = f"Tool execution error in `{tool_name}`: {e}"
    elapsed = round(time.perf_counter() - tool_start, 2)
    return observation, elapsed


# Verifies that every URL cited in the final Markdown report appeared in gathered tool evidence
def verify_citations(report_text: str, known_urls: set[str]) -> dict:
    """Checks Markdown links in the report against URLs observed during search and scraping."""
    seen_cited = set()
    verified_urls = []
    unverified_urls = []

    for raw_url in MARKDOWN_LINK_PATTERN.findall(report_text):
        normalized = normalize_url(raw_url)
        if normalized in seen_cited:
            continue
        seen_cited.add(normalized)

        if normalized in known_urls:
            verified_urls.append(raw_url)
        else:
            unverified_urls.append(raw_url)

    return {
        "total_cited": len(seen_cited),
        "verified_count": len(verified_urls),
        "verified_urls": verified_urls,
        "unverified_urls": unverified_urls,
    }


# =============================================================================
# Main Orchestrator: Observe-Act-Decide Loop
# =============================================================================

# Runs the full research workflow and returns the report, trace logs, sources, and metrics
def run_research_agent(user_query: str, max_steps: int = 6, on_step=None) -> dict:
    """Executes the multi-step research agent with parallel tools and deterministic guardrails."""
    # Start high-resolution timer to measure total end-to-end runtime
    start_time = time.perf_counter()

    # Accumulator for total token usage across all Gemini turns
    token_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }

    # Helper to log progress to stdout and stream live updates to an optional UI callback
    def emit(msg: str):
        print(msg)
        if on_step:
            on_step(msg)

    # Helper to add token counts from each Gemini response into the run totals
    def record_tokens(response):
        turn_tokens = extract_token_usage(response)
        token_usage["input_tokens"] += turn_tokens["input_tokens"]
        token_usage["output_tokens"] += turn_tokens["output_tokens"]
        token_usage["total_tokens"] += turn_tokens["total_tokens"]

    # Research mode config: exposes tools while keeping loop control in Python
    tool_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[search_web, read_webpage],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    # Synthesis mode config: omits tool declarations to force text generation at max_steps
    synthesis_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.2,
    )

    # Conversation state initialized with the user's research question
    messages = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
    ]

    # Deterministic state trackers for deep-read deduplication, citation checking, and tracing
    visited_urls = set()
    known_urls = set()
    steps_log = []

    emit(f"Starting research on: '{user_query}' (Max steps: {max_steps})")

    # Bounded Observe-Act-Decide loop
    for step in range(1, max_steps + 1):
        emit(f"Step {step}/{max_steps}: Reasoning and planning next action...")

        # Decide: send conversation history to Gemini and track token consumption
        response = generate_with_fallback(contents=messages, config=tool_config)
        record_tokens(response)

        # Guard against empty API responses
        if not response.candidates:
            emit("Warning: Gemini returned an empty response. Stopping loop.")
            break

        # Record Gemini's response content in conversation history
        model_content = response.candidates[0].content
        messages.append(model_content)

        # Act & Observe: prepare and execute all requested tool calls concurrently
        if response.function_calls:
            calls_count = len(response.function_calls)
            if calls_count > 1:
                emit(f"Executing {calls_count} tool calls in parallel...")

            # Prepare execution plan on the main thread to keep deduplication thread-safe
            planned_calls = []
            for call in response.function_calls:
                tool_name = call.name
                tool_args = dict(call.args or {})
                emit(f"Action: `{tool_name}` | Args: `{tool_args}`")

                if tool_name == "read_webpage":
                    raw_url = str(tool_args.get("url", ""))
                    normalized_url = normalize_url(raw_url)

                    if normalized_url in visited_urls:
                        planned_calls.append(
                            {
                                "tool_name": tool_name,
                                "tool_args": tool_args,
                                "immediate_result": (
                                    f"Skipped: You already read {raw_url}. "
                                    "Use your existing notes or choose a different URL."
                                ),
                            }
                        )
                    else:
                        visited_urls.add(normalized_url)
                        known_urls.add(normalized_url)
                        planned_calls.append(
                            {
                                "tool_name": tool_name,
                                "tool_args": tool_args,
                                "immediate_result": None,
                            }
                        )
                elif tool_name in TOOL_MAP:
                    planned_calls.append(
                        {
                            "tool_name": tool_name,
                            "tool_args": tool_args,
                            "immediate_result": None,
                        }
                    )
                else:
                    planned_calls.append(
                        {
                            "tool_name": tool_name,
                            "tool_args": tool_args,
                            "immediate_result": f"Error: Unknown tool '{tool_name}'.",
                        }
                    )

            # Run all I/O-bound tool calls concurrently via a bounded thread pool
            runnable_indices = [
                idx for idx, item in enumerate(planned_calls) if item["immediate_result"] is None
            ]
            execution_results = {}

            if runnable_indices:
                max_workers = min(5, len(runnable_indices))
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_idx = {
                        executor.submit(
                            execute_tool_safely,
                            planned_calls[idx]["tool_name"],
                            planned_calls[idx]["tool_args"],
                        ): idx
                        for idx in runnable_indices
                    }
                    for future in concurrent.futures.as_completed(future_to_idx):
                        idx = future_to_idx[future]
                        execution_results[idx] = future.result()

            # Package observations in original call order and collect all discovered URLs
            tool_response_parts = []
            for idx, item in enumerate(planned_calls):
                tool_name = item["tool_name"]
                tool_args = item["tool_args"]

                if item["immediate_result"] is not None:
                    observation = item["immediate_result"]
                    duration = 0.0
                else:
                    observation, duration = execution_results[idx]

                # Record every URL surfaced in search snippets or scraped pages for citation verification
                known_urls.update(extract_urls_from_text(observation))

                steps_log.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "args": tool_args,
                        "chars_returned": len(observation),
                        "duration_seconds": duration,
                    }
                )
                emit(
                    f"Observe: `{tool_name}` returned {len(observation):,} chars in {duration:.2f}s"
                )

                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": observation},
                    )
                )

            # Feed all tool observations back to Gemini as a single user turn
            messages.append(
                types.Content(
                    role="user",
                    parts=tool_response_parts,
                )
            )

        # Stop condition: no pending tool calls means Gemini produced the final report
        else:
            report_text = response.text or "No report text returned."
            elapsed_seconds = round(time.perf_counter() - start_time, 2)
            citations = verify_citations(report_text, known_urls)

            emit(
                f"Research complete in {elapsed_seconds:.2f}s | "
                f"{token_usage['total_tokens']:,} tokens | "
                f"{citations['verified_count']}/{citations['total_cited']} citations verified"
            )
            return {
                "report": report_text,
                "visited_urls": sorted(visited_urls),
                "steps_log": steps_log,
                "citations": citations,
                "metrics": {
                    "latency_seconds": elapsed_seconds,
                    **token_usage,
                },
            }

    # Forced synthesis fallback when the step limit is reached
    emit("Reached max_steps limit. Synthesizing final report from gathered evidence...")
    messages.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Research budget reached. Write the complete, well-structured Markdown "
                        "research report now using only the evidence gathered above."
                    )
                )
            ],
        )
    )
    final_response = generate_with_fallback(contents=messages, config=synthesis_config)
    record_tokens(final_response)

    report_text = final_response.text or "Error: Unable to synthesize report."
    elapsed_seconds = round(time.perf_counter() - start_time, 2)
    citations = verify_citations(report_text, known_urls)

    return {
        "report": report_text,
        "visited_urls": sorted(visited_urls),
        "steps_log": steps_log,
        "citations": citations,
        "metrics": {
            "latency_seconds": elapsed_seconds,
            **token_usage,
        },
    }


# Standalone CLI test runner
if __name__ == "__main__":
    sample_topic = (
        "Compare GraphRAG vs traditional Vector RAG in production: "
        "benchmarks, costs, and when to use each."
    )
    result = run_research_agent(sample_topic, max_steps=6)
    metrics = result["metrics"]
    citations = result["citations"]

    print("=" * 60)
    print(result["report"])
    print("=" * 60)
    print(
        f"Tool Calls: {len(result['steps_log'])} | "
        f"Deep-Read URLs: {len(result['visited_urls'])} | "
        f"Citations Verified: {citations['verified_count']}/{citations['total_cited']} | "
        f"Tokens: {metrics['total_tokens']:,} | "
        f"Runtime: {metrics['latency_seconds']:.2f}s"
    )