# Standard library imports for environment variables and retry pauses
import os
import time

# Load secret API keys from the .env file
from dotenv import load_dotenv

# Official Google GenAI SDK imports for client, API errors, and request/response types
from google import genai
from google.genai import errors, types

# Import the two real external tools we built in tools.py
from tools import read_webpage, search_web

# 1. Load environment variables from .env into os.environ
load_dotenv()

# 2. Fail fast if GEMINI_API_KEY is missing so we don't get confusing SDK errors later
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY is missing. Please add it to your .env file.")

# 3. Initialize the Gemini API client (automatically reads GEMINI_API_KEY from environment)
client = genai.Client()

# 4. Primary model + backup models in case of temporary 503 overload or 429 rate limits
MODELS = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.5-flash-lite"]

# 5. Dispatcher dictionary mapping tool names (strings from Gemini) to actual Python functions
TOOL_MAP = {
    "search_web": search_web,
    "read_webpage": read_webpage,
}

# 6. Core instructions that define the Agent Brain's 4-phase research workflow and strict rules
SYSTEM_PROMPT = """
You are an autonomous AI Research Assistant Agent.
Follow this disciplined 4-phase research workflow:

Phase 1 - Plan: Decompose the user's topic into 2-3 focused sub-questions.
Phase 2 - Search: Run 2-3 targeted `search_web` queries to gather diverse sources.
Phase 3 - Deep Read: Call `read_webpage` on the 2-3 most authoritative URLs to extract concrete numbers, benchmarks, or technical details.
Phase 4 - Cross-Check & Report: Once you have evidence from at least 3 distinct sources, STOP calling tools and write the final Markdown report.

Strict Rules:
- Keep total tool calls lean (ideally 3-5 tool calls total across the run).
- Compare multiple sources and include a dedicated section highlighting any conflicting claims, trade-offs, or evidence gaps.
- Cite sources inline using Markdown links `[Source Title](URL)` and include a complete `## References` section at the end.
- Never fabricate facts, benchmarks, or URLs. Rely strictly on tool outputs.
"""


# Helper function: calls Gemini with automatic fallback across backup models
def generate_with_fallback(contents: list, config: types.GenerateContentConfig):
    """Calls Gemini and switches to a backup model if a 503 overload or 429 rate limit occurs."""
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
            # Only fall back on 429 (rate limit); re-raise real errors like 400/401/403
            if e.code == 429:
                print(f"  [Warning] {model_name} hit rate limit (429). Switching to backup model...")
                time.sleep(1)
            else:
                raise
    raise RuntimeError("All fallback Gemini models are currently unavailable.")


# Main orchestrator: runs the Observe-Act-Decide loop with guardrails and state tracking
def run_research_agent(user_query: str, max_steps: int = 6, on_step=None) -> dict:
    """Runs the Observe-Act-Decide loop with URL deduplication and guaranteed report synthesis."""

    # Helper to log to terminal AND stream live updates to a UI callback if provided
    def emit(msg: str):
        print(msg)
        if on_step:
            on_step(msg)

    # Config A (Research Mode): tools enabled, auto-execution disabled so our loop stays in control
    tool_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[search_web, read_webpage],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    # Config B (Synthesis Mode): NO tools attached, forcing Gemini to output text
    synthesis_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.2,
    )

    # Conversation state: starts with the user's research question
    messages = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_query)],
        )
    ]

    # Deterministic state trackers (stored in Python, independent of LLM memory)
    visited_urls = set()
    steps_log = []

    emit(f"Starting research on: '{user_query}' (Max steps: {max_steps})")

    # Main Observe-Act-Decide loop bounded by max_steps to prevent infinite loops
    for step in range(1, max_steps + 1):
        emit(f"Step {step}/{max_steps}: Thinking...")

        # 1. DECIDE: Send conversation history to Gemini and get its next decision
        response = generate_with_fallback(contents=messages, config=tool_config)

        # Guard against an empty API response before accessing candidates[0]
        if not response.candidates:
            emit("Warning: Gemini returned an empty response. Stopping loop.")
            break

        # 2. RECORD: Append Gemini's raw response (tool requests or text) to conversation history
        model_content = response.candidates[0].content
        messages.append(model_content)

        # 3. ACT & OBSERVE: Check if Gemini requested one or more tool calls
        if response.function_calls:
            tool_response_parts = []

            # Loop through every requested tool call (supports parallel tool calls in one turn)
            for call in response.function_calls:
                tool_name = call.name
                tool_args = dict(call.args or {})
                emit(f"Action: `{tool_name}` | Args: `{tool_args}`")

                # Deterministic Guardrail: prevent scraping the exact same URL twice
                if tool_name == "read_webpage":
                    raw_url = str(tool_args.get("url", ""))
                    normalized_url = raw_url.strip().rstrip("/")

                    if normalized_url in visited_urls:
                        observation = (
                            f"Skipped: You already read {raw_url}. "
                            "Use your existing notes or choose a different URL."
                        )
                    else:
                        visited_urls.add(normalized_url)
                        try:
                            observation = read_webpage(**tool_args)
                        except Exception as e:
                            observation = f"Tool execution error in `read_webpage`: {e}"

                # Execute any other registered tool safely
                elif tool_name in TOOL_MAP:
                    try:
                        observation = TOOL_MAP[tool_name](**tool_args)
                    except Exception as e:
                        observation = f"Tool execution error in `{tool_name}`: {e}"

                # Handle the rare case where the model invents a tool name that doesn't exist
                else:
                    observation = f"Error: Unknown tool '{tool_name}'."

                # Record a structured audit log entry for debugging and our Streamlit UI
                steps_log.append(
                    {
                        "step": step,
                        "tool": tool_name,
                        "args": tool_args,
                        "chars_returned": len(observation),
                    }
                )
                emit(f"Observe: `{tool_name}` returned {len(observation):,} characters")

                # Package the tool output as a Gemini FunctionResponse part
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=tool_name,
                        response={"result": observation},
                    )
                )

            # Append all tool observations back into conversation history as a 'user' turn
            messages.append(
                types.Content(
                    role="user",
                    parts=tool_response_parts,
                )
            )

        # 4. STOP CONDITION: No tool calls means Gemini finished researching and wrote the final report
        else:
            emit("Research complete! Rendering final report...")
            return {
                "report": response.text or "No report text returned.",
                "visited_urls": sorted(visited_urls),
                "steps_log": steps_log,
            }

    # 5. FORCED SYNTHESIS: If the agent hits max_steps, switch to tool-free synthesis_config
    emit("Reached max_steps limit. Synthesizing final report...")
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
    return {
        "report": final_response.text or "Error: Unable to synthesize report.",
        "visited_urls": sorted(visited_urls),
        "steps_log": steps_log,
    }

# Test block: only runs when executing `uv run agent.py` directly (skipped when imported by app.py)
if __name__ == "__main__":
    sample_topic = (
        "Compare GraphRAG vs traditional Vector RAG in production: "
        "benchmarks, costs, and when to use each."
    )
    result = run_research_agent(sample_topic, max_steps=6)

    print("=" * 60)
    print(result["report"])
    print("=" * 60)
    print(
        f"Total Tool Calls: {len(result['steps_log'])} | "
        f"Deep-Read URLs: {len(result['visited_urls'])}"
    )