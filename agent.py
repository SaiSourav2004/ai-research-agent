import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types,errors

# Importing the tools
from tools import read_webpage , search_web

# Loading environment variable from .env file into os.environ
load_dotenv()

# Verifying the api key existance before calling to clinet
if not os.getenv("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API)_KEY is missing,\n Please add it to your .env file")

# Innitialize the official Google Genai client which reads GEMINI_API_KEY automatically
client = genai.Client()

# Primart + backup models in case  of  failure 
MODELS = ["gemini-4-hydrogen","gemini-3.8-flash" , "gemini-3.5-flash-lite"]

# Dispatcher dictionary tools name (strings )to python functions
TOOL_MAP = {
    "search_web" : search_web ,
    "read_webpage" : read_webpage
}

# Defining the agents brian's core rule
SYSTEM_PROMPT ="""
You are an autonomous AI Research Assistant Agent.
Follow this disciplined research workflow:
1.Break the user's research topic into 2-3 sub-questions.
2.Use 'search_web' to find credible sources, benchmark, and recent articles.
3.When search snippits looks promising or lack deep numbers, use "read_webpage" on 1-3 high values URLs to extract detailed evidence.
4.Cross-check claims across multiple source and note any confling or finding  or limitations.
5. Once you have sufficient multi-source evidence , stop calling tools and write a well stuctured markdown research report with inline source URLS and a Reference section.

Rules:
    - Never fabricate facts or the URLs. Relay strictlty on tool outputs.
    - Do not call 'read_webpage'on the exact same URL twice.
"""

def generate_with_fallback(contents: list, config : types.GenerateContentConfig):
    """Calls Gemini with automatic models fallback if 503 error occures. """
    for model_name in MODELS:
        try :
            return client.models.generate_content(
                model = model_name,
                contents = contents,
                config = config,
            )
        except errors.ServerError:
            print(f"[warning]{model_name} overloaded (503) !!!\n switching to backup model.....")
            time.sleep(1)
        raise RuntimeError("All fallback models are currently UNAVAILABLE")
    
def run_research_agent(user_query : str, max_steps: int = 8) -> str:
    """ Runs the Observe-Acts-Decide agent loop untill a final report is produced."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools = [search_web,read_webpage],
        automatic_function_calling = types.AutomaticFunctionCallingConfig(disable=True),
        temperature = 0.2,
    )

    # Conversion state: starts with the user reaserch prompt
    messages = [
        types.Content(
            role = "user",
            parts = [types.Part.from_text(text=user_query)]
        )
    ]

    print(f"\n[Agent Started] Topic : '{user_query}' (Max step : {max_steps})\n")

    for step in range(1,max_steps+ 1):
        print(f"---Step {step}/{max_steps}: Thinking ---")
        response = generate_with_fallback(contents = messages, config = config)

        # saving the models response into state weather of toolcalling or final text
        model_content = response.candidates[0].content
        messages.append(model_content)

        # check if gemini decides to call any tools
        if response.function_calls:
            tool_response_parts = []

            for call in response.function_calls:
                tool_name = call.name
                tool_args = dict(call.args)
                print(f"-> [Action] Calling `{tool_name}` with args: {tool_args}")

                # look up and execute the matching python functions
                tool_fn = TOOL_MAP.get(tool_name)
                if tool_fn:
                    observation = tool_fn(**tool_args)
                else:
                    observation = f"Error: Unknown tool '{tool_name}'."
                print(f"  <- [observe] Received {len(observation)} chars from `{tool_name}`")

                # package the result as gemini Functionresponce Part
                tool_response_parts.append( 
                    types.Part.from_function_response(
                        name = tool_name,
                        response = {"result":observation},

                    )
                )
            # Append all tool observations back to conversation history as a 'user' turn
            messages.append(
                types.Content(
                    role = "user",
                    parts = tool_response_parts,
                )
            )
        else:
            # No function calls means Gemini has finished researching and written the report!
            print("\n[Agent Finished] Research Complete :) ")
            return response.text
        
    # safty fallback if the agent hits max_steps before finishing 
    print("\n [Agent Stopped] Reached max steps limit.  Synthesizing avaliable findings......\n")
    messages.append(
        types.Content(
            role = "user",
            parts = [types.Part.from_text(text="You have reached the research step limit . Write the final cited report now using only the evidence gathered so far .")]
        )
    )

if __name__ == "__main__":
    sample_topic = "Compare Graph RAG vs traditional  Vector RAG in production:  benchmarks,costs and when to use each."
    report = run_research_agent(sample_topic,max_steps=6)
    print("=" * 60)
    print(report)