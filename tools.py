import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

# Initialize Tavily client using TAVILY_API_KEY from .env
tavily_api_key = os.getenv("TAVILY_API_KEY")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY is missing. Please add it to your .env file.")

tavily_client = TavilyClient(api_key=tavily_api_key)


def search_web(query: str) -> str:
    """Searches the live web for relevant articles, papers, and sources on a given query.

    Use this tool first to discover URLs, recent developments, and overview snippets.

    Args:
        query: A focused, specific search query string (under 150 characters).
    """
    try:
        response = tavily_client.search(
            query=query,
            search_depth="basic",
            max_results=5,
        )
        results = response.get("results", [])

        if not results:
            return f"No search results found for query: '{query}'. Try broadening your search terms."

        formatted_results = [f"### Search Results for: '{query}'\n"]
        for idx, item in enumerate(results, start=1):
            title = item.get("title", "No Title")
            url = item.get("url", "No URL")
            snippet = item.get("content", "No snippet available.")
            formatted_results.append(
                f"{idx}. **{title}**\n   - URL: {url}\n   - Snippet: {snippet}\n"
            )

        return "\n".join(formatted_results)

    except Exception as e:
        return f"Search tool error for '{query}': {str(e)}"


def read_webpage(url: str, max_chars: int = 6000) -> str:
    """Fetches and extracts the main readable text from a specific webpage URL.

    Use this tool when a search snippet looks promising and you need deeper technical details,
    statistics, or full context from that specific source.

    Args:
        url: The full HTTP/HTTPS URL of the webpage to read.
        max_chars: Maximum number of characters to return to avoid context overload (default 6000).
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove non-article clutter tags completely from the DOM tree
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()

        # Extract clean lines and collapse extra whitespace
        lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
        clean_text = "\n".join(line for line in lines if line)

        if not clean_text:
            return f"Webpage at {url} returned no readable text (it may require JavaScript rendering)."

        if len(clean_text) > max_chars:
            clean_text = clean_text[:max_chars] + "\n\n...[Content truncated for token efficiency]..."

        return f"### Extracted Content from {url}\n\n{clean_text}"

    except requests.exceptions.Timeout:
        return f"Timeout error: Webpage at {url} took longer than 10 seconds to respond."
    except requests.exceptions.HTTPError as e:
        return f"HTTP error reading {url}: {str(e)} (Site may block automated scrapers)."
    except Exception as e:
        return f"Unexpected error reading {url}: {str(e)}"


if __name__ == "__main__":
    print("--- Testing search_web ---")
    search_output = search_web("GraphRAG vs Vector RAG benchmark")
    print(search_output[:800], "...\n")

    print("--- Testing read_webpage ---")
    page_output = read_webpage("https://docs.tavily.com/documentation/best-practices/best-practices-search")
    print(page_output[:800], "...")