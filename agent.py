"""The AI agent: one researcher that can search the web."""
from datetime import date

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Input is a short search query."""
    try:
        results = DDGS().text(query, max_results=4)
    except Exception as error:
        return f"Search failed: {error}. Try a different query."

    if not results:
        return "No results found. Try a different query."

    # Keep the text short so we stay within Groq's free token limit
    return "\n\n".join(
        f"Title: {r.get('title', '')}\n"
        f"URL: {r.get('href', '')}\n"
        f"Summary: {r.get('body', '')[:300]}"
        for r in results
    )


def run_research(topic: str, api_key: str) -> str:
    """Research a topic and return a report in Markdown."""
    llm = LLM(
        model="openai/gpt-oss-120b",
        provider="openai",  # Groq speaks the same "language" as OpenAI
        base_url="https://api.groq.com/openai/v1",
        api_key=api_key,
        temperature=0.3,
        max_tokens=3000,
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Write accurate, clear research reports based on web search results",
        backstory="You are a careful researcher who never invents facts or sources.",
        tools=[web_search],
        llm=llm,
        max_iter=6,   # limits how many steps the agent can take
        max_rpm=10,   # limits requests per minute
        verbose=True,
        allow_delegation=False,
    )

    task = Task(
        description=(
            "Today's date is {today}. Research this topic: {topic}\n"
            "Use the web_search tool 2 or 3 times with different queries. "
            "Use only information found in the search results."
        ),
        expected_output=(
            "A Markdown report of about 500-700 words with these sections: "
            "Title, Introduction, Key Findings, Challenges, Conclusion, "
            "and Sources (only URLs that appeared in the search results)."
        ),
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[task], tracing=False)
    result = crew.kickoff(inputs={"topic": topic, "today": str(date.today())})
    return result.raw
