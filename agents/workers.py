"""Worker agents. Each one reads the shared state and returns the fields it updates.

Every worker has: one role, one focused prompt , and one structured (Pydantic) output.
If a worker fails , it records the error instead of returning fake results
"""

#imporrt
from pydantic import BaseModel
from langchain_core.messages import HumanMessage ,SystemMessage

from agents.tools import(
    build_search_queries,
    remove_duplicated_source,
    search_web,
    )

from core.models import (
    ResearchAnalysis,
    ResearchFinding,
    ResearchFindings,
    ResearchReport,
    ResearchSource,
    )

from core.state import ResearchState
from infra.llm import get_groq_llm

FINDINGS_BY_DEPTH = {
    'basic': "3 to 5",
    'standard':'5 to 8',
    'deep':'8 to 12',
}

## Prompts of workers

RESEARCH_PROMPT = """You are a Research Agent.
Extract the most important facts about the topic from the numbered web sources provided.
Rules:
- Use ONLY the sources provided. Do not use outside knowledge.
- Write {count} findings. Each has a short statement, a one or two sentence explanation,
  and the source_urls that support it.
- Copy source URLs exactly as given. Never invent a URL."""

ANALYSIS_PROMPT = """You are an Analysis Agent.
Analyze the research findings and produce: key insights, advantages, disadvantages,
challenges, and future opportunities (including trends).
Rules:
- Base every point on the findings provided. Do not add unsupported facts.
- Where the findings disagree, mention both perspectives.
- Keep each point to one or two clear sentences."""

WRITER_PROMPT = """You are a Writer Agent.
Write a professional research report in clear English from the findings and analysis.
Rules:
- Use ONLY the findings and analysis provided. Do not add new facts.
- Cite sources in the text as [1], [2] using the numbered source list.
- Do not repeat the same point in different sections.
- Leave the references list empty. It is added automatically from the real sources."""

def _fail(state: ResearchState, agent_name: str, error: Exception) -> dict:
    """Return a state update that records a worker failure."""
    message = f"{agent_name} failed: {error}"
    return {
        "errors": state["errors"] + [message],
        "execution_steps": state["execution_steps"] + [message],
    }

def _ask_llm(output_model: type[BaseModel], system_prompt: str, user_prompt: str):
    """Call the LLM and return a validated instance of output_model."""
    llm = get_groq_llm()
    structured_llm = llm.with_structured_output(output_model)

    result = structured_llm.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    if not isinstance(result, output_model):
        raise ValueError(f"LLM did not return a valid {output_model.__name__}.")

    return result    

def _format_sources(sources: list[ResearchSource], with_content: bool) -> str:
    lines = []

    for number, source in enumerate(sources, start=1):
        line = f"[{number}] {source.title} - {source.url}"

        if with_content:
            line += f"\n{source.content}"

        lines.append(line)

    return "\n\n".join(lines)


def _format_findings(findings: list[ResearchFinding]) -> str:
    return "\n".join(
        f"- {item.finding}: {item.explanation} (sources: {', '.join(item.source_urls)})"
        for item in findings
    )
    
    
def _format_analysis(analysis: ResearchAnalysis) -> str:
    sections = {
        "Key insights": analysis.key_insights,
        "Advantages": analysis.advantages,
        "Disadvantages": analysis.disadvantages,
        "Challenges": analysis.challenges,
        "Opportunities": analysis.opportunities,
    }
    return "\n\n".join(
        f"{name}:\n" + "\n".join(f"- {point}" for point in points)
        for name, points in sections.items()
    )


def _collect_sources(state: ResearchState) -> tuple[list[ResearchSource], int]:
    """Run the searches. Returns (unique sources, number of failed searches)."""
    queries = build_search_queries(state["topic"], state["research_depth"])
    search_depth = "advanced" if state["research_depth"] == "deep" else "basic"
    sources: list[ResearchSource] = []
    failed_searches = 0
    last_error: Exception | None = None

    for query in queries:
        try:
            results = search_web.invoke(
                {
                    "query": query,
                    "max_results": state["max_search_results"],
                    "search_depth": search_depth,
                }
            )
            sources.extend(ResearchSource(**item) for item in results)
        except Exception as error:
            failed_searches += 1
            last_error = error

    if not sources:
        raise last_error or ValueError("No search results found.")
    return remove_duplicate_sources(sources), failed_searches


# ---------- the three workers ----------

def research_agent(state: ResearchState) -> dict:
    """Search the web, then extract findings that are based only on the sources."""
    try:
        sources, failed_searches = _collect_sources(state)
        count = FINDINGS_BY_DEPTH[state["research_depth"]]
        user_prompt = (
            f"Topic: {state['topic']}\n\nSources:\n{_format_sources(sources, True)}"
        )
        result = _ask_llm(
            ResearchFindings, RESEARCH_PROMPT.format(count=count), user_prompt
        )

        # Safety net: drop any URL the LLM invented that was not actually retrieved.
        real_urls = {source.url for source in sources}
        findings = []
        for item in result.findings:
            item.source_urls = [url for url in item.source_urls if url in real_urls]
            findings.append(item)
        if not findings:
            raise ValueError("The LLM returned no findings.")
    except Exception as error:
        return _fail(state, "Research Agent", error)

    note = f" ({failed_searches} search(es) failed)" if failed_searches else ""
    message = (
        f"Research Agent: collected {len(sources)} sources "
        f"and {len(findings)} findings{note}"
    )
    return {
        "research_sources": sources,
        "research_findings": findings,
        "completed_agents": state["completed_agents"] + ["research_agent"],
        "execution_steps": state["execution_steps"] + [message],
    }


def analysis_agent(state: ResearchState) -> dict:
    """Analyze the findings: insights, pros, cons, challenges, opportunities."""
    try:
        user_prompt = (
            f"Topic: {state['topic']}\n\nFindings:\n"
            f"{_format_findings(state['research_findings'])}"
        )
        analysis = _ask_llm(ResearchAnalysis, ANALYSIS_PROMPT, user_prompt)
    except Exception as error:
        return _fail(state, "Analysis Agent", error)

    message = f"Analysis Agent: produced {len(analysis.key_insights)} key insights"
    return {
        "analysis": analysis,
        "completed_agents": state["completed_agents"] + ["analysis_agent"],
        "execution_steps": state["execution_steps"] + [message],
    }


def writer_agent(state: ResearchState) -> dict:
    """Write the final report from the findings and the analysis."""
    try:
        sources = state["research_sources"]
        user_prompt = (
            f"Topic: {state['topic']}\n\n"
            f"Numbered sources:\n{_format_sources(sources, False)}\n\n"
            f"Findings:\n{_format_findings(state['research_findings'])}\n\n"
            f"Analysis:\n{_format_analysis(state['analysis'])}"
        )
        report = _ask_llm(ResearchReport, WRITER_PROMPT, user_prompt)
        # References come from the real sources, never from the LLM.
        report.references = [
            f"[{number}] {source.title} - {source.url}"
            for number, source in enumerate(sources, start=1)
        ]
    except Exception as error:
        return _fail(state, "Writer Agent", error)

    return {
        "final_report": report,
        "completed_agents": state["completed_agents"] + ["writer_agent"],
        "execution_steps": state["execution_steps"] + ["Writer Agent: report written"],
    }
    