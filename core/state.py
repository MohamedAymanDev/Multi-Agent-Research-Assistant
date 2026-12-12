"""Shared LangGraph state. Every node reads from it and retuens updates to it."""

#imporrt
from typing import TypedDict

from core.models import(
    ResearchAnalysis,
    ResearchFinding,
    ResearchInput,
    ResearchReport,
    ResearchSource,
)

class ResearchState(TypedDict):
    topic:str
    research_depth:str
    max_research_results:int
    research_sources:list[ResearchSource]
    research_findings: list[ResearchFinding]
    analysis: ResearchAnalysis | None
    final_report = ResearchReport | None
    next_agent:str
    completed_agents:list[str]
    errors:list[str]
    execution_steps:list[str]
    

def create_initial_state(research_input: ResearchInput) -> ResearchState:
    """Build the starting state from the validated user input."""
    return {
        "topic": research_input.topic,
        "research_depth": research_input.research_depth,
        "max_search_results": research_input.max_search_results,
        "research_sources": [],
        "research_findings": [],
        "analysis": None,
        "final_report": None,
        "next_agent": "",
        "completed_agents": [],
        "errors": [],
        "execution_steps": [],
    }
