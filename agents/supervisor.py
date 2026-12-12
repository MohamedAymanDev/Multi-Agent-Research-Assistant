"""Supervisor: looks at the shared state and decides which agent runs next.

The Supervisor never researches or writes anything itself.
"""

from core.state import ResearchState
from infra.config import get_settings

# The stages, in the order they must run.
AGENT_ORDER = ["research_agent", "analysis_agent", "writer_agent"]


def decide_next_agent(state: ResearchState) -> str:
    """Pick the next agent: the first unfinished stage, or "end"."""
    if state["errors"]:
        return "end"  # a worker failed: stop safely
    for agent_name in AGENT_ORDER:
        if agent_name not in state["completed_agents"]:
            return agent_name
    return "end"  # all stages are done


def supervisor_node(state: ResearchState) -> dict:
    """LangGraph node: make the routing decision and record it."""
    steps = state["execution_steps"]
    errors = list(state["errors"])
    next_agent = decide_next_agent(state)

    # Guard against endless loops.
    max_steps = get_settings().max_agent_steps
    if next_agent != "end" and len(steps) >= max_steps:
        errors.append(f"Step limit reached ({max_steps}). Workflow stopped.")
        next_agent = "end"

    if next_agent == "end":
        reason = "stopping due to errors" if errors else "all stages complete"
        message = f"Supervisor: {reason} -> end"
    else:
        message = f"Supervisor: routing to {next_agent}"

    return {
        "next_agent": next_agent,
        "errors": errors,
        "execution_steps": steps + [message],
    }


def route_from_supervisor(state: ResearchState) -> str:
    """Conditional-edge function: tells LangGraph which node to run next."""
    return state["next_agent"]
