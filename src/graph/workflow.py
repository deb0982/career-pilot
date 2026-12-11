from langgraph.graph import END, START, StateGraph

from src.agents.chief_of_staff import chief_of_staff_node
from src.agents.context_retriever import context_retriever_node
from src.agents.critic_agent import critic_agent_node
from src.agents.fit_scorer import fit_scorer_node
from src.agents.job_scout import job_scout_node
from src.agents.persistence_node import persistence_node
from src.agents.tailor_agent import tailor_agent_node
from src.graph.state import CareerPilotState


def _select_next_node(state: CareerPilotState) -> str:
    """Read the hub routing decision set by chief_of_staff_node."""
    return state.get("next_agent") or "end"


def build_career_pilot_graph():
    """Compile the hub-and-spoke Career-Pilot StateGraph."""
    graph = StateGraph(CareerPilotState)

    # Hub node
    graph.add_node("chief_of_staff", chief_of_staff_node)

    # Spoke nodes
    graph.add_node("job_scout", job_scout_node)
    graph.add_node("fit_scorer", fit_scorer_node)
    graph.add_node("context_retriever", context_retriever_node)
    graph.add_node("tailor_agent", tailor_agent_node)
    graph.add_node("critic_agent", critic_agent_node)
    graph.add_node("persistence", persistence_node)

    # Entry point into the hub
    graph.add_edge(START, "chief_of_staff")

    # Hub conditional routing to spokes or END
    graph.add_conditional_edges(
        "chief_of_staff",
        _select_next_node,
        {
            "job_scout": "job_scout",
            "fit_scorer": "fit_scorer",
            "context_retriever": "context_retriever",
            "tailor_agent": "tailor_agent",
            "critic_agent": "critic_agent",
            "persistence": "persistence",
            "end": END,
        },
    )

    # Every spoke returns directly to the Chief of Staff hub
    for spoke in (
        "job_scout",
        "fit_scorer",
        "context_retriever",
        "tailor_agent",
        "critic_agent",
        "persistence",
    ):
        graph.add_edge(spoke, "chief_of_staff")

    return graph.compile()