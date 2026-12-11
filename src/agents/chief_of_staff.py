from src.graph.state import CareerPilotState

MAX_REVISIONS = 1


def route_next_step(state: CareerPilotState) -> str:
    """Determine the next hub/spoke transition from current graph state."""
    if state.get("error"):
        return "end"

    if state.get("saved_application"):
        return "end"

    jobs = state.get("jobs") or []
    selected_job = state.get("selected_job") or {}

    if not jobs:
        return "job_scout"

    if not selected_job:
        return "fit_scorer"

    if not state.get("retrieval_attempted"):
        return "context_retriever"

    if not state.get("resume_draft") or not state.get("cover_letter_draft"):
        return "tailor_agent"

    if state.get("critic_approved"):
        return "persistence"

    revision_count = state.get("revision_count") or 0
    if revision_count == 0:
        return "critic_agent"

    if revision_count < MAX_REVISIONS:
        if state.get("next_agent") == "critic_agent":
            return "tailor_agent"
        return "critic_agent"

    return "persistence"


def chief_of_staff_node(state: CareerPilotState) -> dict:
    """Hub coordinator node that sets next_agent without mutating domain payloads."""
    next_agent = route_next_step(state)
    return {"next_agent": next_agent}