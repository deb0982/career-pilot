from src.graph.state import CareerPilotState

MAX_REVISIONS = 1
MAX_STAGE_VISITS = 2


def route_next_step(state: CareerPilotState) -> str:
    """Determine the next hub/spoke transition from current graph state."""
    if state.get("error"):
        return "end"

    if state.get("saved_application"):
        return "end"

    visits = state.get("_stage_visits") or {}
    jobs = state.get("jobs") or []
    selected_job = state.get("selected_job") or {}

    if not jobs:
        if visits.get("job_scout", 0) >= MAX_STAGE_VISITS:
            return "end"
        return "job_scout"

    if not selected_job:
        if visits.get("fit_scorer", 0) >= 1:
            return "context_retriever"
        return "fit_scorer"

    if not state.get("retrieval_attempted"):
        return "context_retriever"

    if not state.get("resume_draft") or not state.get("cover_letter_draft"):
        return "tailor_agent"

    if state.get("critic_approved"):
        return "persistence"

    revision_count = state.get("revision_count") or 0
    if revision_count == 0:
        if visits.get("critic_agent", 0) >= MAX_STAGE_VISITS:
            return "persistence"
        return "critic_agent"

    if revision_count < MAX_REVISIONS:
        if state.get("next_agent") == "critic_agent":
            return "tailor_agent"
        return "critic_agent"

    return "persistence"


def chief_of_staff_node(state: CareerPilotState) -> dict:
    """Hub coordinator node that sets next_agent and tracks spoke visits safely."""
    next_agent = route_next_step(state)
    visits = dict(state.get("_stage_visits") or {})
    if next_agent != "end":
        visits[next_agent] = visits.get(next_agent, 0) + 1
    updates = {"next_agent": next_agent, "_stage_visits": visits}
    if next_agent == "context_retriever" and not state.get("selected_job"):
        jobs = state.get("jobs") or []
        q_jobs = state.get("qualified_jobs") or []
        s_jobs = state.get("scored_jobs") or []
        candidate = (q_jobs or s_jobs or jobs)[0]
        updates["selected_job"] = candidate
        if not jobs:
            updates["jobs"] = q_jobs or s_jobs or [candidate]
    return updates
