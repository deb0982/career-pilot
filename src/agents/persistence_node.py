from src.core.persistence import save_run_results
from src.graph.state import CareerPilotState


def persistence_node(state: CareerPilotState) -> dict:
    """Persist jobs, tailored drafts, and critic verdict to SQLite and disk."""
    result = save_run_results(state)
    if not result.get("saved"):
        return {"error": result.get("reason", "Failed to persist run results.")}
    return {"saved_application": result}