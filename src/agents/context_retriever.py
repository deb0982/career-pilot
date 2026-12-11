from src.core.ingestion import sync_raw_resumes
from src.core.retriever import retrieve_relevant_chunks
from src.graph.state import CareerPilotState


def context_retriever_node(state: CareerPilotState) -> dict:
    """Sync new/changed resumes automatically and retrieve top chunks for the selected job."""
    selected_job = state.get("selected_job") or {}
    if not selected_job:
        return {"error": "No selected_job available for context retrieval."}

    sync_raw_resumes()

    query = (
        f"{selected_job.get('title', '')} at {selected_job.get('company', '')}. "
        f"{selected_job.get('raw_description', '')}"
    ).strip()

    chunks = retrieve_relevant_chunks(query=query, top_k=5)
    return {
        "retrieved_chunks": chunks,
        "retrieval_attempted": True,
    }