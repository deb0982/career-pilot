from src.core.llm import PRIMARY_LLM_MODEL, invoke_llm
from src.graph.state import CareerPilotState


def critic_agent_node(state: CareerPilotState) -> dict:
    """Audit tailored resume and cover letter drafts against retrieved context."""
    selected_job = state.get("selected_job") or {}
    resume_draft = (state.get("resume_draft") or "")[:1400]
    cover_letter_draft = (state.get("cover_letter_draft") or "")[:1200]
    chunks = state.get("retrieved_chunks") or []
    revision_count = (state.get("revision_count") or 0) + 1

    context_block = "\n".join(
        f"- [{c.get('file_name', 'doc')}]: {(c.get('content') or '')[:400]}"
        for c in chunks[:5]
    ) or "No candidate context chunks were available."

    prompt = (
        f"Target Role: {selected_job.get('title', '')} at {selected_job.get('company', '')}\n\n"
        f"Verified Candidate Context:\n{context_block}\n\n"
        f"Draft Resume:\n{resume_draft}\n\n"
        f"Draft Cover Letter:\n{cover_letter_draft}\n\n"
        "Check strictly: (1) Any percentage or metric not in Verified Candidate Context? "
        "(2) Does the candidate falsely claim the Target Role as their past title? "
        "(3) Is the cover letter complete?\n"
        "If all pass, output ONLY the single word: APPROVED\n"
        "Otherwise output: REVISE: followed by 2 short bullet fixes. Never rewrite drafts."
    )

    review = invoke_llm(
        prompt=prompt,
        system_prompt="You are a strict compliance auditor. Output ONLY 'APPROVED' or 'REVISE: <bullets>'.",
        model=PRIMARY_LLM_MODEL,
        temperature=0.05,
        max_tokens=110,
    ).strip()

    approved = review.upper().startswith("APPROVED")
    return {
        "critic_approved": approved,
        "critic_feedback": review,
        "revision_count": revision_count,
    }
