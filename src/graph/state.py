from typing import Any, Literal, TypedDict


class JobItem(TypedDict, total=False):
    title: str
    company: str
    source_url: str
    raw_description: str
    fit_score: float
    status: str


class CareerPilotState(TypedDict, total=False):
    target_query: str
    target_location: str
    target_portals: list[str]
    execution_mode: Literal["draft_only", "live_submit"]
    submission_approved: bool
    jobs: list[JobItem]
    selected_job: JobItem
    retrieved_chunks: list[dict[str, Any]]
    retrieval_attempted: bool
    resume_draft: str
    cover_letter_draft: str
    critic_feedback: str
    critic_approved: bool
    revision_count: int
    saved_application: dict[str, Any]
    next_agent: str
    error: str
    _stage_visits: dict[str, int]
