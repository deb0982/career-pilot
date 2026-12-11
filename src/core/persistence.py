import re
from datetime import datetime
from pathlib import Path
from typing import Any

from src.core.database import DEFAULT_DB_PATH, execute_query, execute_write, init_db
from src.graph.state import CareerPilotState

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"


def _slugify(value: str) -> str:
    """Convert text into a safe filename slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned[:50] or "application"


def save_run_results(
    state: CareerPilotState,
    db_path: Path = DEFAULT_DB_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Persist discovered jobs, tailored drafts, and critic status to SQLite and disk."""
    init_db(db_path=db_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = state.get("jobs") or []
    selected_job = state.get("selected_job") or {}

    selected_job_id: int | None = None
    for job in jobs:
        source_url = job.get("source_url") or ""
        title = job.get("title") or "Untitled Role"
        company = job.get("company") or "Unknown Company"
        raw_desc = job.get("raw_description") or ""
        fit_score = float(job.get("fit_score") or 0.0)
        status = job.get("status") or "discovered"

        existing = execute_query(
            "SELECT job_id FROM jobs WHERE source_url = ?",
            (source_url,),
            db_path=db_path,
        )
        if existing:
            job_id = existing[0]["job_id"]
            execute_write(
                """
                UPDATE jobs
                SET title = ?, company = ?, raw_description = ?, fit_score = ?, status = ?
                WHERE job_id = ?
                """,
                (title, company, raw_desc, fit_score, status, job_id),
                db_path=db_path,
            )
        else:
            job_id = execute_write(
                """
                INSERT INTO jobs (title, company, source_url, raw_description, fit_score, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (title, company, source_url, raw_desc, fit_score, status),
                db_path=db_path,
            )

        if source_url and source_url == selected_job.get("source_url"):
            selected_job_id = job_id

    if selected_job_id is None:
        return {"saved": False, "reason": "No matching selected_job_id found."}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{_slugify(selected_job.get('company', 'company'))}_{_slugify(selected_job.get('title', 'role'))}_{timestamp}"

    resume_path = output_dir / f"{base_name}_resume.md"
    cover_letter_path = output_dir / f"{base_name}_cover_letter.md"

    resume_path.write_text(state.get("resume_draft") or "", encoding="utf-8")
    cover_letter_path.write_text(state.get("cover_letter_draft") or "", encoding="utf-8")

    # Never auto-submit: always stage generated packages for human review
    app_status = "pending_human_review" if state.get("critic_approved") else "draft_needs_revision"
    app_id = execute_write(
        """
        INSERT INTO applications (job_id, resume_path, cover_letter_path, critic_feedback, status)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            selected_job_id,
            str(resume_path),
            str(cover_letter_path),
            state.get("critic_feedback") or "",
            app_status,
        ),
        db_path=db_path,
    )

    return {
        "saved": True,
        "execution_mode": state.get("execution_mode") or "draft_only",
        "job_id": selected_job_id,
        "app_id": app_id,
        "resume_path": str(resume_path),
        "cover_letter_path": str(cover_letter_path),
        "status": app_status,
    }