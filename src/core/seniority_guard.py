import re
from typing import Tuple

JUNIOR_TITLE_PATTERNS = re.compile(
    r"\b(fresher|freshers|intern|internship|trainee|graduate|apprentice|junior|jr\.?|entry[- ]level|associate\s+(?:support\s+)?engineer|sde[- ]?1|analyst\s+i)\b",
    re.IGNORECASE,
)

JUNIOR_DESC_PATTERNS = re.compile(
    r"(\bcandidate\s+persona\s*:\s*[-•*]?\s*freshers?\b|"
    r"\bfreshers?\s+with\s+experience\b|"
    r"\b(?:0|1)\s*[-–to]+\s*(?:1|2|3)\s*\+?\s*years?\s+(?:of\s+)?experience\b|"
    r"\b(?:2024|2025|2026|2027)\s+(?:batch|passout|graduates?)\b|"
    r"\bcampus\s+hire\b|\bentry[- ]level\b|\binternship\b)",
    re.IGNORECASE,
)

DIRECTORY_URL_PATTERNS = re.compile(
    r"(^https?://[^/]+/jobs/?$|^https?://[^/]+/careers/?$|\b\d+\s+ai\s+jobs\b|\bfilter\s+by\s+category\b)",
    re.IGNORECASE,
)

EXEC_LEADERSHIP_PATTERNS = re.compile(
    r"\b(director|senior\s+director|head\s+of|vp|vice\s+president|principal|practice\s+head|chief|cxo|12\+\s*years|15\+\s*years|17\+\s*years)\b",
    re.IGNORECASE,
)

MID_SENIOR_PATTERNS = re.compile(
    r"\b(manager|senior\s+manager|lead|staff|architect|5\+\s*years|7\+\s*years|8\+\s*years|10\+\s*years)\b",
    re.IGNORECASE,
)


def detect_candidate_tier(resume_corpus: str) -> str:
    """Infer 'fresher', 'mid', or 'executive' dynamically from the active indexed resume."""
    text = (resume_corpus or "").strip()
    if not text:
        return "mid"
    yr_matches = [int(m) for m in re.findall(r"\b(\d{1,2})\s*\+?\s*years?\b", text, flags=re.IGNORECASE)]
    max_yrs = max(yr_matches) if yr_matches else 0
    if max_yrs >= 10 or EXEC_LEADERSHIP_PATTERNS.search(text[:2500]):
        return "executive"
    if max_yrs >= 3 or MID_SENIOR_PATTERNS.search(text[:2500]):
        return "mid"
    return "fresher"


def is_directory_job_board(title: str, description: str = "", url: str = "") -> bool:
    """Return True if the entry is a multi-job aggregator/board page rather than a single role."""
    u = (url or "").strip()
    blob = f"{title or ''} {(description or '')[:400]}"
    return bool(DIRECTORY_URL_PATTERNS.search(u) or DIRECTORY_URL_PATTERNS.search(blob))


def evaluate_seniority_and_quality(
    title: str,
    description: str,
    url: str = "",
    resume_corpus: str = "",
) -> Tuple[bool, str, float]:
    """
    Dynamically aligns job seniority against the active candidate's resume tier ('fresher', 'mid', 'executive').
    """
    t = (title or "").strip()
    d = (description or "").strip()

    tier = detect_candidate_tier(resume_corpus)
    is_junior_role = bool(JUNIOR_TITLE_PATTERNS.search(t) or JUNIOR_DESC_PATTERNS.search(d))
    is_exec_role = bool(EXEC_LEADERSHIP_PATTERNS.search(t) or EXEC_LEADERSHIP_PATTERNS.search(d[:1200]))

    if tier == "executive":
        if is_junior_role:
            return False, f"Entry-level/fresher role skipped for executive profile ('{t}')", -0.55
        if is_exec_role:
            return True, "Executive/leadership seniority match", 0.08
        return True, "Mid-to-senior role", 0.0

    if tier == "fresher":
        if is_exec_role:
            return False, f"Executive/director role skipped for fresher profile ('{t}')", -0.55
        if is_junior_role:
            return True, "Entry-level/fresher role match", 0.08
        return True, "Standard role", 0.0

    if is_junior_role or is_exec_role:
        return False, f"Seniority band mismatch for mid-career profile ('{t}')", -0.45
    return True, "Mid-career role match", 0.05
