import re
from typing import Any, Dict, List, Optional
from src.core.database import execute_query

_STOPWORDS = {
    "and", "or", "the", "for", "with", "from", "that", "this", "into", "your",
    "you", "are", "was", "were", "have", "has", "had", "will", "would", "can",
    "could", "should", "may", "might", "about", "across", "over", "under",
    "role", "team", "work", "job", "india", "pune", "bangalore", "bengaluru",
    "mumbai", "delhi", "remote", "hybrid", "full", "time", "years", "year",
    "experience", "skills", "required", "preferred", "strong", "good",
}


def derive_profile_key(candidate_name: Optional[str] = None, resume_text: str = "") -> str:
    src = (candidate_name or "").strip()
    if not src and resume_text:
        for line in resume_text.splitlines():
            clean = re.sub(r"[^A-Za-z ]+", " ", line).strip()
            words = [w for w in clean.split() if len(w) > 1]
            if 2 <= len(words) <= 4 and not any(
                k in clean.lower() for k in ("resume", "curriculum", "summary", "experience", "education", "portfolio")
            ):
                src = " ".join(words[:3])
                break
    slug = re.sub(r"[^a-z0-9]+", "_", src.lower()).strip("_")
    return slug[:40] if slug else "default_profile"


def _tokenize(text: str) -> set:
    tokens = {
        w for w in re.findall(r"[a-z0-9+#-]{3,}", (text or "").lower())
        if w not in _STOPWORDS and not w.isdigit()
    }
    return tokens


def _seniority_band(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ("intern", "internship", "trainee", "walk-in")):
        return "intern_entry"
    if any(k in t for k in ("vp", "vice president", "director", "head of", "chief", "cxo", "architect", "principal", "transformation lead")):
        return "leadership_architect"
    if any(k in t for k in ("manager", "lead", "avp", "assistant vice president")):
        return "manager_lead"
    if any(k in t for k in ("senior", "sr.", "sr ")):
        return "senior_ic"
    return "analyst_mid"


def _seniority_score(resume_band: str, job_band: str) -> float:
    if resume_band == job_band:
        return 1.0
    order = ["intern_entry", "analyst_mid", "senior_ic", "manager_lead", "leadership_architect"]
    if resume_band in order and job_band in order:
        diff = abs(order.index(resume_band) - order.index(job_band))
        if diff == 1:
            return 0.78
        if diff == 2:
            return 0.52
        return 0.30
    return 0.70


def score_job_against_profile(
    job: Dict[str, Any],
    resume_text: str,
    profile_key: str = "default_profile",
) -> float:
    title = (job.get("title") or "").strip()
    company = (job.get("company") or "").strip()
    desc = (job.get("raw_description") or "").strip()
    job_blob = f"{title} {company} {desc}".strip()

    res_tokens = _tokenize(resume_text)
    job_tokens = _tokenize(job_blob)
    if res_tokens and job_tokens:
        overlap = len(res_tokens & job_tokens)
        denom = max(6, min(len(job_tokens), 45))
        lexical_score = min(1.0, 0.35 + (overlap / denom) * 0.85)
    else:
        lexical_score = 0.65

    res_band = _seniority_band(resume_text[:1800])
    job_band = _seniority_band(f"{title} {desc[:400]}")
    band_score = _seniority_score(res_band, job_band)

    # Profile-scoped learned preferences from SQLite (approved, manual imports, rejected)
    feedback_delta = 0.0
    try:
        cols = {c["name"] for c in execute_query("PRAGMA table_info(jobs)")}
        if "profile_key" in cols:
            pos_rows = execute_query(
                """
                SELECT j.title, j.company, a.status
                FROM jobs j
                LEFT JOIN applications a ON a.job_id = j.job_id
                WHERE j.profile_key = ?
                  AND (a.status = 'approved' OR j.raw_description LIKE 'Directly imported job posting%')
                LIMIT 25
                """,
                (profile_key,),
            )
            neg_rows = execute_query(
                """
                SELECT j.title, j.company
                FROM jobs j
                JOIN applications a ON a.job_id = j.job_id
                WHERE j.profile_key = ? AND a.status = 'rejected'
                LIMIT 25
                """,
                (profile_key,),
            )
            j_low = job_blob.lower()
            t_low = title.lower()
            c_low = company.lower()

            for pr in pos_rows:
                p_comp = (pr.get("company") or "").lower().strip()
                p_title_words = [w for w in _tokenize(pr.get("title") or "") if len(w) >= 4]
                if p_comp and len(p_comp) >= 3 and p_comp in c_low:
                    feedback_delta += 0.08
                if p_title_words and sum(1 for w in p_title_words if w in t_low) >= 2:
                    feedback_delta += 0.07

            for nr in neg_rows:
                n_comp = (nr.get("company") or "").lower().strip()
                n_title_words = [w for w in _tokenize(nr.get("title") or "") if len(w) >= 4]
                if n_comp and len(n_comp) >= 3 and n_comp in c_low:
                    feedback_delta -= 0.14
                if n_title_words and sum(1 for w in n_title_words if w in t_low) >= 2:
                    feedback_delta -= 0.10

            feedback_delta = max(-0.22, min(0.20, feedback_delta))
    except Exception:
        feedback_delta = 0.0

    raw_score = (0.55 * lexical_score) + (0.25 * band_score) + 0.20 + feedback_delta
    return round(max(0.42, min(0.96, raw_score)), 2)


def fit_scorer_node(state: Dict[str, Any]) -> Dict[str, Any]:
    chunks = state.get("retrieved_chunks") or []
    resume_text = chr(10).join((c.get("content") or "") for c in chunks)[:4000]
    profile_key = state.get("profile_key") or derive_profile_key(state.get("candidate_name"), resume_text)
    jobs = list(state.get("discovered_jobs") or [])

    scored: List[Dict[str, Any]] = []
    for j in jobs:
        item = dict(j)
        score = score_job_against_profile(item, resume_text=resume_text, profile_key=profile_key)
        item["fit_score"] = score
        item["profile_key"] = profile_key
        scored.append(item)

    scored.sort(key=lambda x: x.get("fit_score", 0.0), reverse=True)
    cutoff = float(state.get("min_fit_cutoff") or 0.78)
    qualified = [j for j in scored if float(j.get("fit_score", 0.0)) >= cutoff][:2]
    if not qualified and scored:
        qualified = scored[:1]

    return {
        **state,
        "profile_key": profile_key,
        "scored_jobs": scored,
        "qualified_jobs": qualified,
    }
