import re
from pathlib import Path
from src.core.database import DEFAULT_DB_PATH, execute_query


def _resolve_active_candidate_name(db_path=DEFAULT_DB_PATH) -> str:
    """Infer the active candidate's name dynamically from indexed resume chunks or file name."""
    try:
        rows = execute_query(
            "SELECT file_name, content FROM documents ORDER BY chunk_index ASC LIMIT 5",
            db_path=db_path,
        )
    except Exception:
        rows = []

    if rows:
        first_content = (rows[0].get("content") or "").strip()
        for raw_line in first_content.splitlines():
            cleaned = re.sub(r"[^A-Za-z .'-]", " ", raw_line).strip()
            cleaned = re.sub(r"\s+", " ", cleaned)
            words = [w for w in cleaned.split() if w.isalpha()]
            if 2 <= len(words) <= 3 and all(len(w) >= 2 for w in words):
                joined = " ".join(words).lower()
                if not any(bad in joined for bad in ("senior analyst", "curriculum vitae", "resume", "summary", "experience", "objective")):
                    return " ".join(w.capitalize() for w in words)

        fname = (rows[0].get("file_name") or "").strip()
        stem_clean = re.sub(r"(?i)(resume|cv|updated|final|profile|senior|analyst|executive|gps|governance|master|project|portfolio|\d+)", " ", Path(fname).stem)
        stem_words = [w for w in re.split(r"[\s_\-]+", stem_clean) if w.isalpha() and len(w) >= 2]
        if len(stem_words) >= 2:
            return " ".join(w.capitalize() for w in stem_words[:2])

    return "Candidate"

from src.core.llm import PRIMARY_LLM_MODEL, invoke_llm
from src.graph.state import CareerPilotState


def tailor_agent_node(state: CareerPilotState) -> dict:
    """Draft or revise tailored resume section and cover letter in one grounded LLM call."""
    selected_job = state.get("selected_job") or {}
    if not selected_job:
        return {"error": "No selected_job available for tailoring."}

    chunks = state.get("retrieved_chunks") or []
    context_block = "\n".join(
        f"- [{c.get('file_name', 'doc')}]: {(c.get('content') or '')[:450]}"
        for c in chunks[:5]
    ) or "No indexed document chunks provided; rely strictly on job requirements without inventing credentials."

    feedback = (state.get("critic_feedback") or "")[:350]
    revision_note = (
        f"\nAddress this reviewer feedback concisely:\n{feedback}"
        if feedback
        else ""
    )

    job_summary = (
        f"Role: {selected_job.get('title', '')}\n"
        f"Company: {selected_job.get('company', '')}\n"
        f"Description: {(selected_job.get('raw_description') or '')[:550]}"
    )

    system_prompt = (
        "You are an executive resume and cover-letter strategist. "
        "STRICT GROUNDING RULES: "
        "1. Use ONLY facts, tools, certifications, and numbers explicitly written in Candidate Context. "
        "2. ZERO invented numbers: NEVER write any percentage (%), dollar figure, or team count unless that exact number appears in Candidate Context. "
        "3. NEVER claim the Target Job's title as the candidate's past title; frame around their actual Presales/Sales Operations & Governance leadership background. "
        "4. Write the resume summary in implied first-person executive style (no 'I' in the summary, no third-person third-party references to the candidate)."
    )

    prompt = (
        f"Target Job:\n{job_summary}\n\n"
        f"Candidate Context:\n{context_block}"
        f"{revision_note}\n\n"
        "Output using these exact delimiters:\n"
        "===RESUME===\n"
        "Executive Summary (3 lines max, implied first-person, actual background) followed by 4 concise, verifiable impact bullets (NO percentages unless in Candidate Context).\n"
        "===COVER_LETTER===\n"
        "3 short, high-impact paragraphs addressed to Hiring Manager, ending with 'Sincerely, <Candidate Full Name>'."
    )

    raw = invoke_llm(
        prompt=prompt,
        system_prompt="ATS-PLAIN-TEXT RULE: Never use Markdown formatting symbols like **, *, #, or ##. Use clean plain text and standard hyphen bullets (-). " + system_prompt,
        model=PRIMARY_LLM_MODEL,
        temperature=0.1,
        max_tokens=2500,
    ).strip()

    if "===COVER_LETTER===" in raw:
        res_part, cl_part = raw.split("===COVER_LETTER===", 1)
        resume_draft = res_part.replace("===RESUME===", "").strip()
        cover_letter_draft = cl_part.strip()
    else:
        resume_draft = raw.replace("===RESUME===", "").strip()
        cover_letter_draft = ""

    _active_candidate = _resolve_active_candidate_name()

    if cover_letter_draft:

        if re.search(r'(?im)^\s*sincerely,?.*$', cover_letter_draft):

            cover_letter_draft = re.sub(r'(?im)^\s*sincerely,?.*$', f'Sincerely, {_active_candidate}', cover_letter_draft.rstrip())

        else:

            cover_letter_draft = cover_letter_draft.rstrip() + chr(10) + chr(10) + f'Sincerely, {_active_candidate}'

    return {
        "resume_draft": resume_draft,
        "cover_letter_draft": cover_letter_draft,
    }
