"""On-demand Interview Prep Agent grounded in the active candidate's indexed documents."""

from __future__ import annotations

from src.core.database import execute_query
from src.core.llm import invoke_llm


def _fetch_candidate_context(limit: int = 18) -> str:
    """Read indexed resume and master project portfolio chunks from SQLite."""
    for table in ("documents", "document_chunks"):
        try:
            col_check = execute_query(f"PRAGMA table_info({table})")
            cols = {c["name"] for c in col_check}
            if not cols:
                continue
            fname_col = "file_name" if "file_name" in cols else ("source" if "source" in cols else None)
            if fname_col:
                rows = execute_query(
                    f"SELECT {fname_col} AS src, content FROM {table} ORDER BY rowid ASC LIMIT ?",
                    (limit,),
                )
                if rows:
                    return "\n\n".join(
                        f"[{r.get('src', 'Document')}]\n{r['content']}"
                        for r in rows
                        if r.get("content")
                    )
            else:
                rows = execute_query(f"SELECT content FROM {table} LIMIT ?", (limit,))
                if rows:
                    return "\n\n".join(r["content"] for r in rows if r.get("content"))
        except Exception:
            continue
    return ""


def generate_interview_prep(company: str, title: str, job_description: str, tailored_resume: str) -> str:
    """Generate a comprehensive, grounded interview prep kit with full spoken answers and an engagement table."""
    kb_context = _fetch_candidate_context(limit=18)
    prompt = f"""You are an executive interview strategist preparing a senior candidate for a shortlisted interview.

TARGET ROLE: {title} at {company}
JOB DESCRIPTION / ROLE NOTES:
{job_description or "Not provided"}

TAILORED PROFILE SUMMARY:
{tailored_resume}

VERIFIED CANDIDATE RESUME & MASTER PROJECT PORTFOLIO EVIDENCE:
{kb_context}

STRICT GROUNDING RULES:
- Use ONLY verified facts, tools, frameworks, certifications, and metrics explicitly present in the candidate's evidence above.
- NEVER invent years of experience, percentages, dollar figures, employers, or project names. If a metric is not in the evidence, describe the qualitative operational impact accurately without fabricating numbers.
- Write every interview answer in full, natural, confident FIRST-PERSON prose ("I designed...", "In my role...") so the candidate can speak it directly in an interview, followed by brief recall cues.

Generate a comprehensive Interview Prep Kit with these exact 5 sections:

### 1. INTERVIEWER ENGAGEMENT & POSITIONING TABLE (RESUME × PORTFOLIO × TARGET ROLE)
Build a Markdown table with 4 columns:
| Target Role Priority / Pain Point | Verified Proof Point (Resume & Master Portfolio) | High-Impact "Hook" to Keep Panel Engaged | Delivery Cue (What to Highlight) |
Include 5 to 6 rows synthesizing the strongest intersections between {company}'s role requirements and the candidate's verified leadership, governance, and hands-on AI/automation build experience.

### 2. EXECUTIVE 60-SECOND PITCH ("TELL ME ABOUT YOURSELF")
Write a complete, word-for-word 60-second spoken opening tailored specifically to {title} at {company}, connecting executive governance/operations leadership with hands-on AI solution delivery.

### 3. TOP 5 LIKELY INTERVIEW QUESTIONS — FULL SPOKEN ANSWERS & RECALL CUES
For each of the 5 questions:
- **Question:** [Role-specific question]
- **Full Model Answer (Ready to Speak):** A complete 120-160 word first-person STAR/Executive answer referencing specific verified initiatives, tools, and governance mechanisms from the Resume and Master Project Portfolio.
- **Quick Recall Bullets:** 2-3 short anchor points to glance at before answering.

### 4. OBJECTION & GAP HANDLING — FULL SPOKEN RESPONSES
Identify 2 realistic panel objections or potential gaps based on comparing the Job Description against the candidate's background, and provide a complete first-person spoken pivot response for each.

### 5. 4 STRATEGIC QUESTIONS FOR THE CANDIDATE TO ASK THE PANEL
Provide 4 sharp, executive-level questions tailored to {company} and {title}, with a 1-line note on why each question signals senior leadership maturity.
"""
    return invoke_llm(prompt)
