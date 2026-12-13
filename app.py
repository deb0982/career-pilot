
from src.core.seniority_guard import evaluate_seniority_and_quality, is_directory_job_board
from src.core.voice_coach import synthesize_interviewer_voice
import os
from pathlib import Path
import streamlit as st

from src.core.database import DEFAULT_DB_PATH, execute_query, execute_write, init_db
from src.graph.workflow import build_career_pilot_graph


def _export_ats_docx(resume_text: str, cover_text: str, company: str, title: str, app_id: int) -> bytes:
    """Build a clean, single-column ATS-compliant Word document (.docx) in memory and save to outputs."""
    import io
    import re
    from docx import Document

    def _clean(txt: str) -> str:
        txt = re.sub(r"\*\*(.*?)\*\*", r"\1", txt)
        txt = re.sub(r"^#{1,6}\s*", "", txt, flags=re.MULTILINE)
        return txt.strip()

    doc = Document()
    doc.add_heading(f"Tailored Executive Profile — {title} ({company})", level=1)
    for line in _clean(resume_text).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("- ", "• ")):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)

    doc.add_page_break()
    doc.add_heading(f"Cover Letter — {title} at {company}", level=1)
    for para in _clean(cover_text).split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    buf = io.BytesIO()
    doc.save(buf)
    docx_bytes = buf.getvalue()

    out_dir = Path("data/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"App_{app_id}_{company}_{title}")[:60]
    (out_dir / f"{safe_name}_ATS_Package.docx").write_bytes(docx_bytes)
    return docx_bytes


def _get_active_profile_info() -> tuple[str, str, list[dict]]:
    """Return (candidate_name, active_files_str, indexed_summary_rows) dynamically from SQLite."""
    import re
    for table in ("documents", "document_chunks"):
        try:
            col_check = execute_query(f"PRAGMA table_info({table})")
            cols = {c["name"] for c in col_check}
            if not cols:
                continue
            fname_col = "file_name" if "file_name" in cols else ("source" if "source" in cols else None)
            if not fname_col:
                continue
            summary = execute_query(
                f"SELECT {fname_col} AS file_name, COUNT(*) AS chunks FROM {table} GROUP BY {fname_col} ORDER BY {fname_col}"
            )
            if summary:
                files_str = ", ".join(r["file_name"] for r in summary if r.get("file_name"))
                resume_rows = [r for r in summary if "resume" in r["file_name"].lower() or "cv" in r["file_name"].lower()]
                target_file = resume_rows[0]["file_name"] if resume_rows else summary[0]["file_name"]
                first_chunk = execute_query(
                    f"SELECT content FROM {table} WHERE {fname_col} = ? ORDER BY rowid ASC LIMIT 1",
                    (target_file,),
                )
                candidate_name = "Candidate"
                if first_chunk and first_chunk[0].get("content"):
                    for line in first_chunk[0]["content"].splitlines():
                        clean_line = re.sub(r"[^A-Za-z .'-]", "", line).strip()
                        words = clean_line.split()
                        if 2 <= len(words) <= 4 and not any(k in clean_line.lower() for k in ("resume", "curriculum", "summary", "profile", "experience", "email", "phone", "portfolio", "master", "project")):
                            candidate_name = clean_line.title()
                            break
                if candidate_name == "Candidate":
                    stem_words = [w for w in re.split(r"[_\-\s]+", Path(target_file).stem) if w.isalpha() and w.lower() not in {"resume", "cv", "updated", "final", "executive", "gps", "governance", "master", "project", "portfolio"}]
                    if len(stem_words) >= 2:
                        candidate_name = " ".join(stem_words[:2]).title()
                return candidate_name, files_str, summary
        except Exception:
            continue
    return "Candidate", "None indexed yet", []

st.set_page_config(
    page_title="Career-Pilot | Autonomous Job & Governance Workbench",
    layout="wide",
)

st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            min-width: 340px !important;
            max-width: 380px !important;
            width: 345px !important;
        }
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] {
            gap: 0.35rem;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label {
            width: 100%;
            padding: 0.55rem 0.75rem;
            border-radius: 0.5rem;
            cursor: pointer;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label p {
            font-size: 1.05rem !important;
            font-weight: 500 !important;
            line-height: 1.35 !important;
            white-space: normal !important;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label:hover {
            background-color: rgba(148, 163, 184, 0.14);
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label[data-checked="true"] {
            background-color: rgba(59, 130, 246, 0.22);
            border-left: 3px solid #3B82F6;
        }
        [data-testid="stSidebar"] .stRadio [role="radiogroup"] > label[data-checked="true"] p {
            font-weight: 600 !important;
            color: #93C5FD !important;
        }

        [data-testid="stSidebar"] .stButton > button {
            text-align: left !important;
            justify-content: flex-start !important;
            font-size: 1.03rem !important;
            font-weight: 500 !important;
            padding: 0.55rem 0.85rem !important;
            border-radius: 0.5rem !important;
        }

    </style>
    """,
    unsafe_allow_html=True,
)


# --- Industry-Standard Sidebar BYOK Configuration ---
os.environ.pop("GROQ_API_KEY", None)
st.session_state.setdefault("user_groq_api_key", "")

with st.sidebar:
    st.markdown("### 🔐 API & Session")
    _entered_key = st.text_input(
        "Groq API Key",
        value=st.session_state.get("user_groq_api_key", ""),
        type="password",
        placeholder="Paste your Groq API key (gsk_...)",
        help="Kept strictly in this browser session. Never written to os.environ, disk, or shared across visitors.",
        key="sidebar_groq_api_key_input",
    )
    if _entered_key.strip():
        st.session_state["user_groq_api_key"] = _entered_key.strip()
        st.caption("🟢 Groq API key active for this session only")
    else:
        st.session_state["user_groq_api_key"] = ""
        st.caption("🟡 Paste your Groq API key (gsk_...) to run AI agents")
    st.divider()


st.markdown(
    """
    <style>
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="baseButton-primary"] {
        background-color: #2563EB !important;
        border-color: #2563EB !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover:not(:disabled),
    div.stButton > button[data-testid="baseButton-primary"]:hover:not(:disabled) {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:disabled,
    div.stButton > button[data-testid="baseButton-primary"]:disabled {
        background-color: #334155 !important;
        border-color: #475569 !important;
        color: #94A3B8 !important;
        cursor: not-allowed !important;
        opacity: 0.65 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)





def _fmt_fit_pct(val) -> str:
    try:
        num = float(val)
        pct = num * 100.0 if num <= 1.0 else num
        return f"{pct:.0f}%"
    except Exception:
        return "0%"

import re

def _get_active_candidate_name_from_db() -> str:
    """Resolve active candidate name from indexed SQLite documents."""
    try:
        rows = execute_query("SELECT file_name, content FROM documents ORDER BY chunk_index ASC LIMIT 5")
    except Exception:
        rows = []
    if not rows:
        return "Candidate"
    first_txt = (rows[0].get("content") or "").strip()
    for line in first_txt.splitlines():
        cleaned = re.sub(r"[^A-Za-z .'-]", " ", line).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        words = [w for w in cleaned.split() if w.isalpha()]
        if 2 <= len(words) <= 3 and all(len(w) >= 2 for w in words):
            low = " ".join(words).lower()
            if not any(bad in low for bad in ("senior analyst", "curriculum vitae", "resume", "summary", "experience", "objective")):
                return " ".join(w.capitalize() for w in words)
    fname = (rows[0].get("file_name") or "").strip()
    stem_clean = re.sub(r"(?i)(resume|cv|updated|final|profile|senior|analyst|executive|gps|governance|master|project|portfolio|\d+)", " ", Path(fname).stem)
    words = [w for w in re.split(r"[\s_\-]+", stem_clean) if w.isalpha() and len(w) >= 2]
    if len(words) >= 2:
        return " ".join(w.capitalize() for w in words[:2])
    return "Candidate"


def _normalize_signoff_text(text: str, candidate_name: str) -> str:
    if not text or not candidate_name or candidate_name == "Candidate":
        return text
    if re.search(r"(?im)^\s*sincerely,?.*$", text):
        return re.sub(r"(?im)^\s*sincerely,?.*$", f"Sincerely, {candidate_name}", text.rstrip())
    return text.rstrip() + chr(10) + chr(10) + f"Sincerely, {candidate_name}"


# === CAREER-PILOT UI THEME START ===
st.markdown(
    """
    <style>
    /* Night-friendly dark slate canvas without narrow center squeezing */
    .stApp {
        background-color: #0f172a;
        color: #e2e8f0;
    }

    /* Full-width layout with comfortable left/right padding */
    .block-container {
        max-width: 100% !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
    }

    h1, h2, h3, h4 {
        color: #f8fafc !important;
    }
    p, label, .stMarkdown, .stCaption {
        color: #cbd5e1;
    }

    /* Dark elevated cards */
    [data-testid="stExpander"],
    [data-testid="stForm"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #f1f5f9 !important;
        font-weight: 600 !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-left: 4px solid #14b8a6;
        border-radius: 10px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] p {
        color: #cbd5e1 !important;
    }
    .stTabs [aria-selected="true"] p,
    .stTabs [aria-selected="true"] span {
        color: #ffffff !important;
    }

    /* Welcome / status alert banner */
    [data-testid="stAlert"] {
        background-color: #064e3b !important;
        border: 1px solid #10b981 !important;
        border-radius: 10px !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] span {
        color: #ecfdf5 !important;
        font-weight: 600 !important;
    }

    /* Primary button text contrast */
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stButton > button[data-testid="baseButton-primary"] p,
    .stButton > button[data-testid="baseButton-primary"] span {
        color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
# === CAREER-PILOT UI THEME END ===



init_db(DEFAULT_DB_PATH)

def _ensure_settings_table() -> None:
    try:
        execute_write(
            "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)"
        )
    except Exception:
        pass


def _load_setting(key: str, default: str = "") -> str:
    _ensure_settings_table()
    try:
        rows = execute_query("SELECT value FROM settings WHERE key = ?", (key,)) or []
        if rows and rows[0].get("value") is not None:
            return str(rows[0]["value"])
    except Exception:
        pass
    return default


def _save_setting(key: str, value: str) -> None:
    _ensure_settings_table()
    try:
        execute_write(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP",
            (key, value),
        )
    except Exception:
        pass




st.title("Career-Pilot — Executive Application Workbench")
st.caption("Privacy-first, zero-login session-isolated LangGraph multi-agent job discovery, grounded tailoring, and human-in-the-loop review.")

_cand_name, _active_names, _indexed_rows = _get_active_profile_info()
st.success(f"Welcome, {_cand_name}  |  Active Resume & Docs: {_active_names}")

# --- Executive Pipeline Funnel Strip ---
try:
    _m_disc = (execute_query("SELECT COUNT(*) AS c FROM jobs") or [{"c": 0}])[0]["c"]
    _m_pend = (execute_query("SELECT COUNT(*) AS c FROM applications WHERE status = 'pending_review'") or [{"c": 0}])[0]["c"]
    _m_appr = (execute_query("SELECT COUNT(*) AS c FROM applications WHERE status = 'approved'") or [{"c": 0}])[0]["c"]
    _m_arch = (execute_query("SELECT COUNT(*) AS c FROM applications WHERE status = 'rejected'") or [{"c": 0}])[0]["c"]
    _fc1, _fc2, _fc3, _fc4 = st.columns(4)
    _fc1.metric("1. Discovered Leads", _m_disc)
    _fc2.metric("2. Needs Human Review", _m_pend)
    _fc3.metric("3. Approved & Prep-Ready", _m_appr)
    _fc4.metric("4. Archived / Rejected", _m_arch)
except Exception:
    pass

with st.sidebar:
    st.divider()
    st.markdown('### 🧭 Navigation')
    st.session_state.setdefault('sidebar_nav_section', '1. Run New Search & Draft')
    st.caption('Workflow order: Search & Draft → Review & Prep → Jobs & Index → Guides')
    for _idx_nav, _nav_lbl in enumerate(['1. Run New Search & Draft', '2. Human Review Queue', '3. Discovered Jobs & Index', '4. User Manual', '5. How This Tool Works']):
        _is_curr = (st.session_state['sidebar_nav_section'] == _nav_lbl)
        if st.button(
            _nav_lbl,
            key=f'nav_btn_{_idx_nav}',
            type=('primary' if _is_curr else 'secondary'),
            use_container_width=True,
        ):
            st.session_state['sidebar_nav_section'] = _nav_lbl
            st.rerun()
    _active_nav = st.session_state['sidebar_nav_section']

# ---------------------------------------------------------------------------
# TAB 1: Human-in-the-Loop Review Queue
# ---------------------------------------------------------------------------
if _active_nav == "2. Human Review Queue":
    view_choice = st.selectbox(
        "Filter applications",
        options=["Needs Review", "Approved", "Rejected", "All"],
        index=0,
    )

    base_select = """
        SELECT a.app_id, a.job_id, a.resume_path, a.cover_letter_path,
               a.critic_feedback, a.status, a.updated_at,
               j.title, j.company, j.source_url, j.fit_score, j.raw_description
        FROM applications a
        JOIN jobs j ON a.job_id = j.job_id
    """

    if view_choice == "Needs Review":
        apps = execute_query(
            base_select + " WHERE a.status IN ('pending_human_review', 'draft_needs_revision') ORDER BY a.app_id DESC"
        )
    elif view_choice == "Approved":
        apps = execute_query(
            base_select + " WHERE a.status = 'approved' ORDER BY a.app_id DESC"
        )
    elif view_choice == "Rejected":
        apps = execute_query(
            base_select + " WHERE a.status = 'rejected' ORDER BY a.app_id DESC"
        )
    else:
        apps = execute_query(base_select + " ORDER BY a.app_id DESC")

    if not apps:
        st.info(f"No applications found with status '{view_choice}'.")
    else:
        labels = [
            f"App #{row['app_id']} | {row['title']} — {row['company']} (Fit: {_fmt_fit_pct(row.get('fit_score', 0))}) [{row['status']}]"
            for row in apps
        ]
        selected_idx = st.selectbox(
            "Select an application to inspect",
            options=range(len(apps)),
            format_func=lambda i: labels[i],
        )
        app_row = apps[selected_idx]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Application ID", f"#{app_row['app_id']}")
        c2.metric("Company", app_row["company"])
        c3.metric("Fit Score", _fmt_fit_pct(app_row.get("fit_score", 0)))
        c4.metric("Current Status", app_row["status"])

        if app_row.get("source_url"):
            st.markdown(f"**Job Posting URL:** [{app_row['source_url']}]({app_row['source_url']})")

        with st.expander("Job Description & Critic Audit Notes", expanded=False):
            st.markdown("**Job Snippet / Description:**")
            st.write(app_row.get("raw_description") or "N/A")
            st.markdown("**Critic Agent Feedback:**")
            st.code(app_row.get("critic_feedback") or "No feedback recorded.")

        res_path = Path(app_row["resume_path"]) if app_row.get("resume_path") else None
        cl_path = Path(app_row["cover_letter_path"]) if app_row.get("cover_letter_path") else None

        res_text = res_path.read_text(encoding="utf-8") if (res_path and res_path.exists()) else ""
        cl_text = cl_path.read_text(encoding="utf-8") if (cl_path and cl_path.exists()) else ""
        cl_text = _normalize_signoff_text(cl_text, _get_active_candidate_name_from_db())

        col_res, col_cl = st.columns(2)
        with col_res:
            edited_resume = st.text_area(
                "Tailored Resume Section (Editable Markdown)",
                value=res_text,
                height=380,
                key=f"res_{app_row['app_id']}",
            )
        with col_cl:
            edited_cl = st.text_area(
                "Tailored Cover Letter (Editable Markdown)",
                value=cl_text,
                height=380,
                key=f"cl_{app_row['app_id']}",
            )

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Save Edits to Disk", key=f"save_{app_row['app_id']}", use_container_width=True):
                if res_path:
                    res_path.parent.mkdir(parents=True, exist_ok=True)
                    res_path.write_text(edited_resume, encoding="utf-8")
                if cl_path:
                    cl_path.parent.mkdir(parents=True, exist_ok=True)
                    cl_path.write_text(edited_cl, encoding="utf-8")
                execute_write(
                    "UPDATE applications SET updated_at = CURRENT_TIMESTAMP WHERE app_id = ?",
                    (app_row["app_id"],),
                )
                st.success("Saved updated drafts to disk.")

        with b2:
            if app_row["status"] == "approved":
                docx_data = _export_ats_docx(
                    edited_resume,
                    edited_cl,
                    app_row["company"],
                    app_row["title"],
                    app_row["app_id"],
                )
                st.download_button(
                    label="Download ATS-Compliant Word Package (.docx)",
                    data=docx_data,
                    file_name=f"CareerPilot_App_{app_row["app_id"]}_{app_row['company']}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    use_container_width=True,
                )

            if st.button("Approve Application", type="primary", key=f"approve_{app_row['app_id']}", use_container_width=True):
                if res_path:
                    res_path.write_text(edited_resume, encoding="utf-8")
                if cl_path:
                    cl_path.write_text(edited_cl, encoding="utf-8")
                execute_write(
                    "UPDATE applications SET status = 'approved', updated_at = CURRENT_TIMESTAMP WHERE app_id = ?",
                    (app_row["app_id"],),
                )
                execute_write(
                    "UPDATE jobs SET status = 'approved' WHERE job_id = ?",
                    (app_row["job_id"],),
                )
                st.success(f"Application #{app_row['app_id']} marked as APPROVED.")
                st.rerun()


        if app_row["status"] == "approved":
            st.divider()
            st.markdown("#### Interview Preparation Coach (Shortlisted Stage)")
            prep_file = Path("data/outputs") / f"Interview_Prep_App_{app_row['app_id']}.txt"
            if st.button("Generate Interview Prep Kit", key=f"prep_btn_{app_row['app_id']}", use_container_width=True):
                from src.agents.interview_coach import generate_interview_prep
                with st.spinner("Generating role-specific interview prep kit grounded in your resume..."):
                    jd_rows = execute_query("SELECT * FROM jobs WHERE job_id = ?", (app_row["job_id"],))
                    jd_row = jd_rows[0] if jd_rows else {}
                    jd_text = next(
                        (str(jd_row[k]) for k in ("description", "raw_description", "jd_text", "snippet", "summary", "details") if jd_row.get(k)),
                        "",
                    )
                    prep_output = generate_interview_prep(
                        app_row["company"],
                        app_row["title"],
                        jd_text,
                        edited_resume,
                    )
                    prep_file.parent.mkdir(parents=True, exist_ok=True)
                    prep_file.write_text(prep_output, encoding="utf-8")
                st.success("Interview Prep Kit generated!")

            if prep_file.exists():
                prep_content = prep_file.read_text(encoding="utf-8")
                st.text_area(
                    "Tailored Interview Prep Kit (Questions, STAR Talking Points & Panel Questions)",
                    value=prep_content,
                    height=340,
                    key=f"prep_view_{app_row['app_id']}",
                )
                st.download_button(
                    label="Download Interview Prep Kit (.txt)",
                    data=prep_content.encode("utf-8"),
                    file_name=f"Interview_Prep_{app_row['company']}_{app_row['app_id']}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

            st.markdown("##### 🎙️ Live Conversational Voice Mock Interview (Whisper STT + Kokoro TTS)")
            st.caption(
                f"Role-locked to **{app_row['title']}** at **{app_row['company']}**. "
                "Speak your answer into the mic (transcribed by Whisper), get executive coaching feedback, and hear the interviewer's next question via Kokoro."
            )

            _app_voice_key = f"voice_history_app_{app_row['app_id']}"
            _app_audio_key = f"voice_audio_app_{app_row['app_id']}"
            st.session_state.setdefault(_app_voice_key, [])

            _vcol1, _vcol2 = st.columns([2, 1])
            with _vcol1:
                _kokoro_voice = st.selectbox(
                    "Interviewer Voice (Kokoro-82M)",
                    options=["af_bella", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george"],
                    index=0,
                    key=f"kokoro_voice_{app_row['app_id']}",
                )
            with _vcol2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                if st.button("🔄 Start / Reset Voice Session", key=f"reset_voice_{app_row['app_id']}", use_container_width=True):
                    st.session_state[_app_voice_key] = []
                    st.session_state.pop(_app_audio_key, None)
                    st.rerun()

            if not st.session_state[_app_voice_key]:
                _opening_q = (
                    f"Welcome! Thank you for interviewing for the {app_row['title']} role at {app_row['company']}. "
                    f"To start, could you walk me through your background and the specific leadership impact that makes you a strong fit here?"
                )
                st.session_state[_app_voice_key].append({"role": "interviewer", "content": _opening_q})
                _aud_bytes, _aud_mime, _tts_engine = synthesize_interviewer_voice(_opening_q, voice=_kokoro_voice)
                if _aud_bytes:
                    st.session_state[_app_audio_key] = (_aud_bytes, _aud_mime, _tts_engine)

            for _turn in st.session_state[_app_voice_key]:
                if _turn["role"] == "interviewer":
                    st.markdown(f"**🧑‍💼 Interviewer:** {_turn['content']}")
                else:
                    st.markdown(f"**🗣️ You:** {_turn['content']}")
                    if _turn.get("feedback"):
                        st.info(f"**Coach Score ({_turn.get('score', 'N/A')}):** {_turn['feedback']}")

            if st.session_state.get(_app_audio_key):
                _ab, _am, _te = st.session_state[_app_audio_key]
                st.caption(f"Voice Engine: {_te}")
                st.audio(_ab, format=_am, autoplay=True)

            _spoken_audio = st.audio_input(
                "Record your spoken answer (click mic to start/stop)",
                key=f"mic_input_{app_row['app_id']}",
            )
            _typed_override = st.text_input(
                "Or type your response if testing without a microphone",
                placeholder="Type your answer and click Submit Answer...",
                key=f"typed_fallback_{app_row['app_id']}",
            )

            if st.button("Submit Answer & Hear Next Question", type="primary", key=f"submit_voice_{app_row['app_id']}"):
                from src.core.voice_coach import transcribe_audio_whisper, evaluate_and_advance_interview
                _candidate_reply = ""
                _stt_used = ""
                if _spoken_audio is not None:
                    _candidate_reply, _stt_used = transcribe_audio_whisper(_spoken_audio.getvalue(), filename="answer.wav")
                if not _candidate_reply and _typed_override.strip():
                    _candidate_reply = _typed_override.strip()
                    _stt_used = "Text Input"

                if not _candidate_reply:
                    st.warning(f"No speech detected ({_stt_used}). Please record your voice or type a response.")
                else:
                    _jd_rows_v = execute_query("SELECT * FROM jobs WHERE job_id = ?", (app_row["job_id"],))
                    _jd_row_v = _jd_rows_v[0] if _jd_rows_v else {}
                    _jd_text_v = next(
                        (str(_jd_row_v[k]) for k in ("description", "raw_description", "jd_text", "snippet", "summary", "details") if _jd_row_v.get(k)),
                        "",
                    )
                    _verified_resume_ctx = edited_resume
                    try:
                        _src_chunks = execute_query('SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 12')
                        _joined = (chr(10)*2).join(r['content'] for r in _src_chunks if r.get('content')).strip()
                        if _joined: _verified_resume_ctx = _joined
                    except Exception: pass
                    _eval = evaluate_and_advance_interview(
                        job_title=app_row["title"],
                        company=app_row["company"],
                        job_description=_jd_text_v,
                        resume_context=_verified_resume_ctx,
                        history=st.session_state[_app_voice_key],
                        candidate_answer=_candidate_reply,
                    )
                    st.session_state[_app_voice_key].append({
                        "role": "candidate",
                        "content": _candidate_reply,
                        "feedback": _eval["feedback"],
                        "score": _eval["score"],
                    })
                    st.session_state[_app_voice_key].append({
                        "role": "interviewer",
                        "content": _eval["next_question"],
                    })
                    _next_aud, _next_mime, _next_engine = synthesize_interviewer_voice(_eval["next_question"], voice=_kokoro_voice)
                    if _next_aud:
                        st.session_state[_app_audio_key] = (_next_aud, _next_mime, _next_engine)
                    st.rerun()
        with b3:
            if st.button("Reject / Archive", key=f"reject_{app_row['app_id']}", use_container_width=True):
                execute_write(
                    "UPDATE applications SET status = 'rejected', updated_at = CURRENT_TIMESTAMP WHERE app_id = ?",
                    (app_row["app_id"],),
                )
                execute_write(
                    "UPDATE jobs SET status = 'rejected' WHERE job_id = ?",
                    (app_row["job_id"],),
                )
                st.warning(f"Application #{app_row['app_id']} marked as REJECTED.")
                st.rerun()

        _confirm_del = st.checkbox(
            "Confirm permanent deletion of this posting",
            value=False,
            key=f"confirm_del_{app_row['app_id']}",
        )
        if st.button(
            "Delete Posting",
            key=f"delete_post_{app_row['app_id']}",
            type="secondary",
            disabled=not _confirm_del,
            use_container_width=True,
        ):
            for _child_tbl, _col in [
                ("application_logs", "app_id"),
                ("interview_prep", "app_id"),
                ("applications", "app_id"),
                ("jobs", "job_id"),
            ]:
                _val = app_row["app_id"] if _col == "app_id" else app_row["job_id"]
                try:
                    execute_write(f"DELETE FROM {_child_tbl} WHERE {_col} = ?", (_val,))
                except Exception:
                    pass
            st.success(f"Deleted posting '{app_row.get('title', 'Role')}' (App #{app_row['app_id']}).")
            st.rerun()

# ---------------------------------------------------------------------------
# TAB 2: Run New Search & Draft
# ---------------------------------------------------------------------------
if _active_nav == "1. Run New Search & Draft":
    with st.expander("Manage Active Resume & Indexed Knowledge Base", expanded=(_active_names == "None indexed yet")):
        if _indexed_rows:
            st.caption("Currently Indexed Documents:")
            st.dataframe(_indexed_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No documents indexed yet. Upload your resume below to activate your profile.")

        uploaded_files = st.file_uploader(
            "Switch Profile: Drop a resume (and optional project portfolio) in .docx or .pdf format",
            type=["docx", "pdf"],
            accept_multiple_files=True,
            key="landing_profile_uploader",
        )
        if st.button("Activate This Resume (Clean Slate)", type="secondary", use_container_width=True):
            if not uploaded_files:
                st.warning("Please upload at least one .docx or .pdf file first.")
            else:
                import shutil
                from src.core.ingestion import sync_raw_resumes

                for folder_rel in ("data/raw", "data/raw_resumes"):
                    d = Path(folder_rel)
                    d.mkdir(parents=True, exist_ok=True)
                    for item in d.iterdir():
                        if item.is_dir():
                            shutil.rmtree(item, ignore_errors=True)
                        elif item.is_file():
                            item.unlink()

                outputs_dir = Path("data/outputs")
                if outputs_dir.exists():
                    for prep_f in outputs_dir.glob("Interview_Prep_*.txt"):
                        try:
                            prep_f.unlink()
                        except Exception:
                            pass

                raw_dir = Path("data/raw")
                saved_names = []
                for f in uploaded_files:
                    (raw_dir / f.name).write_bytes(f.getbuffer())
                    saved_names.append(f.name)

                for tbl in ("documents", "document_chunks", "applications", "jobs"):
                    try:
                        execute_write(f"DELETE FROM {tbl}")
                    except Exception:
                        pass

                sync_raw_resumes(raw_dir=raw_dir)
                st.success(f"Activated clean slate for: {', '.join(saved_names)}")
                st.rerun()

    st.subheader("Trigger Autonomous Discovery & Tailoring Run")
    st.caption("Powered by fast Cloud LLM inference (~15–30 seconds per end-to-end run).")

    _saved_role = _load_setting("last_role_focus", "")
    target_query = st.text_input(
        "Optional Role Focus (leave blank to auto-match roles from your indexed resume)",
        value=_saved_role,
    )
    _saved_loc = _load_setting("last_location", "India")
    target_location = st.text_input(
        "Target Location (e.g., India, Bangalore, Pune, Hyderabad, Remote)",
        value=_saved_loc,
    )
    _saved_portals = _load_setting("last_portals", "")
    portals_raw = st.text_input(
        "Optional Specific Companies (leave blank to scout everywhere across your location & profile)",
        value=_saved_portals,
    )

    min_fit_cutoff = st.slider("Minimum Fit Score Cutoff (0.78 = 78% Match Threshold)", min_value=0.50, max_value=0.95, value=0.78, step=0.02)
    _active_doc_check = execute_query("SELECT COUNT(*) AS cnt FROM documents")
    _has_active_resume = bool(_active_doc_check and (_active_doc_check[0].get("cnt") or 0) > 0)
    if not _has_active_resume:
        st.info("Activate a resume in 'Manage Active Resume & Indexed Knowledge Base' above to enable the pipeline.")
    if not bool(st.session_state.get("user_groq_api_key")):
        st.warning("Enter your Groq API key in the left sidebar ('API & Session') to run AI discovery and tailoring.")
    if st.button("Run Career-Pilot Pipeline", type="primary", disabled=(not _has_active_resume or not bool(st.session_state.get("user_groq_api_key")))):
        _save_setting("last_role_focus", target_query.strip())
        _save_setting("last_location", target_location.strip() or "India")
        _save_setting("last_portals", portals_raw.strip())
        portals = [p.strip() for p in portals_raw.split(",") if p.strip()]
        initial_state = {
            "target_query": target_query.strip(),
            "target_location": target_location.strip() or "India",
            "target_portals": portals,
            "execution_mode": "draft_only",
            "submission_approved": False,
        }
        with st.spinner("Running Job Scout -> Fit Scorer -> Context Retriever -> Tailor Agent -> Critic -> Persistence..."):
            graph = build_career_pilot_graph()
            final_state = graph.invoke(initial_state, config={"recursion_limit": 25})

        if final_state.get("error"):
            st.error(f"Workflow error: {final_state['error']}")
        else:
            saved = final_state.get("saved_application") or {}
            st.success(
                f"Run complete! Saved Application #{saved.get('app_id')} "
                f"(Critic Approved: {final_state.get('critic_approved')}). "
                "Switch to '2. Human Review Queue' to inspect and approve."
            )

# ---------------------------------------------------------------------------
# TAB 3: Discovered Jobs & Knowledge Base
# ---------------------------------------------------------------------------


if _active_nav == "3. Discovered Jobs & Index":
    doc_stats = execute_query(
        "SELECT file_name, COUNT(*) AS chunks FROM documents GROUP BY file_name"
    )
    st.subheader("Indexed Knowledge Base")
    if doc_stats:
        st.dataframe(doc_stats, use_container_width=True)
    else:
        st.warning("No documents indexed yet. Run ingestion first.")

    def _compute_grounded_fit_score(title: str, company: str, desc: str, resume_corpus: str, url: str = "") -> float:
        if is_directory_job_board(title, desc, url):
            return -1.0
        _is_senior_ok, _guard_reason, _adj = evaluate_seniority_and_quality(title, desc, url, resume_corpus)
        if not _is_senior_ok:
            return 0.25
        """Compute differentiated 0.45-0.96 fit score from resume keyword/domain overlap + seniority signals."""
        if not resume_corpus.strip():
            return 0.72
        _stop = {
            "the", "and", "for", "with", "from", "that", "this", "will", "have", "are", "you",
            "our", "role", "team", "work", "years", "experience", "management", "business",
            "solutions", "across", "skills", "ability", "strong", "including", "within", "new",
        }
        _res_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}", resume_corpus.lower())) - _stop
        _title_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}", (title or "").lower())) - _stop
        _job_tokens = set(re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{2,}", f"{title} {company} {desc}".lower())) - _stop
        if not _job_tokens:
            return 0.68
        _title_overlap = len(_title_tokens & _res_tokens) / max(1, len(_title_tokens))
        _body_overlap = len(_job_tokens & _res_tokens) / max(1, min(len(_job_tokens), 45))
        _exec_terms = {"director", "head", "vp", "vice", "lead", "principal", "transformation", "governance", "presales", "ai", "operations", "strategy"}
        _exec_boost = 0.05 if (_title_tokens & _exec_terms) else 0.0
        _raw = 0.48 + (0.28 * _title_overlap) + (0.22 * _body_overlap) + _exec_boost
        return round(min(0.96, max(0.45, _raw)), 3)

    _hcol1, _hcol2 = st.columns([3, 1])
    with _hcol1:
        st.subheader("Discovered & Scored Jobs")
    with _hcol2:
        st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
        _force_rescore = st.button("🔄 Re-Score All Jobs", key="rescore_all_jobs_btn", use_container_width=True)

    all_jobs = execute_query(
        """
        SELECT j.*, COALESCE(a.status, j.status, 'discovered') AS live_status
        FROM jobs j
        LEFT JOIN applications a ON a.job_id = j.job_id
        ORDER BY j.job_id DESC
        """
    )
    if all_jobs:
        _doc_rows_s = execute_query("SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 25")
        _resume_corpus_s = " ".join((d.get("content") or "") for d in _doc_rows_s)

        # Auto-recalculate uniform 0.75 placeholder scores (or all scores when Re-Score is clicked)
        _updated_any = False
        for _jr in all_jobs:
            _cur_sc = float(_jr.get("fit_score") or 0.0)
            if _force_rescore or abs(_cur_sc - 0.75) < 1e-4 or _cur_sc == 0.0:
                _jd_blob = next(
                    (str(_jr[k]) for k in ("description", "raw_description", "jd_text", "snippet", "summary", "details") if _jr.get(k)),
                    "",
                )
                _new_sc = _compute_grounded_fit_score(_jr.get("title", ""), _jr.get("company", ""), _jd_blob, _resume_corpus_s, _jr.get("source_url", ""))
                execute_write("UPDATE jobs SET fit_score = ? WHERE job_id = ?", (_new_sc, _jr["job_id"]))
                _jr["fit_score"] = _new_sc
                _updated_any = True

        if _force_rescore and _updated_any:
            st.success("Re-scored all discovered jobs against your active indexed resume!")

        _display_jobs = []
        for _row_num, _jr in enumerate(all_jobs, start=1):
            _url_val = (_jr.get("source_url") or _jr.get("url") or "").strip()
            _display_jobs.append({
                "#": _row_num,
                "Title": _jr.get("title"),
                "Company": _jr.get("company"),
                "Fit Score": "N/A (Job Board)" if float(_jr.get("fit_score") or 0) < 0 else _fmt_fit_pct(_jr.get("fit_score", 0)),
                "Status": str(_jr.get("live_status") or "discovered").upper(),
                "Job Posting": _url_val if _url_val.startswith("http") else None,
                "Discovered": _jr.get("discovered_at"),
            })

        st.dataframe(
            _display_jobs,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Job Posting": st.column_config.LinkColumn(
                    "Job Posting",
                    help="Click to open the original job posting in a new tab",
                    display_text="Open Posting ↗",
                ),
            },
        )

        # Direct 1-Click Job Opener & Quick Preview Bar
        _inspect_labels = [
            f"Job #{r['job_id']} | {r.get('title')} — {r.get('company')} ({'N/A (Job Board)' if float(r.get('fit_score') or 0) < 0 else _fmt_fit_pct(r.get('fit_score', 0))})"
            for r in all_jobs
        ]
        _icol1, _icol2 = st.columns([3, 1])
        with _icol1:
            _picked_inspect = st.selectbox(
                "Inspect or Open a Discovered Job Posting",
                _inspect_labels,
                key="tab3_inspect_job_select",
            )
        _insp_row = all_jobs[_inspect_labels.index(_picked_inspect)]
        _insp_url = (_insp_row.get("source_url") or _insp_row.get("url") or "").strip()
        with _icol2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if _insp_url.startswith("http"):
                st.link_button("🔗 Open Posting", url=_insp_url, use_container_width=True)
            else:
                st.button("No URL Saved", disabled=True, use_container_width=True)

        if _insp_url:
            st.caption(f"Direct URL: `{_insp_url}`")


            st.subheader("Add Specific Job Posting URLs Directly")
            _raw_urls = st.text_area(
                "Paste one or more job posting URLs (one per line)",
                placeholder="https://www.linkedin.com/jobs/view/4490722166/\nhttps://www.linkedin.com/jobs/view/4493495979/",
                height=85,
                key="manual_job_urls_input",
            )
            _m_col1, _m_col2 = st.columns(2)
            _manual_title = _m_col1.text_input("Optional Role Title Override", placeholder="e.g., AI & Engineering Transformation Lead, Director", key="manual_job_title_input")
            _manual_company = _m_col2.text_input("Optional Company Name Override", placeholder="e.g., Deutsche Bank", key="manual_job_company_input")
            _manual_jd = st.text_area("Optional Job Description / Notes", placeholder="Paste role summary or key requirements if helpful", height=70, key="manual_job_jd_input")
            _auto_draft_manual = st.checkbox("Also draft tailored resume & cover letter into Human Review Queue immediately", value=True, key="manual_auto_draft")

            if st.button("Import Job URL(s)", type="secondary", key="manual_import_urls_btn"):
                _urls_clean = [u.strip() for u in (_raw_urls or "").splitlines() if u.strip().startswith(("http://", "https://"))]
                if not _urls_clean:
                    st.warning("Please paste at least one valid http:// or https:// job URL.")
                else:
                    from urllib.parse import urlparse
                    _job_cols = {c["name"] for c in execute_query("PRAGMA table_info(jobs)")}
                    _cand_now = _get_active_candidate_name_from_db()
                    from src.agents.fit_scorer import derive_profile_key, score_job_against_profile
                    _active_pkey = derive_profile_key(_cand_now)
                    _pk_chunks = execute_query("SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 8")
                    _pk_resume_txt = chr(10).join((r.get("content") or "") for r in _pk_chunks)[:3500]
                    _imported_ids = []
                    for _u in _urls_clean:
                        _parsed = urlparse(_u)
                        _host = _parsed.netloc.lower().removeprefix("www.")
                        _parts = [p for p in _host.split(".") if p not in {"in", "uk", "de", "dk", "com", "co", "org", "net", "linkedin", "jobs", "careers", "myworkdayjobs", "greenhouse", "lever", "smartrecruiters"}]
                        _inf_comp = _manual_company.strip() or (_parts[0].replace("-", " ").title() if _parts else "Target Employer")
                        _slug_words = [w for w in re.split(r"[-_/]+", _parsed.path) if w and not w.isdigit() and w.lower() not in {"jobs", "view", "job", "en", "us"}]
                        _inf_title = _manual_title.strip() or (" ".join(_slug_words[-3:]).title() if _slug_words else "Target Role Opportunity")
                        _desc = _manual_jd.strip() or f"Directly imported job posting from {_u} for {_inf_title} at {_inf_comp}."

                        _existing = execute_query("SELECT job_id FROM jobs WHERE LOWER(source_url) = LOWER(?)", (_u,))
                        if _existing:
                            _jid = _existing[0]["job_id"]
                        else:
                            _j_cols = ["title", "company", "source_url"]
                            _j_vals = [_inf_title[:120], _inf_comp[:80], _u]
                            if "raw_description" in _job_cols:
                                _j_cols.append("raw_description")
                                _j_vals.append(_desc[:1000])
                            if "fit_score" in _job_cols:
                                _j_cols.append("fit_score")
                                _j_vals.append(score_job_against_profile({"title": _inf_title, "company": _inf_comp, "raw_description": _desc}, _pk_resume_txt, _active_pkey))
                            if "status" in _job_cols:
                                _j_cols.append("status")
                                _j_vals.append("scored")
                            if "profile_key" in _job_cols:
                                _j_cols.append("profile_key")
                                _j_vals.append(_active_pkey)
                            _ph = ", ".join("?" for _ in _j_vals)
                            execute_write(f"INSERT INTO jobs ({', '.join(_j_cols)}) VALUES ({_ph})", tuple(_j_vals))
                            _created = execute_query("SELECT job_id FROM jobs WHERE LOWER(source_url) = LOWER(?)", (_u,))
                            _jid = _created[0]["job_id"] if _created else None
                        if _jid is not None:
                            _imported_ids.append((_jid, _inf_title, _inf_comp, _u, _desc))

                    if _auto_draft_manual and _imported_ids:
                        _d_rows = execute_query("SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 8")
                        _d_ctx = chr(10).join((r.get("content") or "") for r in _d_rows)[:3000]
                        _out_dir = Path("data/outputs")
                        _out_dir.mkdir(parents=True, exist_ok=True)
                        _app_cols = {c["name"] for c in execute_query("PRAGMA table_info(applications)")}
                        for _jid, _t, _c, _u, _desc in _imported_ids:
                            _res_txt = ""
                            _cl_txt = ""
                            try:
                                from src.agents.tailor_agent import tailor_agent_node
                                _st_out = tailor_agent_node({
                                    "selected_job": {"job_id": _jid, "title": _t, "company": _c, "source_url": _u, "raw_description": _desc, "fit_score": 0.85},
                                    "retrieved_chunks": [{"content": r.get("content", "")} for r in _d_rows[:5]],
                                }) or {}
                                _res_txt = _st_out.get("resume_draft") or ""
                                _cl_txt = _st_out.get("cover_letter_draft") or ""
                            except Exception:
                                pass
                            if not _res_txt:
                                _res_txt = f"### Tailored Summary for {_t} ({_c})\n\n{_d_ctx[:1200]}"
                            if not _cl_txt:
                                _cl_txt = f"Dear Hiring Manager,\n\nI am writing to express my interest in the {_t} opportunity at {_c}.\n\nSincerely, {_cand_now}"
                            _cl_txt = _normalize_signoff_text(_cl_txt, _cand_now)
                            _slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{_c}_{_jid}").strip("_")
                            _rp = _out_dir / f"{_slug}_resume.md"
                            _cp = _out_dir / f"{_slug}_cover_letter.md"
                            _rp.write_text(_res_txt, encoding="utf-8")
                            _cp.write_text(_cl_txt, encoding="utf-8")
                            if {"job_id", "resume_path", "cover_letter_path"}.issubset(_app_cols):
                                _ac = ["job_id", "resume_path", "cover_letter_path"]
                                _av = [_jid, str(_rp), str(_cp)]
                                if "status" in _app_cols:
                                    _ac.append("status")
                                    _av.append("pending_review")
                                if "critic_feedback" in _app_cols:
                                    _ac.append("critic_feedback")
                                    _av.append(f"Imported directly for {_cand_now}.")
                                execute_write(f"INSERT INTO applications ({', '.join(_ac)}) VALUES ({', '.join('?' for _ in _av)})", tuple(_av))

                    st.success(f"Imported {len(_imported_ids)} job URL(s) into Discovered & Scored Jobs!")
                    st.rerun()

            st.subheader("Draft Application for Any Discovered Job")

            _job_options = {
                f"Job #{j['job_id']} | {j.get('title', 'Role')} — {j.get('company', 'Employer')} ({_fmt_fit_pct(j.get('fit_score', 0))})": j
                for j in all_jobs
            }
            _selected_job_label = st.selectbox(
                "Select a discovered job to draft & add to Human Review Queue",
                list(_job_options.keys()),
                key="on_demand_job_select",
            )
            if st.button("Draft Selected Job into Review Queue", type="primary", key="on_demand_draft_btn"):
                _picked = _job_options[_selected_job_label]
                _cand = _get_active_candidate_name_from_db()
                _chunks_rows = execute_query("SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 8")
                _ctx_text = chr(10).join((r.get("content") or "") for r in _chunks_rows)[:3000]

                _res_draft = ""
                _cl_draft = ""
                try:
                    from src.agents.tailor_agent import tailor_agent_node
                    _full_job_rows = execute_query(
                        "SELECT job_id, title, company, source_url, fit_score, raw_description FROM jobs WHERE job_id = ?",
                        (_picked["job_id"],),
                    )
                    _job_payload = _full_job_rows[0] if _full_job_rows else _picked
                    _out = tailor_agent_node({
                        "selected_job": _job_payload,
                        "retrieved_chunks": [{"content": r.get("content", "")} for r in _chunks_rows[:5]],
                    }) or {}
                    _res_draft = _out.get("resume_draft") or ""
                    _cl_draft = _out.get("cover_letter_draft") or ""
                except Exception:
                    pass

                if not _res_draft:
                    _res_draft = (
                        f"### Tailored Summary for {_picked.get('title', 'Target Role')}\n"
                        f"Aligned with {_picked.get('company', 'Target Organization')} using active resume evidence.\n\n"
                        f"{_ctx_text[:1200]}"
                    )
                if not _cl_draft:
                    _cl_draft = (
                        f"Dear Hiring Manager,\n\n"
                        f"I am writing to express my interest in the {_picked.get('title', 'open')} opportunity "
                        f"at {_picked.get('company', 'your organization')}, bringing hands-on experience in operations, "
                        f"reconciliations, reporting, and process controls.\n\n"
                        f"Sincerely, {_cand}"
                    )
                _cl_draft = _normalize_signoff_text(_cl_draft, _cand)

                _out_dir = Path("data/outputs")
                _out_dir.mkdir(parents=True, exist_ok=True)
                _slug = re.sub(r"[^A-Za-z0-9]+", "_", f"{_picked.get('company', 'job')}_{_picked['job_id']}").strip("_")
                _res_path = _out_dir / f"{_slug}_resume.md"
                _cl_path = _out_dir / f"{_slug}_cover_letter.md"
                _res_path.write_text(_res_draft, encoding="utf-8")
                _cl_path.write_text(_cl_draft, encoding="utf-8")

                _app_cols = {c["name"] for c in execute_query("PRAGMA table_info(applications)")}
                _ins_cols = ["job_id", "resume_path", "cover_letter_path"]
                _ins_vals = [_picked["job_id"], str(_res_path), str(_cl_path)]
                if "status" in _app_cols:
                    _ins_cols.append("status")
                    _ins_vals.append("pending_review")
                if "critic_feedback" in _app_cols:
                    _ins_cols.append("critic_feedback")
                    _ins_vals.append(f"On-demand draft created for {_cand}.")
                _ph = ", ".join("?" for _ in _ins_vals)
                execute_write(
                    f"INSERT INTO applications ({', '.join(_ins_cols)}) VALUES ({_ph})",
                    tuple(_ins_vals),
                )
                st.success(f"Drafted Job #{_picked['job_id']} ({_picked.get('title')}) into Human Review Queue for {_cand}!")
                st.rerun()
    else:
        st.info("No jobs recorded in SQLite yet.")


if _active_nav == "4. User Manual":
    st.markdown("""
### Career-Pilot — Beginner's Step-by-Step Guide

### Quick Start: Your First Application in 4 Steps
1. **Load Your Resume:** Open **1. Run New Search & Draft**, click **Manage Active Resume & Indexed Knowledge Base**, upload your `.pdf` or `.docx` resume, and click **Activate This Resume (Clean Slate)**.
2. **Set Your Target:** Enter your **Target Location** (e.g., `Pune`, `Bangalore`, or `Remote`). Leave *Optional Role Focus* blank to let the app match roles from your resume automatically.
3. **Run the Search:** Click **Run Career-Pilot Pipeline** and wait ~15–20 seconds while the app finds live jobs, scores how well they match your resume, and writes your first tailored resume summary and cover letter.
4. **Review & Download:** Switch to **2. Human Review Queue**, review or edit the draft, click **Download ATS-Compliant Word Package (.docx)**, and click **Approve Application** once you're happy with it.

---

### What Each Tab Does

#### 1. Run New Search & Draft (Start Here)
* **Switch or Update Candidate Profile:** Expand **Manage Active Resume & Indexed Knowledge Base** at the top. Upload one person's resume (plus an optional project portfolio) and click **Activate This Resume (Clean Slate)**. *Tip: Always use Clean Slate when switching between two different candidates so old resumes and jobs are completely cleared.*
* **Search Filters:**
  * **Optional Role Focus:** Type a specific job title (e.g., *Investment Banking Operations* or *AI Governance*) or leave blank to auto-detect from your resume.
  * **Target Location:** City, country, or `Remote`.
  * **Specific Companies (Optional):** Comma-separated list of companies you want to prioritize, or leave blank to search across all employers.
  * **Minimum Fit Score Cutoff:** Sets the minimum match threshold (`50%`–`95%`) required for automatic drafting. Lower it if you want more drafts generated automatically.

#### 2. Human Review Queue (Edit, Export & Interview Prep)
* **Inspecting Drafts (`Needs Review`):** Select an application from the top dropdown. Click the **Job Posting URL** to verify the live listing on the company website before applying.
* **Understanding Quality Notes:** Expand **Job Description & Critic Audit Notes** to see the original job summary and automated fact-check notes verifying that no unverified claims were added to your resume. Even if a draft shows `draft_needs_revision`, you can edit the text directly and approve it yourself.
* **Editing & Exporting:** Edit the **Tailored Resume Section** or **Tailored Cover Letter** right in the text boxes, click **Save Edits to Disk**, and download your ready-to-submit `.docx` file.
* **Unlocking the Interview Coach (`Approved`):** Once you click **Approve Application**, switch the top filter from *Needs Review* to **Approved**. Scroll to the bottom and click **Generate Interview Prep Kit** to get a 60-second elevator pitch, ready-to-speak STAR answers, and smart questions to ask your interviewer.

#### 3. Discovered Jobs & Index (All Found Leads)
* **See Every Job Found:** Even when only the top 1–2 matches are drafted automatically, **every** job found during your search is saved here with its **Fit Score (%)** and direct application link.
* **Draft Any Job on Demand:** Spot a role in the table that you want to apply for? Pick it from the **Select a discovered job to draft & add to Human Review Queue** dropdown below the table and click **Draft Selected Job into Review Queue**—it will appear in Tab 2 immediately.

---

### Good to Know (Daily Allowance & Privacy)
* **Local & Private:** Your resumes, edits, and drafts stay on your own computer. Career-Pilot never submits an application automatically—you always review and apply yourself.
* **Daily Usage Limit:** You can run roughly **35–40 full job searches** (or Interview Prep Kits) per day under the free AI usage allowance. If a search ever pauses due to rate limits, wait 30 seconds and click Run again.
""")


if _active_nav == "5. How This Tool Works":
    st.markdown("""
### How Career-Pilot Works — Architecture & Intelligence Overview

Career-Pilot is a **local-first, multi-agent AI career workbench** built with **Python, LangGraph, SQLite, Retrieval-Augmented Generation (RAG), and Streamlit**. Unlike a simple keyword search on a job board, it combines semantic profile matching, deterministic quality gates, compliance auditing, and human-in-the-loop control.

---

#### 1. Local Knowledge Indexing (RAG Foundation)
- **Private Local Storage:** Your resume and project portfolio (`.docx` or `.pdf`) are parsed, chunked, and stored locally inside a SQLite database on your machine—nothing is permanently stored on external servers.
- **Clean-Slate Profile Isolation:** Switching resumes via **Activate This Resume (Clean Slate)** resets the index and workspace so each user's profile, discovered jobs, and drafts remain completely isolated.

#### 2. Multi-Agent LangGraph Workflow
When you click **Run Career-Pilot Pipeline**, a stateful **LangGraph** orchestrator coordinates specialized agents in sequence:
1. **`job_scout` (Intelligent Discovery):** Reads your active profile and optional role focus, queries live company career portals and ATS boards (Greenhouse, Lever, Workday, corporate career sites), filters out previously seen links, and derives clean company names and role titles directly from job URLs.
2. **`fit_scorer` (Hybrid Quality Gate):** Evaluates each discovered opening on a `0.00–1.00` scale against your indexed resume and project evidence. Only roles clearing your **Minimum Fit Score Cutoff** (default `0.78`, capped at **Top 2** per batch) advance to drafting—keeping low-fit noise out of your review queue while logging every discovered lead in Tab 3.
3. **`resume_tailor` & `cover_letter_writer` (Grounded Drafting):** Retrieves your most relevant resume and portfolio chunks to generate a role-aligned executive summary, achievement bullets, and cover letter tailored to the target company.
4. **`quality_critic` (Anti-Hallucination Audit):** Audits every draft line-by-line against your verified knowledge base to flag or block unsupported claims, unverified metrics, or missing closing calls to action before saving to the queue.

#### 3. Human-in-the-Loop Control & On-Demand Interview Coach
- **Human Final Sign-Off:** Career-Pilot never auto-applies on your behalf. You inspect every draft in **2. Human Review Queue**, verify the live posting URL, edit text directly, export an **ATS-compliant `.docx` package**, and approve or archive each application.
- **On-Demand Interview Preparation Coach:** Once an application is marked **Approved**, you can generate a grounded **Interview Prep Kit** in one click—producing an **Interviewer Engagement Table** (cross-referencing target role priorities with your resume and project portfolio), a 60-second executive pitch, full spoken STAR answers, objection-handling scripts, and strategic panel questions.
""")
