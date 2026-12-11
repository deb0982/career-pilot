# Career-Pilot — Governed Multi-Agent Career & Application Workbench

**Career-Pilot** is a privacy-first, zero-login **LangGraph** multi-agent application and **Streamlit** workbench for job discovery, resume-grounded fit scoring, tailored application drafting, and human-in-the-loop (HITL) review.

Designed with an **AI Governance, Risk & Operational Controls** lens, Career-Pilot treats autonomous LLM generation as an assistive drafting layer bounded by deterministic guardrails, session-level data isolation, and mandatory human sign-off before any outward action or interview prep progression.

---

## Executive & Governance Highlights

* **Zero-Login Per-Session Data Isolation:** Every browser session receives a cryptographic `uuid4` session identifier backed by an ephemeral SQLite workspace in OS temporary storage (`tempfile.gettempdir()`), with automatic cleanup of stale session files after 2 hours—preventing cross-user data leakage without requiring accounts or passwords.
* **Bring-Your-Own-Key (BYOK) Privacy:** Users supply their own **Groq API key** per session in `st.session_state`; no API keys or personal career artifacts are hardcoded or persisted on shared server disk.
* **Resume-Aware Seniority Guardrails (`seniority_guard.py`):** Dynamically detects candidate tier (`fresher`, `mid`, `executive`) from indexed resume content to shape search queries and score alignment, while explicitly flagging multi-role job aggregator pages as `N/A (Job Board)` rather than fabricating a fit score.
* **Human-in-the-Loop (HITL) Approval Gates:** Drafted tailoring outputs route through a dedicated **Human Review Queue** where reviewers inspect, edit, approve, archive, export `.docx` packages, or permanently delete postings with confirmation.
* **Resilient Cloud Execution:** Includes exponential backoff/retry handling on Groq `429` rate limits, explicit error banners for missing or invalid keys, and cloud-safe package dependencies.

---

## Multi-Agent Architecture

```mermaid
flowchart LR
    A["Indexed Resume & Docs<br/>(DOCX / PDF)"] --> B["Seniority Tier Detector<br/>(fresher | mid | executive)"]
    B --> C["Job Scout Agent<br/>(Tier-Aware Search Queries)"]
    C --> D["Fit Scorer & Quality Guard<br/>(Board Detection + Score)"]
    D --> E["Context Retriever<br/>(Grounded Profile Chunks)"]
    E --> F["Tailor & Critic Agents<br/>(Draft + Quality Check)"]
    F --> G{"Human Review Queue<br/>(HITL Gate)"}
    G -->|Approve| H[".docx Export &<br/>Interview Prep"]
    G -->|Archive / Delete| I["Scoped Session Cleanup<br/>(SQLite Session DB)"]
```

### Workbench Navigation Flow
1. **1. Run New Search & Draft:** Manage active resume/documents, configure search focus/location/cutoff (persisted per session), and trigger the LangGraph pipeline.
2. **2. Human Review Queue:** Inspect generated drafts, edit content, approve or reject/archive items, export `.docx` packages, or permanently delete postings.
3. **3. Discovered Jobs & Index:** Audit indexed document chunks and review discovered roles, fit scores, and `N/A (Job Board)` classifications.
4. **4. User Manual:** Step-by-step operating guide for candidates and reviewers.
5. **5. How This Tool Works:** Architectural overview of agents, guardrails, and privacy controls.

---

## Project Structure

```text
career-pilot/
├── app.py                        # Streamlit workbench UI, HITL review & session settings
├── requirements.txt              # Cloud-safe Python dependencies
├── .streamlit/config.toml        # Executive dark theme & server configuration
├── src/
│   ├── agents/                   # Scout, fit scorer, retriever, tailor, critic & coach agents
│   ├── core/                     # Session-isolated SQLite DB, ingestion, LLM retry & seniority guard
│   ├── graph/                    # LangGraph state & orchestration workflow
│   └── mcp_servers/              # Local career MCP server integration
└── notebooks/                    # Exploratory & workflow verification notebooks
```

---

## Local Quickstart (For Developers / Reviewers)

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone <your-github-repo-url>
   cd career-pilot
   python -m venv .venv
   .venv\Scripts\activate   # On macOS/Linux: source .venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the Streamlit workbench:**
   ```bash
   streamlit run app.py
   ```
4. **Enter your Groq API key** in the left sidebar (**API & Session**), upload a `.docx` or `.pdf` resume, and run a discovery & tailoring pass.

---

## Governance & Risk Boundaries

* **No Autonomous External Submission:** Career-Pilot operates in a governed drafting and review workflow (`draft_only` / human approval) rather than unattended external form submission.
* **No Fabricated Scores for Aggregator Boards:** Directory/listing pages are marked `N/A (Job Board)` so individual role fit scores are not conflated with broad search pages.
* **Ephemeral Session Lifecycle:** Session SQLite databases reside in temporary storage and expire automatically after 2 hours of inactivity.
