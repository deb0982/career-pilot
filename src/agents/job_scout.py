from pathlib import Path

def _derive_company_and_title_from_url(url: str, raw_company: str, raw_title: str) -> tuple[str, str]:
    """Derive clean brand name and readable role title from URL when snippet metadata is generic."""
    import re
    from urllib.parse import urlparse

    generic_companies = {"", "enterprise employer", "unknown", "company", "careers", "hiring", "jobs"}
    generic_titles = {"", "careers & job opportunities", "job opportunities", "careers", "jobs", "search jobs"}

    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    parts = [p for p in host.split(".") if p not in {"careers", "jobs", "job", "apply", "boards", "myworkdayjobs", "greenhouse", "lever", "smartrecruiters", "icims", "linkedin", "com", "in", "co", "org", "net", "io", "ai", "wd1", "wd3", "wd5"}]
    derived_brand = parts[0].replace("-", " ").title() if parts else "Enterprise Employer"

    company = raw_company.strip() if raw_company else ""
    if company.lower() in generic_companies:
        company = derived_brand

    title = raw_title.strip() if raw_title else ""
    if title.lower() in generic_titles:
        slug_parts = [s for s in parsed.path.split("/") if s and s.lower() not in {"job", "jobs", "jobview", "view", "en", "in-en", "us-en", "careers", "detail", "details"}]
        if slug_parts:
            raw_slug = re.sub(r"[-_]+", " ", slug_parts[-1])
            raw_slug = re.sub(r"\b\d{5,}\b", "", raw_slug).strip()
            if len(raw_slug) >= 4:
                title = f"{raw_slug.title()} ({company})"
            else:
                title = f"Leadership Opportunity — {company}"
        else:
            title = f"Leadership Opportunity — {company}"

    return company, title

from src.core.database import DEFAULT_DB_PATH, execute_query
import re
from urllib.parse import urlparse

from src.core.database import DEFAULT_DB_PATH, execute_query
from src.graph.state import CareerPilotState, JobItem

SKIP_URL_PARTS = (
    "accaglobal.com/jobs/",
    "indeed.com/q-",
    "aipune.org/jobs",
    "current-openings",
    "bing.com/aclick",
    "googleadservices",
    "/blog/",
    "/article/",
    "career-guide",
    "job-description",
    "template",
    "toolkit",
    "naukri.com/",
    "foundit.in/",
    "shine.com/",
    "timesjobs.com/",
    "glassdoor.co.in/job/",
    "linkedin.com/jobs/search", "linkedin.com/jobs/collections", "-jobs-",
)

SKIP_TITLE_PARTS = (
    "internship",
    "walk-in drive",
    "search for jobs",
    "career guide",
    "job description",
    "free template",
    "download ",
    "roles and responsibilities in",
    "five-step",
    "open roles",
    "open jobs",
    "job vacancies",
    "jobs in india",
)

def _extract_profile_keywords(db_path=DEFAULT_DB_PATH) -> list[str]:
    """Dynamically extract 3 target job search queries strictly from the active indexed resume."""
    try:
        rows = execute_query(
            "SELECT file_name, content FROM documents ORDER BY chunk_index ASC LIMIT 12",
            db_path=db_path,
        )
    except Exception:
        rows = []

    if not rows:
        return ["Senior Operations Analyst", "Business Analyst"]

    file_name = (rows[0].get("file_name") or "").strip()
    corpus = " ".join(r.get("content", "") for r in rows)
    corpus_low = corpus.lower()

    # 1. Domain-specific role extraction directly from active resume text
    matched = []
    if any(k in corpus_low for k in ("investment banking", "fx operations", "nostro", "reconciliation", "corporate actions", "mark-to-market", "mtm", "trade settlement")):
        matched.extend([
            "Investment Banking Operations Senior Analyst",
            "FX Operations Reconciliations Analyst",
            "Trade Operations Corporate Actions Analyst",
        ])
    if any(k in corpus_low for k in ("data analyst", "business analyst", "sql", "power bi", "tableau", "analytics")) and not matched:
        matched.extend([
            "Senior Business Data Analyst",
            "BI Analytics Specialist",
        ])
    if any(k in corpus_low for k in ("financial", "fp&a", "accounting", "valuation", "fund accounting")) and len(matched) < 3:
        matched.append("Financial Operations Control Analyst")
    if any(k in corpus_low for k in ("ai governance", "iso 27001", "grc", "risk & compliance")):
        matched.extend([
            "AI Governance Risk Compliance Leader",
            "Enterprise AI Audit Risk Manager",
        ])
    if any(k in corpus_low for k in ("presales", "bid management", "deal governance")):
        matched.append("Presales Operations Deal Governance Head")
    if any(k in corpus_low for k in ("software engineer", "full stack", "backend", "python developer", "cloud")):
        matched.append("Senior Software Engineer")
    if any(k in corpus_low for k in ("product manager", "product owner", "roadmap")):
        matched.append("Product Manager")

    if matched:
        return matched[:3]

    # 2. Try LLM extraction if configured
    for mod_path in ("src.core.llm", "src.core.config", "src.agents.tailor_agent"):
        try:
            import importlib
            mod = importlib.import_module(mod_path)
            get_llm_fn = getattr(mod, "get_llm", None)
            if callable(get_llm_fn):
                llm = get_llm_fn()
                prompt = (
                    "Read the resume below and output ONLY 3 concise job search queries "
                    "(one per line, 3 to 5 words each, NO candidate names, NO numbering) matching "
                    "the candidate's actual job titles and domain.\n\n"
                    f"{corpus[:3000]}"
                )
                resp = llm.invoke(prompt)
                lines = [
                    re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip()
                    for ln in getattr(resp, "content", str(resp)).splitlines()
                    if ln.strip()
                ]
                valid = [c for c in lines if 2 <= len(c.split()) <= 7]
                if valid:
                    return valid[:3]
        except Exception:
            continue

    # 3. Clean role title from filename (stripping candidate name words)
    stem_clean = re.sub(r"(?i)(devashish|kashyap|deb|kanti|resume|cv|updated|final|profile|\d+)", " ", Path(file_name).stem)
    stem_clean = re.sub(r"[_\-]+", " ", stem_clean).strip()
    return [stem_clean or "Senior Operations Analyst"]


def _is_clean_result(title: str, url: str) -> bool:
    """Filter out ads, generic blogs, templates, and bulk aggregator landing pages."""
    t_low = title.lower()
    u_low = url.lower()
    if any(part in u_low for part in SKIP_URL_PARTS):
        return False
    if any(part in t_low for part in SKIP_TITLE_PARTS):
        return False
    if re.search(r"\b\d{2,}[,+]?\s+.*jobs\b", t_low):
        return False
    return True


def _infer_company(title: str, url: str) -> str:
    """Extract a clean company name from result title or ATS/career URL."""
    host = urlparse(url).netloc.replace("www.", "")
    path_parts = [p for p in urlparse(url).path.strip("/").split("/") if p]
    if ("greenhouse.io" in host or "lever.co" in host or "ashbyhq.com" in host) and path_parts:
        return path_parts[0].replace("-", " ").title()
    if "myworkdayjobs.com" in host:
        return host.split(".")[0].replace("-", " ").title()
    for sep in (" - ", " | ", " at "):
        if sep in title:
            parts = [p.strip() for p in title.split(sep) if p.strip()]
            if (
                len(parts) >= 2
                and len(parts[1]) <= 45
                and parts[1].lower() not in ("linkedin", "naukri", "glassdoor", "indeed", "careers")
            ):
                return parts[1]
    parts = host.split(".")
    if len(parts) >= 2 and parts[0] not in ("in", "jobs", "careers", "job-boards"):
        return parts[0].title()
    return "Enterprise Employer"


def job_scout_node(state: CareerPilotState) -> dict:
    """Scout roles & hiring signals across target location and indexed resume profile (no query lock-in)."""
    custom_query = (state.get("target_query") or "").strip()
    location = (state.get("target_location") or "India").strip()
    optional_companies = [c.strip() for c in (state.get("target_portals") or []) if c.strip()]

    profile_angles = _extract_profile_keywords()
    base_query = custom_query or profile_angles[0]

    # Build multi-angle open discovery queries across all resume pillars, ATS boards, and GCCs
    search_queries = []
    if custom_query:
        search_queries.append(f"{custom_query} {location} careers")
        search_queries.append(f"{custom_query} {location} hiring")

    _tier_suffix = ""
    try:
        from src.core.seniority_guard import detect_candidate_tier
        _res_rows = execute_query("SELECT content FROM documents ORDER BY chunk_index ASC LIMIT 25") or []
        _res_corpus = "\n".join(r.get("content", "") for r in _res_rows if r.get("content"))
        _tier = detect_candidate_tier(_res_corpus)
        if _tier == "executive":
            _tier_suffix = " -fresher -intern -internship -junior"
        elif _tier == "fresher":
            _tier_suffix = " (fresher OR intern OR entry)"
    except Exception:
        _tier_suffix = ""

    for angle in profile_angles[:3]:
        search_queries.append(f"{angle} {location} careers{_tier_suffix}")

    search_queries.append(f"site:linkedin.com/jobs/view {base_query} {location}{_tier_suffix}")
    search_queries.append(f"(site:boards.greenhouse.io OR site:jobs.lever.co OR site:myworkdayjobs.com OR site:jobs.smartrecruiters.com) {base_query} {location}{_tier_suffix}")
    search_queries.append(f"Global Capability Center {base_query} {location} hiring{_tier_suffix}")

    # Only add company-specific searches if the user optionally specified target companies
    for comp in optional_companies[:3]:
        search_queries.insert(0, f"{base_query} {comp} {location} careers{_tier_suffix}")

    discovered: list[JobItem] = []
    seen_urls: set[str] = set()
    try:
        existing_rows = execute_query("SELECT source_url FROM jobs", db_path=DEFAULT_DB_PATH)
        seen_urls.update(r["source_url"].strip().lower() for r in existing_rows if r.get("source_url"))
    except Exception:
        pass

    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            for sq in search_queries:
                try:
                    hits = list(ddgs.text(sq, max_results=6))
                except Exception:
                    continue
                for hit in hits:
                    url = (hit.get("href") or "").strip()
                    raw_title = (hit.get("title") or "").strip()
                    snippet = (hit.get("body") or "").strip()
                    if not url or url in seen_urls or len(snippet) < 40:
                        continue
                    if not _is_clean_result(raw_title, url):
                        continue
                    # Guardrail: filter non-India country subdomains when target location is India/Pune/Bengaluru/Mumbai/Delhi
                    _host_low = urlparse(url).netloc.lower()
                    if location.lower() in {"india", "pune", "bengaluru", "bangalore", "mumbai", "delhi", "ncr", "hyderabad", "chennai"}:
                        if any(_host_low.startswith(pref) for pref in ("uk.", "de.", "dk.", "fr.", "ca.", "au.")):
                            continue
                    # Guardrail: skip AI Governance / GRC results when the active resume is NOT an AI Governance profile
                    combined_hit = f"{raw_title} {snippet}".lower()
                    if ("ai governance" in combined_hit or "grc" in combined_hit) and "governance" not in base_query.lower():
                        continue
                    seen_urls.add(url)
                    clean_title = re.split(r"\s+[\-|]\s+", raw_title)[0].strip() or base_query
                    company = _infer_company(raw_title, url)
                    discovered.append(
                        {
                            "title": clean_title[:120],
                            "company": company[:80],
                            "source_url": url,
                            "raw_description": snippet[:900],
                            "fit_score": 0.0,
                            "status": "scouted",
                        }
                    )
                    if len(discovered) >= 15:
                        break
                if len(discovered) >= 15:
                    break
    except Exception:
        discovered = []

    if discovered:
        return {"jobs": discovered}

    return {
        "jobs": [],
        "error": f"No live direct job postings found for '{location}' right now (search rate-limited or filtered). Please retry in 30 seconds or add a specific role focus.",
    }


def get_profile_learned_queries(profile_key: str, location: str = "") -> list:
    """Pull learned role titles and companies scoped strictly to profile_key."""
    if not profile_key:
        return []
    try:
        from src.core.database import execute_query
        cols = {c["name"] for c in execute_query("PRAGMA table_info(jobs)")}
        if "profile_key" not in cols:
            return []
        rows = execute_query(
            """
            SELECT DISTINCT j.title, j.company
            FROM jobs j
            LEFT JOIN applications a ON a.job_id = j.job_id
            WHERE j.profile_key = ?
              AND (a.status IS NULL OR a.status != 'rejected')
              AND (a.status = 'approved' OR j.raw_description LIKE 'Directly imported job posting%')
            ORDER BY j.job_id DESC
            LIMIT 6
            """,
            (profile_key,),
        )
        loc_suffix = f" {location.strip()}" if location and location.strip() else ""
        queries = []
        seen = set()
        for r in rows:
            t = (r.get("title") or "").strip()
            c = (r.get("company") or "").strip()
            if c and len(c) >= 3 and c.lower() not in {"linkedin", "linkedin india", "enterprise employer", "smartrecruiters"}:
                q = f"{c} {t[:45]}{loc_suffix}".strip()
                if q.lower() not in seen:
                    seen.add(q.lower())
                    queries.append(q)
            elif t and len(t) >= 4:
                q = f"{t[:55]}{loc_suffix}".strip()
                if q.lower() not in seen:
                    seen.add(q.lower())
                    queries.append(q)
            if len(queries) >= 3:
                break
        return queries
    except Exception:
        return []


def build_universal_ats_queries(role_terms: str, location: str = "", target_companies: list = None, learned_queries: list = None) -> list:
    """Build universal ATS + LinkedIn + company-specific search queries for ANY candidate profile."""
    role = (role_terms or "").strip()
    loc = (location or "").strip()
    queries = []
    seen = set()

    def _add(q: str):
        clean = " ".join(q.split()).strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            queries.append(clean)

    # 1. Universal ATS & LinkedIn direct-listing queries (covers thousands of companies automatically)
    if role:
        _add(f'site:linkedin.com/jobs/view "{role}" {loc}')
        _add(f'site:myworkdayjobs.com "{role}" {loc}')
        _add(f'(site:boards.greenhouse.io OR site:jobs.lever.co OR site:jobs.smartrecruiters.com) "{role}" {loc}')

    # 2. Any user-entered target companies (e.g., Deutsche Bank, Citi, Barclays, etc.)
    for comp in (target_companies or [])[:5]:
        c = (comp or "").strip()
        if c:
            _add(f'"{c}" {role} {loc} (site:linkedin.com/jobs/view OR site:myworkdayjobs.com OR careers)')

    # 3. Profile-scoped learned queries from manually imported or approved jobs
    for lq in (learned_queries or [])[:3]:
        _add(lq)

    return queries
