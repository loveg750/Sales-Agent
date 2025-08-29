# sales.py
import os
import io
import time
import random
import hashlib
from datetime import datetime
import threading

import random

import streamlit as st
from dotenv import load_dotenv
from tavily import TavilyClient
from groq import Groq
from docx import Document
from openai import OpenAI  # OpenAI 

# ----------------------------------
# App setup
# ----------------------------------
st.set_page_config(page_title="🔱 Trident’s Sales Agent", page_icon="📈")
load_dotenv()

GROQ_API_KEY   = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not GROQ_API_KEY or not TAVILY_API_KEY:
    st.error("Missing API keys. Add GROQ_API_KEY and TAVILY_API_KEY to your .env file.")
    st.stop()

# Clients
groq = Groq(api_key=GROQ_API_KEY)
tavily = TavilyClient(api_key=TAVILY_API_KEY)
oai = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# ----------------------------------
# Session defaults
# ----------------------------------
ss = st.session_state
ss.setdefault("submitted", False)
ss.setdefault("inputs", {})
ss.setdefault("report", {})
ss.setdefault("full_report_bytes", None)
ss.setdefault("full_report_name", None)
ss.setdefault("battlecard_bytes", None)
ss.setdefault("battlecard_name", None)
ss.setdefault("csv_bytes", None)
ss.setdefault("search_cache", {})
ss.setdefault("last_search_ts", 0.0)
ss.setdefault("active_model", None)

ss.setdefault("report_ready", False)
ss.setdefault("pl_docx_bytes", None)

# ----------------------------------
# Sidebar settings
# ----------------------------------
with st.sidebar:
    st.header("⚙ Settings")

    # fast/quality lineup toggle 
    fast_mode = False
    demo_mode = False

    # Search profile to manage Tavily rate limits
    search_profile = st.selectbox(
        "Search profile",
        ["Light (lowest load)", "Normal", "Deep"],
        index=1,
        help="Controls number of queries & spacing to avoid Tavily rate limits.",
        key="search_profile",
    )

    if st.button("🧹 Clear search cache", key="clear_search_cache"):
        ss.search_cache = {}
        ss.last_search_ts = 0.0
        st.info("✅ Cache cleared. You're fresh to run new queries!")

# Tune counts / pacing based on profile
if search_profile == "Light (lowest load)":
    SEARCH_RESULTS = 1
    COMP_RESULTS   = 1
    MIN_INTERVAL_S = 4.5
    MAX_ATTEMPTS   = 6
elif search_profile == "Deep":
    SEARCH_RESULTS = 3
    COMP_RESULTS   = 3
    MIN_INTERVAL_S = 2.5
    MAX_ATTEMPTS   = 6
else:  # Normal
    SEARCH_RESULTS = 2
    COMP_RESULTS   = 2
    MIN_INTERVAL_S = 3.5
    MAX_ATTEMPTS   = 6

# ----------------------------------
# Model selection (Groq → OpenAI fallback)
# ----------------------------------
CANDIDATES_FAST = [
    "llama-3.3-8b-instant",
    "gpt-4o-mini",
    "llama-3.3-70b-versatile",
]
CANDIDATES_QUALITY = [
    "llama-3.3-70b-versatile",
    "gpt-4o",
    "gpt-4o-mini",
]

def _candidate_list() -> list[str]:
    return CANDIDATES_FAST if fast_mode else CANDIDATES_QUALITY

def _is_transient_model_err(err_text: str) -> bool:
    t = (err_text or "").lower()
    return (
        "rate limit" in t or "rate_limit" in t or
        "unavailable" in t or "overloaded" in t or
        "decommission" in t or "deprecated" in t or
        "model_not_found" in t or "does not exist" in t or
        "do not have access" in t or "not supported" in t
    )

def _is_openai(model: str) -> bool:
    return model.startswith("gpt-")

def _ping_model(model: str) -> bool:
    try:
        if _is_openai(model):
            if not oai:
                return False
            oai.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":"ping"},{"role":"user","content":"ping"}],
                max_tokens=1,
            )
        else:
            groq.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":"ping"},{"role":"user","content":"ping"}],
                max_tokens=1,
            )
        return True
    except Exception:
        return False

def pick_model() -> str:
    for m in _candidate_list():
        if _ping_model(m):
            ss.active_model = m
            return m
    st.error("No reachable model (Groq + OpenAI).")
    st.stop()

if not ss.active_model:
    pick_model()

def llm_chat(system: str, user: str, temperature: float = 0.2, max_tokens: int = 650) -> str:
    active = ss.active_model or pick_model()
    lineup = [active] + [m for m in _candidate_list() if m != active]
    last_err = None
    for m in lineup:
        try:
            if _is_openai(m):
                if not oai:
                    raise RuntimeError("OpenAI key not configured.")
                resp = oai.chat.completions.create(
                    model=m,
                    messages=[{"role":"system","content":system},{"role":"user","content":user}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = resp.choices[0].message.content.strip()
            else:
                resp = groq.chat.completions.create(
                    model=m,
                    messages=[{"role":"system","content":system},{"role":"user","content":user}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = resp.choices[0].message.content.strip()
            if m != active:
                ss.active_model = m
                st.info(f"Switched to model: {m}")
            return text
        except Exception as e:
            last_err = e
            if _is_transient_model_err(str(e)):
                continue
            st.error(f"LLM error: {e}")
            return "Error: LLM request failed."
    st.error(f"LLM unavailable across candidates. Last error: {last_err}")
    return "Error: LLM request failed."

# ----------------------------------
# Helpers
# ----------------------------------
def docx_bytes_from_text(text: str) -> bytes:
    doc = Document()
    for line in text.split("\n"):
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()

# OpenAI-first helper used by battlecard compressors (falls back to llm_chat if needed)
def oa_chat(system: str, user: str, temperature: float = 0.2, max_tokens: int = 300, model: str | None = None) -> str:
    if oai is None:
        return llm_chat(system, user, temperature=temperature, max_tokens=max_tokens)
    try:
        mdl = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = oai.chat.completions.create(
            model=mdl,
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except Exception:
        return llm_chat(system, user, temperature=temperature, max_tokens=max_tokens)

# Compress long text sections into 1–2 bullets or one line
def _bc_compress(label: str, text: str, style: str = "bullets", max_tokens: int = 220) -> str:
    if not text or not text.strip():
        return f"(no {label.lower()} found)"
    if style == "line":
        user = f"Condense this into ONE crisp line (≤ 28 words) with the most important takeaway:\n\n{text}"
    else:
        user = (
            "Condense to **1–2 tight bullets** (max ~25 words each). "
            "Keep facts; remove filler. If dates/citations are in brackets, preserve the [n] tag.\n\n"
            f"{text}"
        )
    return oa_chat(
        system=("You are a ruthless editor. Keep it factual, short, and sales-useful. "
                "Never invent facts; if unsure say '(unclear)'."),  # low temp
        user=user,
        temperature=0.1,
        max_tokens=max_tokens,
    )

# Turn competitor notes into (Angle, Move, Weak spot)
def _bc_competitor_line(name: str, text: str) -> tuple[str, str, str]:
    if not text or not text.strip():
        return ("(unclear)", "(no recent move)", "(unclear)")
    res = oa_chat(
        system=("You turn competitor notes into **three micro-snippets** for a sales battlecard. "
                "Be concrete, ≤ 18 words each, no hype."),
        user=(f"Competitor: {name}\n\nNotes:\n{text}\n\n"
              "Output EXACTLY three lines labeled:\n"
              "Angle: <short>\nMove: <short>\nWeak spot: <short>"),
        temperature=0.2,
        max_tokens=180,
    )
    angle = move = weak = "(unclear)"
    for line in (res or "").splitlines():
        s = line.strip()
        low = s.lower()
        if low.startswith("angle:"):
            angle = s.split(":", 1)[-1].strip() or angle
        elif low.startswith("move:"):
            move = s.split(":", 1)[-1].strip() or move
        elif low.startswith("weak spot:") or low.startswith("weakspot:") or low.startswith("weak:"):
            weak = s.split(":", 1)[-1].strip() or weak
    return angle, move, weak

# ----------------------------------
# Search (cache + throttle + backoff)
# ----------------------------------
search_lock = threading.Lock()

def t_search(query: str, max_results: int = 2, days_back: int = 120):
    """
    Tavily search with cache, conservative throttling and jittered exponential backoff.
    Designed to avoid 'Backed off...' messages under normal use.
    """
    key_raw = f"{query}|{max_results}|{days_back}"
    key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()
    if key in ss.search_cache:
        return ss.search_cache[key]

    # conservative pacing between ANY two searches in this session
    min_interval = 3.5  # was 2.0; go slower
    elapsed = time.time() - ss.last_search_ts
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed + random.uniform(0.1, 0.6))

    attempts = 0
    backoff = 2.0   # start a bit higher
    max_attempts = 7
    while attempts < max_attempts:
        try:
            with search_lock:
                res = tavily.search(
                    query=query,
                    search_depth="advanced",
                    max_results=max_results,
                    include_answer=False,
                    days=days_back,
                )
                ss.last_search_ts = time.time()

            out = []
            for r in res.get("results", []):
                out.append({
                    "title": r.get("title", "") or "(no title)",
                    "url": r.get("url", ""),
                    "content": (r.get("content", "") or "")[:1500],
                })
            ss.search_cache[key] = out
            return out

        except Exception as e:
            msg = (str(e) or "").lower()
            if ("excessive requests" in msg) or ("rate limit" in msg) or ("429" in msg):
                # jittered exponential backoff
                sleep_for = backoff + random.uniform(0.3, 0.9)
                time.sleep(sleep_for)
                backoff *= 1.7
                attempts += 1
                continue
            # Non-rate-limit error: warn once for this query, then bail
            st.warning(f"Search error for '{query[:80]}...': {e}")
            return []

    # If we reach here, we tried a lot and still hit the cap
    if not ss.get("_rate_warned_once"):
        st.warning("Backed off multiple times due to rate limits. Skipping some queries for now.")
        ss._rate_warned_once = True
    return []

def summarize_snippets(section_title: str, question: str, snippets: list, mode: str) -> str:
    if not snippets:
        return f"No public info found for: {section_title}. Try broadening the query or increasing days_back."
    LIMITED = snippets[:6]
    def clamp(s, n):
        s = (s or "").strip()
        return s[:n]
    sources_text = "\n\n".join([
        f"[{i+1}] {clamp(s['title'],120)}\n{clamp(s['content'],900)}\nURL: {clamp(s['url'],200)}"
        for i, s in enumerate(LIMITED)
    ])[:5500]
    system = (
        "You are a precise sales-research assistant. "
        "Use ONLY the provided sources. Cite inline as [1], [2], etc. "
        "Be concise and bullet-first. If uncertain, say so."
    )
    user = f"""Task Mode: {mode}
Question: {question}

Sources:
{sources_text}
"""
    return llm_chat(system, user, max_tokens=650)

def competitor_query_bundle(comp: str):
    return [
        f'{comp} press release OR newsroom OR blog',
        f'{comp} product launch OR feature announcement OR beta program',
        f'{comp} partnership OR integration OR acquisition',
        f'{comp} pricing change OR new plan OR freemium',
    ]

# -------------------------
# UI: inputs (persisted)
# -------------------------
st.title("🔱 Trident’s Sales Agent")
st.caption("Search → Summarize → Act. Sales intel report + battlecard + interactive Q&A.")

# ---- handle one-shot reset BEFORE widgets render ----
if st.session_state.get("do_reset_once"):
    # Drop widget keys so they start blank next render
    for k in ["in_company_name", "in_company_url", "in_competitors_raw", "in_region", "in_days_back"]:
        st.session_state.pop(k, None)

    # Clear app state
    ss.inputs = {}
    ss.submitted = False
    ss.report_ready = False
    ss.report = {}
    ss.full_report_bytes = None
    ss.battlecard_bytes = None
    ss.csv_bytes = None

    # consume the flag
    st.session_state["do_reset_once"] = False

# ---- one-shot reset handler (runs BEFORE widgets render) ----
if st.session_state.get("do_reset_once"):
    # Drop widget state so inputs come back blank on this rerun
    for k in ["in_company_name", "in_company_url", "in_competitors_raw", "in_region", "in_days_back"]:
        st.session_state.pop(k, None)

    # Clear your app/session data
    ss.inputs = {}
    ss.submitted = False
    ss.report_ready = False
    ss.report = {}
    ss.full_report_bytes = None
    ss.battlecard_bytes = None
    ss.csv_bytes = None

    # consume the flag so it only runs once
    st.session_state["do_reset_once"] = False

# Use widget keys so we can truly reset them
with st.form(key="company_form"):
    company_name = st.text_input(
        "Company Name",
        value=ss.inputs.get("company_name", ""),
        placeholder="e.g., Apple",
        key="in_company_name",
    )
    company_url = st.text_input(
        "Company Website URL",
        value=ss.inputs.get("company_url", ""),
        placeholder="https://example.com",
        key="in_company_url",
    )
    competitors_raw = st.text_area(
        "Competitors (comma-separated)",
        value=ss.inputs.get("competitors_raw", ""),
        placeholder="e.g., Samsung, Sony",
        height=100,
        key="in_competitors_raw",
    )
    region = st.text_input(
        "Optional Region/Market Focus",
        value=ss.inputs.get("region", ""),
        placeholder="e.g., Global or North America",
        key="in_region",
    )
    days_back = st.number_input(
        "Days to look back for news/announcements",
        min_value=7, max_value=365,
        value=int(ss.inputs.get("days_back", 120)),
        step=7,
        key="in_days_back",
    )

    bcol1, bcol2 = st.columns([5, 1])
    with bcol1:
        submit = st.form_submit_button("Run Intelligence")
    with bcol2:
        reset = st.form_submit_button("Reset form", type="secondary")

# Reset (schedule clear on next rerun)
if reset:
    st.session_state["do_reset_once"] = True
    st.rerun()

# Submit
if submit:
    ss.inputs = {
        "company_name": (company_name or "").strip(),
        "company_url": (company_url or "").strip(),
        "competitors_raw": (competitors_raw or "").strip(),
        "region": (region or "").strip(),
        "days_back": int(days_back),
    }
    ss.submitted = True
    ss.report_ready = False
    ss.full_report_bytes = None
    ss.battlecard_bytes = None
    ss.csv_bytes = None
    st.rerun()

# Gate the rest
if not ss.submitted:
    st.info("Enter details and click **Run Intelligence** to generate your report.")
    st.stop()

company_name = ss.inputs["company_name"]
company_url  = ss.inputs["company_url"]
competitors  = [c.strip() for c in ss.inputs["competitors_raw"].split(",") if c.strip()]
region       = ss.inputs["region"]
days_back    = ss.inputs["days_back"]

if not company_name or not company_url or not competitors:
    st.warning("Please provide Company Name, Website URL, and at least one competitor.")
    st.stop()

# ----------------------------------
# Build the report ONCE after submit
# ----------------------------------
if ss.submitted and not ss.report_ready:
    with st.spinner("Searching company basics..."):
        co_snippets = []
        for q in [
            f'"{company_name}" site:{company_url}',
            f'{company_name} press release OR newsroom OR blog',
            f'{company_name} product update OR roadmap OR launch',
        ]:
            co_snippets += t_search(q, max_results=SEARCH_RESULTS, days_back=days_back)

    with st.spinner("Hunting complaints & pain points..."):
        complaint_snippets = []
        for q in [
            f'{company_name} reviews OR complaints OR issues',
            f'{company_name} site:reddit.com OR site:trustpilot.com OR site:news.ycombinator.com',
            f'{company_name} outage OR downtime OR bug OR ticket backlog',
            f'"{company_name}" onboarding experience OR setup time OR support wait',
        ]:
            complaint_snippets += t_search(q, max_results=SEARCH_RESULTS, days_back=days_back)

    with st.spinner("Scanning competitors for recent moves..."):
        comp_snippets_map = {}
        for comp in competitors:
            comp_snips = []
            for q in competitor_query_bundle(comp):
                comp_snips += t_search(q, max_results=COMP_RESULTS, days_back=days_back)
            comp_snippets_map[comp] = comp_snips

    # Summaries
    quick_summary = llm_chat(
        system=("You summarize reports for executives. Output two parts:\n"
                "1) One-sentence headline (<= 30 words).\n"
                "2) One short paragraph (3–4 sentences) that a manager can read in ~10 seconds."),
        user=(f"Create a headline + paragraph summary for {company_name}.\n"
              f"Region: {region}\n"
              f"Company sources: {len(co_snippets)} items.\n"
              f"Complaint sources: {len(complaint_snippets)} items.\n"
              f"Competitor sources: {sum(len(v) for v in comp_snippets_map.values())} items.\n"),
        max_tokens=300
    )

    company_summary = summarize_snippets(
        section_title=f"{company_name} Snapshot",
        question=(f"Summarize {company_name} ({company_url}) strategy, focus segments, and any recent product or market moves. "
                  f"Include {region} context if visible. Start with strengths."),
        snippets=co_snippets,
        mode="Company Snapshot"
    )

    complaints_summary = summarize_snippets(
        section_title=f"{company_name} Complaints",
        question=("From the sources, extract recurring customer complaints/pain points about the company. "
                  "Group by theme (Support, Onboarding, Pricing, Reliability, Features, etc.). Include dates when visible and citations."),
        snippets=complaint_snippets,
        mode="Complaints Finder"
    )

    competitor_updates = []
    for comp, snips in comp_snippets_map.items():
        summary = summarize_snippets(
            section_title=f"{comp} Recent Moves",
            question=("Summarize RECENT announcements: launches, roadmap hints, pricing changes, partnerships, hiring bursts. "
                      "Add dates when visible. Use concise bullets with citations."),
            snippets=snips,
            mode="Competitor Radar"
        )
        competitor_updates.append((comp, summary))

    # Build & store competitor updates text ONCE for reuse everywhere
    opp_sources_text = "\n\n".join([f"{c}\n{u}" for c, u in competitor_updates])

    opportunity_brief = llm_chat(
        system=("You are a sales strategist. Generate concise, concrete opportunities based on the company's complaints and competitor moves. "
                "Output 5–8 bullets. For each: Positioning angle, Why it matters now, One-liner talk track, Likely objection + counter."),
        user=(f"Company: {company_name}\nRegion: {region}\n\n"
              f"Company Complaints:\n{complaints_summary}\n\n"
              f"Competitor Updates:\n{opp_sources_text}\n"),
        max_tokens=550
    )

    ss.report.update({
        "quick_summary": quick_summary,
        "company_summary": company_summary,
        "complaints_summary": complaints_summary,
        "competitor_updates": competitor_updates,
        "opp_sources_text": opp_sources_text,
        "opportunity_brief": opportunity_brief,
        "competitors": competitors,
    })
    ss.report_ready = True

if not ss.report_ready:
    st.info("Building your report…")
    st.stop()

# Read back report parts
quick_summary      = ss.report["quick_summary"]
company_summary    = ss.report["company_summary"]
complaints_summary = ss.report["complaints_summary"]
competitor_updates = ss.report["competitor_updates"]
opportunity_brief  = ss.report["opportunity_brief"]
opp_sources_text   = ss.report.get("opp_sources_text", "")

# --- Report Preview ---
st.divider()
st.subheader("📄 Report Preview")

st.markdown("#### Executive Summary")
st.write(quick_summary)

st.markdown("#### Company Snapshot")
st.write(company_summary)

st.markdown("#### Complaints / Pain Points")
st.write(complaints_summary)

st.markdown("#### Competitor Radar (Recent Announcements)")
for comp, summ in competitor_updates:
    st.markdown(f"**{comp}**")
    st.write(summ)

st.markdown("#### Opportunity Finder")
st.write(opportunity_brief)

# ----------------------------------
# Interactive Q&A
# ----------------------------------
st.divider()
st.subheader("🤝 Ask 🔱 Trident’s Sales Agent About This Report")
st.caption("Ask follow-ups (e.g., 'Which competitor is weakest for SMB?'' 'What should we do first?').")

qa_prompt = st.text_area(
    "Your question",
    placeholder="What’s the fastest win based on current complaints and competitor moves?"
)

if st.button("Analyze with Report Context", key="qa_btn"):
    report_context = f"""
=== EXEC SUMMARY ===
{quick_summary}

=== COMPANY SNAPSHOT ===
{company_summary}

=== COMPLAINTS ===
{complaints_summary}

=== COMPETITOR RADAR ===
{opp_sources_text}

=== OPPORTUNITIES ===
{opportunity_brief}
"""
    qa_answer = llm_chat(
        system=("You are a rigorous sales analyst. Answer ONLY using the provided report context. "
                "Be concise, actionable, and include bullets or a numbered plan when helpful."),
        user=f"Question: {qa_prompt}\n\nReport Context:\n{report_context}",
        max_tokens=450
    )
    st.markdown("#### Answer")
    st.write(qa_answer)

# ----------------------------------
# Prompt Lab
# ----------------------------------
st.divider()
st.subheader("🧪 Prompt Lab — Generate one section at a time")

promptlab_context = f"""
=== EXEC SUMMARY ===
{quick_summary}

=== COMPANY SNAPSHOT ===
{company_summary}

=== COMPLAINTS ===
{complaints_summary}

=== COMPETITOR RADAR ===
{opp_sources_text}

=== OPPORTUNITIES ===
{opportunity_brief}
"""

use_context = st.radio(
    "Context to use",
    ["Use this report as context", "No context (prompt only)"],
    index=0, horizontal=True, key="pl_context_radio"
)

section = st.selectbox(
    "Pick a template to generate",
    [
        "Executive Hook (1–2 lines)",
        "3 Key Insights (with proofs)",
        "Sales Move (persona • offer • CTA)",
        "Objections & Counters (3 pairs)",
        "Cold Email (80–120 words)",
        "Job Posting (from findings)",
        "All Sections (full deliverable)",
        "Custom prompt"
    ],
    index=0, key="pl_template_select"
)

tone = st.selectbox(
    "Tone",
    ["Professional", "Warm", "Direct", "Consultative", "Challenger"],
    index=1, key="pl_tone_select"
)

recipient_role = cta = length = product_name = ""
job_title = job_location = job_type = ""

if section == "Cold Email (80–120 words)":
    colA, colB = st.columns([1,1])
    with colA:
        recipient_role = st.text_input("Recipient role/title", placeholder="Director of IT", key="pl_role_input")
    with colB:
        length = st.selectbox("Length", ["Ultra-short", "Short", "Medium"], index=1, key="pl_len_select")
    cta = st.text_input("Call-to-action", placeholder="15-min intro call this week?", key="pl_cta_input")
    product_name = st.text_input("(Optional) Your product/solution name", placeholder="Trident Cloud Sync", key="pl_product_input")

if section == "Job Posting (from findings)":
    colJ1, colJ2, colJ3 = st.columns([1,1,1])
    with colJ1:
        job_title = st.text_input("Job Title (optional)", placeholder="Head of Customer Experience", key="pl_job_title")
    with colJ2:
        job_location = st.text_input("Location (optional)", placeholder="Remote (US) / NYC Hybrid", key="pl_job_loc")
    with colJ3:
        job_type = st.selectbox("Type", ["Full-time", "Contract", "Part-time", "Internship"], index=0, key="pl_job_type")

custom_q = st.text_area(
    "Or write your own prompt",
    placeholder="e.g., Draft a 3-message LinkedIn sequence for SMB buyers using the top pain point.",
    height=120,
    key="pl_custom_text"
)

def len_guide(sel):
    return {
        "Ultra-short": "50–70 words, 3–5 tight sentences.",
        "Short": "80–120 words, 5–7 tight sentences.",
        "Medium": "120–170 words, 6–9 sentences.",
    }.get(sel or "Short", "80–120 words, 5–7 tight sentences.")

def build_prompt(section: str) -> str:
    if section == "Executive Hook (1–2 lines)":
        return f"""Give a **1–2 line Executive Hook** in a **{tone}** tone.
Make it specific and timely. Use only the context.

Context:
{promptlab_context}"""
def build_prompt(section: str) -> str:
    if section == "3 Key Insights (with proofs)":
        return f"""List **3 Key Insights**. For each: insight → why it matters now → concise proof with [source tag] if present.
Use bullets. **{tone}** tone. Use only the context.

Context:
{promptlab_context}"""

    if section == "Sales Move (persona • offer • CTA)":
        return f"""Create a **Sales Move** in a **{tone}** tone.

Return ONLY three bullets, one line each, no prose:

• Persona: the single most relevant buyer (e.g., "{recipient_role or 'IT director'}")
• Offer: position {product_name or 'our solution'} against the loudest pain in the context (≤ 14 words)
• CTA: "{cta or 'Quick 15-min intro this week?'}"

Rules:
- Keep each line under ~14 words.
- No hype words, no fluff, no subject lines, no greetings.
- Ground it ONLY in the provided context. If context is missing, say what's missing in brackets.

Context:
{promptlab_context}"""

    if section == "Objections & Counters (3 pairs)":
        return f"""List **3 Objections & Counters** grounded in the context.
Format: • Objection — Counter (≤ 20 words). **{tone}** tone.

Context:
{promptlab_context}"""

    if section == "Cold Email (80–120 words)":
        return f"""Write a {len_guide(length)} **cold email** to a {recipient_role or 'decision maker'} in a **{tone}** tone.
Lead with the top pain point; add one benefit; include one CTA: "{cta or 'Open to a 15-min intro?'}".
Plain text. No hype words. Use only the context. If missing details, state what's missing.

Context:
{promptlab_context}"""

    if section == "Job Posting (from findings)":
        return f"""You are a talent partner. Create a LinkedIn-ready **job posting** based on the report findings.
Role: {job_title or 'Recommend the most impactful role'}
Location: {job_location or 'Recommend based on talent availability'}
Type: {job_type or 'Full-time'}

Include:
- 2-sentence company pitch (from report)
- Responsibilities (6–8 bullets, evidence-aligned)
- Requirements (6–8 bullets; skills from findings/stack)
- Nice-to-haves (3–4)
- Impact in first 90 days (3 bullets)
- Application CTA

Use a **{tone}** tone. If context is thin, state assumptions clearly.

Context:
{promptlab_context}"""

    if section == "All Sections (full deliverable)":
        return f"""You are Trident’s Senior Sales Analyst. Produce the following, grounded ONLY in the context:
A. **Executive Hook (1–2 lines)**
B. **3 Key Insights** — each: insight → why it matters → proof [tag]
C. **Sales Move** — persona, offer, CTA (10–14 words)
D. **Objections & Counters** — 3 pairs (≤ 20 words each)
E. **Cold Email (80–120 words)** — {company_name}; plain text; 1 CTA

Tone: **{tone}**.

Context:
{promptlab_context}"""

    # Default fallback
    return f"""Answer in a **{tone}** tone.
Context:
{promptlab_context}
"""

if section == "Custom prompt":
    final_prompt = custom_q.strip() or "Summarize one actionable next step from this report."
else:
    final_prompt = build_prompt(section)
    if custom_q.strip():
        final_prompt += f"\n\nAdditional instruction from user:\n{custom_q.strip()}"

if use_context == "No context (prompt only)":
    final_prompt = final_prompt.split("Context:")[0].strip()
    if custom_q.strip():
        final_prompt += f"\n\n(No context provided)\n{custom_q.strip()}"

col_run_pp, col_save_pp = st.columns([1,1])
with col_run_pp:
    if st.button("Generate", key="pl_generate_btn"):
        result = llm_chat(
            system=("You are an elite sales analyst/creator. Be concise, factual, and only use the given context when provided. "
                    "If context is missing for a claim, say what's missing."),
            user=final_prompt,
            max_tokens=450
        )
        st.markdown("#### Result")
        st.write(result)
        ss["pl_last_result"] = result
with col_save_pp:
    if ss.get("pl_last_result"):
        ss.pl_docx_bytes = docx_bytes_from_text(ss["pl_last_result"])
        st.download_button(
            "Download Result (DOCX)",
            data=ss.pl_docx_bytes,
            file_name=f"{company_name.replace(' ', '_')}_{section.replace(' ', '_')}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="pl_download_btn"
        )
    else:
        st.caption("Generate something first to enable download.")

# ----------------------------------
# Exports
# ----------------------------------
st.divider()
st.subheader("⬇️ Export")

if st.button("Generate FULL Report (DOCX)"):
    full_report = f"""Company Intelligence Report
Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}

Company: {company_name}
Website: {company_url}
Competitors: {", ".join(competitors)}
Region: {region}

=== Executive Summary ===
{quick_summary}

=== Company Snapshot ===
{company_summary}

=== Complaints / Pain Points ===
{complaints_summary}

=== Competitor Radar (Recent Announcements) ===
"""
    for comp, summ in competitor_updates:
        full_report += f"\n--- {comp} ---\n{summ}\n"

    full_report += f"""

=== Opportunity Finder ===
{opportunity_brief}
"""
    ss.full_report_name = f"{company_name.replace(' ','_')}_Sales_Intel.docx"
    ss.full_report_bytes = docx_bytes_from_text(full_report)
    st.success("Full report generated. Download below.")

if ss.full_report_bytes:
    st.download_button(
        "Download FULL Report (DOCX)",
        data=ss.full_report_bytes,
        file_name=ss.full_report_name,
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key="dl_full_report"
    )

# -------------------------
# Summarized Battlecard 
# -------------------------
st.markdown("##### 🪖 Summarized Battlecard ⚔️")
st.caption("Ultra-condensed card + quick comparison matrix built from the sections above.")

def _bc_spec_key() -> str:
    spec = (company_name.strip(), company_url.strip(), tuple([c.strip() for c in competitors]), region.strip(), int(days_back))
    return hashlib.sha1(repr(spec).encode("utf-8")).hexdigest()

def _build_battlecard_docx(company_name: str,
                           company_url: str,
                           competitors: list[str],
                           strengths_bullets: str,
                           weaknesses_bullets: str,
                           opps_bullets: str,
                           matrix_rows: list[tuple[str,str,str,str]]) -> bytes:
    doc = Document()
    doc.add_heading("SALES BATTLECARD", level=1)
    doc.add_paragraph(f"Company: {company_name}")
    doc.add_paragraph(f"Website: {company_url}")
    doc.add_paragraph(f"Competitors: {', '.join(competitors)}")
    doc.add_paragraph("")
    doc.add_heading("✅ Strengths (compressed)", level=2)
    for line in strengths_bullets.splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.add_heading("❌ Weaknesses / Complaints (compressed)", level=2)
    for line in weaknesses_bullets.splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.add_heading("🎯 Sales Opportunities (compressed)", level=2)
    for line in opps_bullets.splitlines():
        if line.strip():
            doc.add_paragraph(line.strip())
    doc.add_heading("⚔️ Comparison Matrix (quick view)", level=2)
    table = doc.add_table(rows=1, cols=4)
    hdr = table.rows[0].cells
    hdr[0].text = "Company"
    hdr[1].text = "Angle"
    hdr[2].text = "Recent move"
    hdr[3].text = "Likely weak spot"
    for name, angle, move, weak in matrix_rows:
        row = table.add_row().cells
        row[0].text = name
        row[1].text = angle
        row[2].text = move
        row[3].text = weak
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()

gen_col, dl_col = st.columns([1, 1])
with gen_col:
    if st.button("🔱 Generate Battlecard", key="gen_battlecard_v2"):
        strengths_bul  = _bc_compress("strengths",   ss.report.get("company_summary", ""),    "bullets")
        weaknesses_bul = _bc_compress("weaknesses",  ss.report.get("complaints_summary", ""), "bullets")
        opps_bul       = _bc_compress("opportunities", ss.report.get("opportunity_brief", ""), "bullets")

        angle_company = _bc_compress("angle",        ss.report.get("company_summary",""), "line")
        move_company  = _bc_compress("recent move",  ss.report.get("opp_sources_text",""), "line")
        weak_company  = _bc_compress("weaknesses",   ss.report.get("complaints_summary",""), "line")

        matrix_rows = [(company_name, angle_company, move_company, weak_company)]
        for cname, ctext in ss.report.get("competitor_updates", []):
            a, m, w = _bc_competitor_line(cname, ctext)
            matrix_rows.append((cname, a, m, w))

        ss.battlecard_name  = f"{company_name.replace(' ', '_')}_Battlecard_Short.docx"
        ss.battlecard_bytes = _build_battlecard_docx(
            company_name, company_url, competitors,
            strengths_bul, weaknesses_bul, opps_bul, matrix_rows
        )
        ss.battlecard_spec = _bc_spec_key()
        st.success("Summarized battlecard generated. Download it from the button on the right.")

with dl_col:
    if ss.get("battlecard_bytes") and ss.get("battlecard_spec") == _bc_spec_key():
        st.download_button(
            "Download BATTLECARD (DOCX)",
            data=ss.battlecard_bytes,
            file_name=ss.battlecard_name,
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key="dl_battlecard_short_v2",
        )
    elif ss.get("battlecard_bytes"):
        st.caption("Inputs changed — please regenerate the battlecard to refresh the file.")

st.markdown("---")
st.caption("© Trident-Productions Studio LLC — 🔱 Trident’s Sales Agent")
