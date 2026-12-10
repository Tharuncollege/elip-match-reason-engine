from __future__ import annotations

import json
import os
import re
from typing import Optional, Sequence

import httpx

from elip_engine.models import (
    CandidateProfile,
    HardExclusion,
    JobPosting,
    MatchReason,
    MatchResult,
)
from elip_engine.store import (
    ElipStore,
    check_job_against_exclusions,
    job_searchable_text,
    tokenize_text,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"[.;!\n]+|,\s*(?=(?:and\s+)?(?:no|never|not|don't|do\s+not|won't|would\s+never|wouldn't|avoid|must\s+be|prefer|remote\s+or)\b)",
    re.IGNORECASE,
)

_NEG_PREFIX = (
    r"(?:\b(?:no|never(?:\s+take|\s+do|\s+work\s+at|\s+touch)?|"
    r"not(?:\s+looking\s+for|\s+interested\s+in)?|"
    r"don't\s+want|do\s+not\s+want|won't\s+do|won't\s+take|"
    r"would\s+never\s+take|wouldn't\s+take|avoid|refuse|hard\s+pass\s+on|"
    r"beyond)\b[^.;!\n]{0,60}?)"
)

_AGENCY_NEG_RE = re.compile(_NEG_PREFIX + r"\b(agenc(?:y|ies)|outsourcing\s+studios?)\b", re.IGNORECASE)
_CONSULTING_NEG_RE = re.compile(_NEG_PREFIX + r"\b(consulting(?:\s+shops?)?)\b", re.IGNORECASE)
_ENTERPRISE_NEG_RE = re.compile(_NEG_PREFIX + r"\b(enterprise(?:\s+compan(?:y|ies))?|big\s+tech)\b", re.IGNORECASE)
_PURE_FRONTEND_NEG_RE = re.compile(
    _NEG_PREFIX + r"\b(pure\s+frontend(?:\s+roles?)?|frontend[- ]only)\b",
    re.IGNORECASE,
)
_PURE_BI_NEG_RE = re.compile(
    _NEG_PREFIX + r"\b(pure\s+bi(?:\s+dashboarding)?|ad[- ]hoc\s+(?:bi\s+)?reporting|manual\s+reporting)\b",
    re.IGNORECASE,
)
_MGMT_NEG_RE = re.compile(
    _NEG_PREFIX + r"\b(people\s+management|engineering\s+manager|head[- ]of\s+roles?|management|direct\s+reports)\b",
    re.IGNORECASE,
)
_IC_ONLY_RE = re.compile(r"\b(?:hands[- ]on\s+)?ic\s+only\b", re.IGNORECASE)
_ONSITE_NEG_RE = re.compile(_NEG_PREFIX + r"\b(onsite(?:[- ]only)?(?:\s+offices?|\s+roles?)?|in[- ]office)\b", re.IGNORECASE)
_PRESEED_NEG_RE = re.compile(_NEG_PREFIX + r"\b(pre[- ]seed)\b", re.IGNORECASE)

_DOMAIN_KEYWORDS = (
    "crypto",
    "web3",
    "defense",
    "surveillance",
    "adtech",
    "gambling",
)

_LOC_REMOTE_OR_CITY_RE = re.compile(
    r"\bremote\s+or\s+([A-Za-z][A-Za-z.-]*(?:\s+[A-Za-z][A-Za-z.-]*)?)\s+only\b",
    re.IGNORECASE,
)
_LOC_CITY_OR_REMOTE_RE = re.compile(
    r"(?:^|\b(?:prefer|must\s+be|open\s+to|either|based\s+in|and)\s+)([A-Za-z][A-Za-z.-]*(?:\s+[A-Za-z][A-Za-z.-]*)?)\s+or\s+remote\s+only\b",
    re.IGNORECASE,
)
_LOC_REMOTE_ONLY_RE = re.compile(r"(?<!or\s)\bremote\s+only\b", re.IGNORECASE)
_MIN_SALARY_K_RE = re.compile(
    r"\b(?:minimum|at\s+least|no\s+less\s+than|below|under)\s*\$?\s*(\d{2,3})\s*k\b",
    re.IGNORECASE,
)
_UNPAID_NEG_RE = re.compile(r"\bno\s+unpaid\b", re.IGNORECASE)

_NON_GOAL_FILLER_TOKENS = frozenset(
    {
        "want",
        "wants",
        "wanting",
        "aim",
        "aiming",
        "looking",
        "move",
        "transition",
        "join",
        "next",
        "role",
        "roles",
        "work",
        "working",
        "build",
        "building",
        "own",
        "owning",
        "startup",
        "startups",
        "engineer",
        "engineering",
        "team",
        "early",
        "stage",
        "end",
        "high",
    }
)


def extract_constraints_from_notes(
    conversation_notes: str,
    preferred_locations: Optional[list[str]] = None,
    min_salary_usd: Optional[int] = None,
) -> list[HardExclusion]:
    """Parse natural-language candidate notes into structured HardExclusion rules."""
    extracted: list[HardExclusion] = []
    seen: set[tuple[str, str]] = set()

    def _add(excl: HardExclusion) -> None:
        key = (excl.rule_type, excl.value.lower())
        if key not in seen:
            seen.add(key)
            extracted.append(excl)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(conversation_notes or "") if c.strip()]
    for clause in clauses:
        m = _AGENCY_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="company_type",
                    operator="not_equals",
                    value="agency",
                    source_phrase=m.group(0).strip(),
                )
            )

        m = _CONSULTING_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="company_type",
                    operator="not_equals",
                    value="consulting",
                    source_phrase=m.group(0).strip(),
                )
            )

        m = _ENTERPRISE_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="company_type",
                    operator="not_equals",
                    value="enterprise",
                    source_phrase=m.group(0).strip(),
                )
            )

        m = _PURE_FRONTEND_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="role_focus",
                    operator="not_equals",
                    value="pure_frontend",
                    source_phrase=m.group(0).strip(),
                )
            )

        m = _PURE_BI_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="role_focus",
                    operator="not_equals",
                    value="pure_bi_reporting",
                    source_phrase=m.group(0).strip(),
                )
            )

        m_mgmt = _MGMT_NEG_RE.search(clause)
        m_ic = _IC_ONLY_RE.search(clause)
        if m_mgmt or m_ic:
            phrase = m_mgmt.group(0).strip() if m_mgmt else m_ic.group(0).strip()
            _add(
                HardExclusion(
                    rule_type="management_scope",
                    operator="is_false",
                    value="people_management",
                    source_phrase=phrase,
                )
            )

        m = _ONSITE_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="work_mode",
                    operator="not_equals",
                    value="onsite",
                    source_phrase=m.group(0).strip(),
                )
            )

        m = _PRESEED_NEG_RE.search(clause)
        if m:
            _add(
                HardExclusion(
                    rule_type="stage",
                    operator="not_equals",
                    value="pre-seed",
                    source_phrase=m.group(0).strip(),
                )
            )

        for dom in _DOMAIN_KEYWORDS:
            dom_re = re.compile(_NEG_PREFIX + rf"\b({re.escape(dom)})\b", re.IGNORECASE)
            dm = dom_re.search(clause)
            if dm:
                _add(
                    HardExclusion(
                        rule_type="domain",
                        operator="excludes_keyword",
                        value=dom,
                        source_phrase=dm.group(0).strip(),
                    )
                )

        loc_m1 = _LOC_REMOTE_OR_CITY_RE.search(clause)
        loc_m2 = _LOC_CITY_OR_REMOTE_RE.search(clause)
        loc_m3 = _LOC_REMOTE_ONLY_RE.search(clause)
        if loc_m1:
            city = loc_m1.group(1).strip().lower()
            allowed = ["remote", city]
            _add(
                HardExclusion(
                    rule_type="location_allowlist",
                    operator="in",
                    value=",".join(allowed),
                    allowed_values=allowed,
                    source_phrase=loc_m1.group(0).strip(),
                )
            )
        elif loc_m2:
            city = loc_m2.group(1).strip().lower()
            allowed = ["remote", city]
            _add(
                HardExclusion(
                    rule_type="location_allowlist",
                    operator="in",
                    value=",".join(allowed),
                    allowed_values=allowed,
                    source_phrase=loc_m2.group(0).strip(),
                )
            )
        elif loc_m3:
            _add(
                HardExclusion(
                    rule_type="location_allowlist",
                    operator="in",
                    value="remote",
                    allowed_values=["remote"],
                    source_phrase=loc_m3.group(0).strip(),
                )
            )

        sal_m = _MIN_SALARY_K_RE.search(clause)
        if sal_m:
            min_val = int(sal_m.group(1)) * 1000
            _add(
                HardExclusion(
                    rule_type="min_salary",
                    operator="gte",
                    value=str(min_val),
                    source_phrase=sal_m.group(0).strip(),
                )
            )
        elif _UNPAID_NEG_RE.search(clause):
            _add(
                HardExclusion(
                    rule_type="min_salary",
                    operator="gte",
                    value="1",
                    source_phrase="no unpaid",
                )
            )

    if min_salary_usd is not None and min_salary_usd > 0:
        _add(
            HardExclusion(
                rule_type="min_salary",
                operator="gte",
                value=str(min_salary_usd),
                source_phrase=f"min_salary_usd>={min_salary_usd}",
            )
        )

    return extracted


def merge_candidate_exclusions(candidate: CandidateProfile) -> list[HardExclusion]:
    """Combine pre-supplied HardExclusions with exclusions parsed from conversation_notes."""
    parsed = extract_constraints_from_notes(
        candidate.conversation_notes,
        preferred_locations=candidate.preferred_locations,
        min_salary_usd=candidate.min_salary_usd,
    )
    merged: list[HardExclusion] = []
    seen: set[tuple[str, str]] = set()
    for excl in [*candidate.hard_exclusions, *parsed]:
        key = (excl.rule_type, excl.value.lower())
        if key not in seen:
            seen.add(key)
            merged.append(excl)
    return merged


class BaselineMatcher:
    """Naive baseline: resume/skills TF-IDF cosine similarity with generic boilerplate reasons."""

    matcher_name = "baseline"

    def match(
        self,
        store: ElipStore,
        candidate: CandidateProfile,
        top_k: int = 3,
    ) -> list[MatchResult]:
        jobs = store.list_jobs()
        if not jobs:
            return []

        query_vec = store.vector_index.encode_weighted_parts(
            [
                (candidate.current_role, 1.2),
                (" ".join(candidate.skills), 1.5),
                (candidate.resume_summary, 1.3),
            ]
        )
        cosine_scores = store.vector_index.cosine_scores(query_vec)

        ranked_pairs = sorted(
            jobs,
            key=lambda j: (cosine_scores.get(j.job_id, 0.0), j.posted_day, j.job_id),
            reverse=True,
        )[:top_k]

        effective_exclusions = merge_candidate_exclusions(candidate)
        skills_preview = ", ".join(candidate.skills[:3]) if candidate.skills else candidate.current_role

        results: list[MatchResult] = []
        for idx, job in enumerate(ranked_pairs, start=1):
            sim = round(cosine_scores.get(job.job_id, 0.0), 4)
            violations = check_job_against_exclusions(job, effective_exclusions)
            reason = MatchReason(
                headline=f"{job.title} at {job.company_name}",
                explanation=(
                    f"Matches your background in {skills_preview}. "
                    f"Good fit for the {job.title} role at {job.company_name}."
                ),
                cited_candidate_goals=[],
                cited_job_facts=[job.title, job.company_name],
                generation_mode="baseline_boilerplate",
            )
            results.append(
                MatchResult(
                    job=job,
                    rank=idx,
                    score=sim,
                    score_breakdown={"resume_cosine": sim},
                    reason=reason,
                    violated_exclusions=violations,
                )
            )
        return results


def _format_goal_clause(wants_next: str) -> str:
    """Format candidate.wants_next into a fluent phrase while preserving exact goal terms."""
    cleaned = wants_next.strip().rstrip(".")
    cleaned = re.sub(
        r"^(?:i\s+want\s+to|i'd\s+like\s+to|looking\s+to|want\s+to|aiming\s+to)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not cleaned:
        return "your next startup engineering step"

    first_word = cleaned.split()[0]
    if not first_word.isupper() and first_word not in {"PostgreSQL", "FastAPI", "PyTorch", "Looker"}:
        cleaned = cleaned[0].lower() + cleaned[1:]

    noun_lead_re = re.compile(
        r"^(?:hands-on|product-minded|individual\s+contributor|a\s+|an\s+)",
        re.IGNORECASE,
    )
    if noun_lead_re.match(cleaned):
        if cleaned.lower().startswith(("a ", "an ")):
            return f"you're looking for {cleaned}"
        return f"you're looking for a {cleaned}"
    return f"you're aiming to {cleaned}"


def _pick_best_highlight(candidate: CandidateProfile, job: JobPosting) -> str:
    """Select the job highlight with highest overlap with candidate's forward-looking intent."""
    goal_tokens = set(tokenize_text(candidate.wants_next, include_bigrams=False))
    skill_tokens = set(tokenize_text(" ".join(candidate.skills), include_bigrams=False))
    target_tokens = goal_tokens | skill_tokens

    candidates = list(job.highlights)
    if not candidates:
        sentences = [s.strip() for s in re.split(r"[.!?]+", job.description) if len(s.strip()) > 15]
        candidates = sentences[:2] if sentences else [job.title]

    best = max(
        candidates,
        key=lambda h: (
            len(set(tokenize_text(h, include_bigrams=False)) & goal_tokens),
            len(set(tokenize_text(h, include_bigrams=False)) & target_tokens),
        ),
    ).strip().rstrip(".")

    first_word = best.split()[0] if best else ""
    if first_word and not first_word.isupper() and first_word not in {"PostgreSQL", "FastAPI", "PyTorch", "NumPy"}:
        best = best[0].lower() + best[1:]
    return best


def _build_deterministic_reason(
    candidate: CandidateProfile,
    job: JobPosting,
    exclusions: Sequence[HardExclusion],
) -> MatchReason:
    """Generate a friend-style, concrete, zero-fluff plain-English match reason."""
    goal_sentence = _format_goal_clause(candidate.wants_next)
    highlight_clause = _pick_best_highlight(candidate, job)

    cand_terms = {s.lower() for s in candidate.skills} | set(
        tokenize_text(candidate.wants_next, include_bigrams=False)
    )
    prioritized_skills = [s for s in job.required_skills if s.lower() in cand_terms]
    remaining_skills = [s for s in job.required_skills if s not in prioritized_skills]
    cited_skills = (prioritized_skills + remaining_skills)[:3]
    skills_str = ", ".join(cited_skills) if cited_skills else "Python"

    stage_label = job.stage.upper() if job.stage.lower() in {"ai", "ml"} else job.stage.replace("-", " ").title()
    if job.work_mode == "remote" and "remote" in job.location.lower():
        env_phrase = f"{stage_label} {job.location} team"
    else:
        env_phrase = f"{stage_label} {job.work_mode} team in {job.location}"

    constraint_notes: list[str] = []
    excl_types = {e.rule_type for e in exclusions}
    excl_values = {(e.rule_type, e.value.lower()) for e in exclusions}
    if "management_scope" in excl_types and not job.is_people_management:
        constraint_notes.append("100% hands-on IC scope (no people management)")
    if ("company_type", "agency") in excl_values and job.company_type != "agency":
        constraint_notes.append("in-house product ownership rather than agency work")
    if ("role_focus", "pure_frontend") in excl_values and job.role_focus != "pure_frontend":
        constraint_notes.append("real backend/AI depth beyond pure UI")

    extra_clause = f" with {constraint_notes[0]}" if constraint_notes else ""

    explanation = (
        f"Since {goal_sentence}, {job.company_name}'s {job.title} role puts you directly on "
        f"{highlight_clause}. It's a {env_phrase} working with {skills_str}{extra_clause}."
    )
    headline = f"{job.title} @ {job.company_name} — {job.work_mode.capitalize()} ({job.location})"

    cited_facts = [highlight_clause, env_phrase, f"stack: {skills_str}"]

    return MatchReason(
        headline=headline,
        explanation=explanation,
        cited_candidate_goals=[candidate.wants_next.strip().rstrip(".")],
        cited_job_facts=cited_facts,
        generation_mode="deterministic_grounded",
    )


def _try_llm_reason(
    candidate: CandidateProfile,
    job: JobPosting,
    exclusions: Sequence[HardExclusion],
) -> Optional[MatchReason]:
    """Optional OpenAI/Gemini HTTP hook via httpx; returns None if unconfigured or unreachable."""
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not openai_key and not gemini_key:
        return None

    prompt = (
        "Write a warm, direct, friend-style 2-sentence job match reason.\n"
        "Rules: Cite at least one explicit candidate goal from wants_next and at least two concrete "
        "facts from the job posting (highlights, stack, stage, or location). "
        "Never use generic phrases like 'good fit', 'great fit', 'matches your background', or 'exciting opportunity'.\n"
        f"Candidate wants_next: {candidate.wants_next}\n"
        f"Candidate exclusions: {[e.source_phrase or e.value for e in exclusions]}\n"
        f"Job: {job.title} at {job.company_name} ({job.stage}, {job.work_mode}, {job.location})\n"
        f"Skills: {', '.join(job.required_skills)}\n"
        f"Highlights: {'; '.join(job.highlights)}\n"
        "Return strict JSON: {\"headline\": \"...\", \"explanation\": \"...\"}"
    )

    try:
        with httpx.Client(timeout=6.0) as client:
            if openai_key:
                resp = client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": os.getenv("ELIP_OPENAI_MODEL", "gpt-4o-mini"),
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                parsed = json.loads(content)
                return MatchReason(
                    headline=str(parsed["headline"]),
                    explanation=str(parsed["explanation"]),
                    cited_candidate_goals=[candidate.wants_next],
                    cited_job_facts=list(job.highlights[:2]) + list(job.required_skills[:2]),
                    generation_mode="llm_openai",
                )

            if gemini_key:
                model = os.getenv("ELIP_GEMINI_MODEL", "gemini-2.0-flash")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
                resp = client.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.2,
                            "responseMimeType": "application/json",
                        },
                    },
                )
                resp.raise_for_status()
                text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                return MatchReason(
                    headline=str(parsed["headline"]),
                    explanation=str(parsed["explanation"]),
                    cited_candidate_goals=[candidate.wants_next],
                    cited_job_facts=list(job.highlights[:2]) + list(job.required_skills[:2]),
                    generation_mode="llm_gemini",
                )
    except Exception:
        return None
    return None


class ImprovedConstraintMatcher:
    """Constraint-aware SQL pre-filter + hybrid vector/BM25 intent ranking + grounded reasons."""

    matcher_name = "improved_constraint_hybrid"

    def __init__(self, use_llm: bool = False) -> None:
        self.use_llm = use_llm

    @staticmethod
    def _trajectory_alignment(candidate: CandidateProfile, job: JobPosting) -> float:
        wants_tokens = set(tokenize_text(candidate.wants_next, include_bigrams=False))
        wants_clean = wants_tokens - _NON_GOAL_FILLER_TOKENS
        if not wants_clean:
            return 0.0

        job_core_tokens = set(
            tokenize_text(
                f"{job.title} {job.role_focus.replace('_', ' ')} {' '.join(job.highlights)}",
                include_bigrams=False,
            )
        )
        title_hl_ratio = len(wants_clean & job_core_tokens) / max(1, min(len(wants_clean), 6))

        ai_signals = {
            "llm", "eval", "evaluation", "harnesses", "rag", "retrieval", "pgvector",
            "vector", "agent", "agents", "agentic", "orchestration", "copilot", "nlp",
            "inference", "gpu", "serving", "runtime", "ranking", "recommendation",
            "matching", "ai", "ml",
        }
        data_signals = {
            "dbt", "analytics", "warehouse", "warehouses", "pipeline", "pipelines",
            "ingestion", "streaming", "spark", "airflow", "etl", "search",
        }
        backend_signals = {
            "backend", "distributed", "queues", "multi-tenant", "postgresql",
            "fastapi", "api", "infra", "infrastructure", "systems",
        }

        focus_bonus = 0.0
        if wants_clean & ai_signals and job.role_focus in {"applied_ai", "backend_ml", "ml_systems"}:
            focus_bonus = 1.0
        elif wants_clean & data_signals and job.role_focus in {"data_infra", "data_analytics", "backend_ml"}:
            focus_bonus = 1.0
        elif wants_clean & backend_signals and job.role_focus in {"backend_ml", "data_infra", "applied_ai"}:
            focus_bonus = 0.85

        return min(1.0, 0.55 * min(1.0, title_hl_ratio) + 0.45 * focus_bonus)

    @staticmethod
    def _overlap_score(candidate: CandidateProfile, job: JobPosting) -> float:
        wants_tokens = set(tokenize_text(candidate.wants_next, include_bigrams=False)) - _NON_GOAL_FILLER_TOKENS
        job_tokens = set(tokenize_text(job_searchable_text(job), include_bigrams=False))
        goal_overlap = len(wants_tokens & job_tokens) / max(1, min(len(wants_tokens), 8))

        cand_skills = {s.lower() for s in candidate.skills} | wants_tokens
        job_skills = {s.lower() for s in job.required_skills}
        skill_overlap = len(cand_skills & job_skills) / max(1, len(job_skills))
        return min(1.0, 0.65 * min(1.0, goal_overlap) + 0.35 * skill_overlap)

    @staticmethod
    def _environment_fit(candidate: CandidateProfile, job: JobPosting) -> float:
        fit = 0.0
        if candidate.team_style_preference and candidate.team_style_preference == job.team_style:
            fit += 0.50
        elif (
            candidate.team_style_preference == "0-to-1-builder"
            and job.stage in {"pre-seed", "seed"}
        ):
            fit += 0.30

        pref_locs = [loc.lower() for loc in candidate.preferred_locations]
        if pref_locs:
            if ("remote" in pref_locs and job.work_mode == "remote") or any(
                loc != "remote" and loc in job.location.lower() for loc in pref_locs
            ):
                fit += 0.30
        elif job.work_mode == "remote":
            fit += 0.15

        if not job.is_people_management and (
            candidate.team_style_preference in {"high-ownership-ic", "0-to-1-builder", "infra-scale"}
            or "ic" in candidate.wants_next.lower()
            or "hands-on" in candidate.wants_next.lower()
        ):
            fit += 0.20
        return min(1.0, fit)

    def match(
        self,
        store: ElipStore,
        candidate: CandidateProfile,
        top_k: int = 3,
    ) -> list[MatchResult]:
        exclusions = merge_candidate_exclusions(candidate)
        eligible_jobs = store.query_eligible_jobs(exclusions)
        if not eligible_jobs:
            return []

        eligible_ids = [j.job_id for j in eligible_jobs]
        query_vec = store.vector_index.encode_weighted_parts(
            [
                (candidate.wants_next, 3.0),
                (" ".join(candidate.skills), 1.4),
                ((candidate.team_style_preference or "").replace("-", " "), 1.2),
                (candidate.resume_summary, 0.7),
            ]
        )
        cosine_scores = store.vector_index.cosine_scores(query_vec, subset_job_ids=eligible_ids)

        scored: list[tuple[float, dict[str, float], JobPosting]] = []
        for job in eligible_jobs:
            cos_sim = cosine_scores.get(job.job_id, 0.0)
            ovl = self._overlap_score(candidate, job)
            traj = self._trajectory_alignment(candidate, job)
            env = self._environment_fit(candidate, job)
            total = round(0.42 * cos_sim + 0.28 * ovl + 0.20 * traj + 0.10 * env, 4)
            breakdown = {
                "intent_cosine": round(cos_sim, 4),
                "goal_skill_overlap": round(ovl, 4),
                "trajectory_alignment": round(traj, 4),
                "environment_fit": round(env, 4),
            }
            scored.append((total, breakdown, job))

        scored.sort(key=lambda item: (item[0], item[2].posted_day, item[2].job_id), reverse=True)
        top_items = scored[:top_k]

        results: list[MatchResult] = []
        for rank_idx, (total_score, breakdown, job) in enumerate(top_items, start=1):
            reason: Optional[MatchReason] = None
            if self.use_llm:
                reason = _try_llm_reason(candidate, job, exclusions)
            if reason is None:
                reason = _build_deterministic_reason(candidate, job, exclusions)

            results.append(
                MatchResult(
                    job=job,
                    rank=rank_idx,
                    score=total_score,
                    score_breakdown=breakdown,
                    reason=reason,
                    violated_exclusions=[],
                )
            )
        return results
