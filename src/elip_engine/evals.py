from __future__ import annotations

import re
import time
from typing import Protocol, Sequence

from elip_engine.models import (
    BenchmarkSummary,
    CandidateProfile,
    CandidateScenario,
    HardExclusion,
    JobPosting,
    MatchReason,
    MatchResult,
    ReasonEvalResult,
)
from elip_engine.retrieval import merge_candidate_exclusions
from elip_engine.store import (
    ElipStore,
    check_job_against_exclusions,
    job_searchable_text,
    tokenize_text,
)

GENERIC_BANNED_PHRASES: tuple[str, ...] = (
    "good fit",
    "great fit",
    "strong fit",
    "perfect fit",
    "matches your background",
    "matches your skills",
    "aligns with your background",
    "aligns with your experience",
    "strong match",
    "exciting opportunity",
    "ideal candidate",
    "relevant experience",
    "leverage your skills",
    "leverage your expertise",
    "dynamic team",
    "fast-paced environment",
)

_GENERIC_GOAL_STOPWORDS = frozenset(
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

_HIGH_SIGNAL_HALLUCINATION_MARKERS = frozenset(
    {
        "rust",
        "cuda",
        "kubernetes",
        "spark",
        "airflow",
        "dbt",
        "react",
        "typescript",
        "pytorch",
        "graphql",
        "kafka",
        "redis",
        "pgvector",
        "looker",
        "berlin",
        "london",
        "tokyo",
        "austin",
        "gurugram",
        "bengaluru",
        "new york",
        "san francisco",
    }
)


class MatcherProtocol(Protocol):
    matcher_name: str

    def match(
        self,
        store: ElipStore,
        candidate: CandidateProfile,
        top_k: int = 3,
    ) -> list[MatchResult]: ...


def evaluate_reason(
    reason: MatchReason,
    candidate: CandidateProfile,
    job: JobPosting,
    exclusions: Optional[Sequence[HardExclusion]] = None,
) -> ReasonEvalResult:
    """Verify groundedness, non-generic specificity, and constraint safety for a match reason."""
    effective_exclusions = (
        list(exclusions) if exclusions is not None else merge_candidate_exclusions(candidate)
    )
    explanation_text = reason.explanation.strip()
    combined_lower = f"{reason.headline} {explanation_text}".lower()
    explanation_lower = explanation_text.lower()

    # 1. Specificity check: reject generic filler templates and overly short strings
    generic_found = [
        phrase
        for phrase in GENERIC_BANNED_PHRASES
        if re.search(rf"\b{re.escape(phrase)}\b", combined_lower)
    ]
    is_specific = len(generic_found) == 0 and len(explanation_text) >= 45

    # 2. Candidate goal grounding check against wants_next (+ team_style_preference)
    goal_source_text = f"{candidate.wants_next} {(candidate.team_style_preference or '').replace('-', ' ')}"
    goal_tokens = set(tokenize_text(goal_source_text, include_bigrams=False)) - _GENERIC_GOAL_STOPWORDS
    if not goal_tokens:
        goal_tokens = set(tokenize_text(candidate.wants_next, include_bigrams=False))

    expl_tokens = set(tokenize_text(explanation_text, include_bigrams=False))
    matched_goal_tokens = goal_tokens & expl_tokens
    required_goal_hits = 1 if len(goal_tokens) <= 2 else 2
    cites_candidate_goal = len(matched_goal_tokens) >= required_goal_hits

    cand_corpus_tokens = set(
        tokenize_text(
            f"{candidate.wants_next} {candidate.conversation_notes} {candidate.resume_summary} {' '.join(candidate.skills)} {candidate.team_style_preference or ''}",
            include_bigrams=False,
        )
    )
    for cited_goal in reason.cited_candidate_goals:
        cg_tokens = set(tokenize_text(cited_goal, include_bigrams=False)) - _GENERIC_GOAL_STOPWORDS
        if cg_tokens and not (cg_tokens & cand_corpus_tokens):
            cites_candidate_goal = False

    # 3. Job fact grounding check (requires concrete facts beyond company_name + title)
    job_fact_corpus = " ".join(
        [
            " ".join(job.required_skills),
            " ".join(job.highlights),
            job.description,
            job.work_mode,
            job.location,
            job.stage,
            job.role_focus.replace("_", " "),
        ]
    )
    job_fact_tokens = set(tokenize_text(job_fact_corpus, include_bigrams=False)) - {
        "role",
        "team",
        "work",
        "working",
        "using",
        "with",
        "startup",
        "engineer",
        "engineering",
    }
    matched_job_tokens = job_fact_tokens & expl_tokens

    job_skills_lower = {s.lower() for s in job.required_skills}
    cited_skill_hits = [s for s in job_skills_lower if re.search(rf"\b{re.escape(s)}\b", explanation_lower)]
    highlight_tokens = set(tokenize_text(" ".join(job.highlights), include_bigrams=False)) - {
        "role",
        "team",
        "work",
        "working",
        "using",
    }
    matched_highlight_tokens = highlight_tokens & expl_tokens

    cites_job_fact = (
        len(matched_job_tokens) >= 2
        and (len(cited_skill_hits) >= 1 or len(matched_highlight_tokens) >= 2)
    )

    # 4. Anti-hallucination check: catch unsupported high-signal entities or contradicted work mode
    job_all_tokens = set(tokenize_text(job_searchable_text(job), include_bigrams=False))
    job_all_text_lower = job_searchable_text(job).lower()
    cand_all_text_lower = (
        f"{candidate.wants_next} {candidate.conversation_notes} {candidate.resume_summary} {' '.join(candidate.skills)}"
    ).lower()

    hallucinations: list[str] = []
    for cited_fact in reason.cited_job_facts:
        cf_tokens = set(tokenize_text(cited_fact, include_bigrams=False)) - {"stack"}
        if cf_tokens and len(cf_tokens & job_all_tokens) == 0:
            hallucinations.append(f"ungrounded cited fact '{cited_fact}'")

    if (
        re.search(r"\bremote\b", explanation_lower)
        and not re.search(r"\b(?:not|non|no)\s+remote\b", explanation_lower)
        and job.work_mode != "remote"
        and "remote" not in candidate.wants_next.lower()
        and "remote" not in candidate.conversation_notes.lower()
    ):
        hallucinations.append(f"claims remote when job work_mode='{job.work_mode}'")

    for marker in _HIGH_SIGNAL_HALLUCINATION_MARKERS:
        if re.search(rf"\b{re.escape(marker)}\b", explanation_lower):
            if not re.search(rf"\b{re.escape(marker)}\b", job_all_text_lower) and not re.search(
                rf"\b{re.escape(marker)}\b", cand_all_text_lower
            ):
                hallucinations.append(f"ungrounded entity '{marker}'")

    is_grounded = cites_candidate_goal and cites_job_fact and len(hallucinations) == 0

    # 5. Constraint violations check
    violated_constraints = check_job_against_exclusions(job, effective_exclusions)

    overall_pass = is_grounded and is_specific and len(violated_constraints) == 0
    note_parts: list[str] = []
    if not cites_candidate_goal:
        note_parts.append("missing candidate wants_next goal")
    if not cites_job_fact:
        note_parts.append("missing concrete job facts")
    if generic_found:
        note_parts.append(f"generic phrases: {generic_found}")
    if hallucinations:
        note_parts.extend(hallucinations)
    if violated_constraints:
        note_parts.append(f"constraint violations: {violated_constraints}")

    return ReasonEvalResult(
        job_id=job.job_id,
        candidate_id=candidate.candidate_id,
        is_grounded=is_grounded,
        cites_candidate_goal=cites_candidate_goal,
        cites_job_fact=cites_job_fact,
        is_specific=is_specific,
        generic_phrases_found=generic_found,
        violated_constraints=violated_constraints,
        overall_pass=overall_pass,
        notes="; ".join(note_parts) if note_parts else "pass",
    )


def evaluate_matcher(
    matcher: MatcherProtocol,
    store: ElipStore,
    scenarios: Sequence[CandidateScenario],
    top_k: int = 3,
) -> BenchmarkSummary:
    """Run automated retrieval, constraint-safety, and reason quality evaluation over scenarios."""
    total_jobs = len(store.list_jobs())
    p3_scores: list[float] = []
    mrr_scores: list[float] = []
    latencies_ms: list[float] = []

    total_recs = 0
    total_violations = 0
    grounded_count = 0
    specific_count = 0
    details: list[dict[str, object]] = []

    for scenario in scenarios:
        cand = scenario.candidate
        expected_set = set(scenario.expected_relevant_job_ids)
        effective_exclusions = merge_candidate_exclusions(cand)

        t0 = time.perf_counter()
        results = matcher.match(store, cand, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        top3 = results[:3]
        denom = float(min(3, total_jobs)) if total_jobs > 0 else 1.0
        hits = sum(1 for r in top3 if r.job.job_id in expected_set)
        p_at_3 = hits / denom
        p3_scores.append(p_at_3)

        rr = 0.0
        for r in results:
            if r.job.job_id in expected_set:
                rr = 1.0 / r.rank
                break
        mrr_scores.append(rr)

        cand_violations = 0
        cand_grounded = 0
        cand_specific = 0

        for r in results:
            ev = evaluate_reason(r.reason, cand, r.job, exclusions=effective_exclusions)
            r.reason_eval = ev
            r.violated_exclusions = list(ev.violated_constraints)
            total_recs += 1
            if ev.violated_constraints:
                total_violations += 1
                cand_violations += 1
            if ev.is_grounded:
                grounded_count += 1
                cand_grounded += 1
            if ev.is_specific:
                specific_count += 1
                cand_specific += 1

        details.append(
            {
                "candidate_id": cand.candidate_id,
                "scenario": scenario.scenario_name,
                "returned_job_ids": [r.job.job_id for r in results],
                "expected_job_ids": scenario.expected_relevant_job_ids,
                "precision_at_3": round(p_at_3, 4),
                "reciprocal_rank": round(rr, 4),
                "violations": cand_violations,
                "grounded": cand_grounded,
                "specific": cand_specific,
                "latency_ms": round(elapsed_ms, 3),
            }
        )

    n_cands = max(1, len(scenarios))
    rec_denom = max(1, total_recs)
    return BenchmarkSummary(
        matcher_name=matcher.matcher_name,
        num_candidates=len(scenarios),
        num_jobs=total_jobs,
        top_k=top_k,
        precision_at_3=round(sum(p3_scores) / n_cands, 4),
        mrr=round(sum(mrr_scores) / n_cands, 4),
        constraint_violation_rate_pct=round((total_violations / rec_denom) * 100.0, 2),
        reason_groundedness_pct=round((grounded_count / rec_denom) * 100.0, 2),
        reason_specificity_pct=round((specific_count / rec_denom) * 100.0, 2),
        avg_latency_ms=round(sum(latencies_ms) / n_cands, 3),
        total_violations=total_violations,
        total_recommendations=total_recs,
        per_candidate_details=details,
    )
