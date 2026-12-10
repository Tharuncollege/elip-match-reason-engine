from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query

from elip_engine.evals import evaluate_matcher, evaluate_reason
from elip_engine.models import (
    CandidateProfile,
    EvalRunResponse,
    JobIngestRequest,
    JobIngestResponse,
    MatchResponse,
)
from elip_engine.retrieval import (
    BaselineMatcher,
    ImprovedConstraintMatcher,
    merge_candidate_exclusions,
)
from elip_engine.store import ElipStore

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _load_default_scenarios():
    from data.sample_dataset import get_sample_dataset

    return get_sample_dataset()


def create_app(
    db_path: Optional[str | Path] = None,
    seed_sample_data: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application backed by ElipStore."""
    resolved_db = db_path if db_path is not None else os.getenv("ELIP_DB_PATH", ":memory:")
    store = ElipStore(db_path=resolved_db)
    baseline_matcher = BaselineMatcher()
    improved_matcher = ImprovedConstraintMatcher(use_llm=False)

    if seed_sample_data and not store.list_jobs():
        jobs, scenarios = _load_default_scenarios()
        store.upsert_jobs(jobs)
        for scenario in scenarios:
            cand = scenario.candidate.model_copy(
                update={"hard_exclusions": merge_candidate_exclusions(scenario.candidate)}
            )
            store.upsert_candidate(cand)

    app = FastAPI(
        title="Elip Match & Reason Engine",
        description=(
            "Constraint-aware candidate-to-startup matching engine with plain-English grounded "
            "reason generation and automated evaluation harness."
        ),
        version="0.1.0",
    )
    app.state.store = store
    app.state.baseline_matcher = baseline_matcher
    app.state.improved_matcher = improved_matcher

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "jobs_indexed": len(store.list_jobs()),
            "candidates_registered": len(store.list_candidates()),
            "vocab_size": store.vector_index.vocab_size,
        }

    @app.post("/candidates", response_model=CandidateProfile, status_code=201)
    def upsert_candidate(candidate: CandidateProfile) -> CandidateProfile:
        merged_exclusions = merge_candidate_exclusions(candidate)
        enriched = candidate.model_copy(update={"hard_exclusions": merged_exclusions})
        return store.upsert_candidate(enriched)

    @app.post("/jobs/ingest", response_model=JobIngestResponse)
    def ingest_jobs(payload: JobIngestRequest) -> JobIngestResponse:
        count = store.upsert_jobs(payload.jobs)
        return JobIngestResponse(
            ingested_count=count,
            total_jobs_indexed=len(store.list_jobs()),
            vocab_size=store.vector_index.vocab_size,
        )

    @app.get("/match/{candidate_id}", response_model=MatchResponse)
    def match_candidate(
        candidate_id: str,
        top_k: int = Query(default=3, ge=1, le=20),
        mode: Literal["improved", "baseline"] = Query(default="improved"),
        use_llm: bool = Query(default=False),
    ) -> MatchResponse:
        candidate = store.get_candidate(candidate_id)
        if candidate is None:
            raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found")

        exclusions = merge_candidate_exclusions(candidate)
        t0 = time.perf_counter()

        if mode == "baseline":
            results = baseline_matcher.match(store, candidate, top_k=top_k)
            eligible_count = len(store.list_jobs())
            matcher_label = baseline_matcher.matcher_name
        else:
            matcher = (
                ImprovedConstraintMatcher(use_llm=True)
                if use_llm
                else improved_matcher
            )
            results = matcher.match(store, candidate, top_k=top_k)
            eligible_count = len(store.query_eligible_jobs(exclusions))
            matcher_label = matcher.matcher_name

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        for r in results:
            ev = evaluate_reason(r.reason, candidate, r.job, exclusions=exclusions)
            r.reason_eval = ev
            r.violated_exclusions = list(ev.violated_constraints)

        store.record_match_and_evals(candidate_id, matcher_label, results, latency_ms)

        return MatchResponse(
            candidate_id=candidate_id,
            matcher=matcher_label,
            extracted_exclusions=exclusions,
            eligible_job_count=eligible_count,
            latency_ms=latency_ms,
            matches=results,
        )

    @app.post("/evals/run", response_model=EvalRunResponse)
    def run_evals(top_k: int = Query(default=3, ge=1, le=10)) -> EvalRunResponse:
        jobs, scenarios = _load_default_scenarios()
        if not store.list_jobs():
            store.upsert_jobs(jobs)

        baseline_summary = evaluate_matcher(baseline_matcher, store, scenarios, top_k=top_k)
        improved_summary = evaluate_matcher(improved_matcher, store, scenarios, top_k=top_k)

        deltas = {
            "precision_at_3_delta": round(
                improved_summary.precision_at_3 - baseline_summary.precision_at_3, 4
            ),
            "mrr_delta": round(improved_summary.mrr - baseline_summary.mrr, 4),
            "constraint_violation_rate_pct_delta": round(
                improved_summary.constraint_violation_rate_pct
                - baseline_summary.constraint_violation_rate_pct,
                2,
            ),
            "reason_groundedness_pct_delta": round(
                improved_summary.reason_groundedness_pct
                - baseline_summary.reason_groundedness_pct,
                2,
            ),
            "reason_specificity_pct_delta": round(
                improved_summary.reason_specificity_pct
                - baseline_summary.reason_specificity_pct,
                2,
            ),
        }
        return EvalRunResponse(
            baseline=baseline_summary,
            improved=improved_summary,
            deltas=deltas,
        )

    return app


app = create_app()
