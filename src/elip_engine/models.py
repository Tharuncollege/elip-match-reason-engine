from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class HardExclusion(BaseModel):
    """Structured negative constraint extracted from candidate conversations."""

    model_config = ConfigDict(extra="forbid")

    rule_type: Literal[
        "company_type",
        "role_focus",
        "management_scope",
        "location_allowlist",
        "work_mode",
        "domain",
        "stage",
        "min_salary",
        "keyword",
    ]
    operator: Literal[
        "not_equals",
        "not_in",
        "in",
        "is_false",
        "excludes_keyword",
        "gte",
    ] = "not_equals"
    value: str
    allowed_values: list[str] = Field(default_factory=list)
    source_phrase: str = ""
    severity: Literal["hard", "soft"] = "hard"


class CandidateProfile(BaseModel):
    """Candidate state combining resume background, next-role intent, and hard exclusions."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    name: str
    current_role: str
    years_experience: float = 0.0
    skills: list[str] = Field(default_factory=list)
    resume_summary: str
    wants_next: str
    conversation_notes: str = ""
    team_style_preference: Optional[str] = None
    preferred_locations: list[str] = Field(default_factory=list)
    min_salary_usd: Optional[int] = None
    hard_exclusions: list[HardExclusion] = Field(default_factory=list)


class JobPosting(BaseModel):
    """Daily ingested startup job posting with structured pre-filter attributes."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    company_name: str
    title: str
    company_type: str = "product_startup"
    role_focus: str = "fullstack"
    is_people_management: bool = False
    work_mode: Literal["remote", "hybrid", "onsite"] = "hybrid"
    location: str = "Remote"
    team_style: str = "high-ownership-ic"
    stage: str = "seed"
    salary_min_usd: Optional[int] = None
    salary_max_usd: Optional[int] = None
    required_skills: list[str] = Field(default_factory=list)
    description: str
    highlights: list[str] = Field(default_factory=list)
    posted_day: str = "2026-12-10"


class MatchReason(BaseModel):
    """Plain-English explanation placed beside a recommended role."""

    model_config = ConfigDict(extra="forbid")

    headline: str
    explanation: str
    cited_candidate_goals: list[str] = Field(default_factory=list)
    cited_job_facts: list[str] = Field(default_factory=list)
    generation_mode: Literal[
        "deterministic_grounded",
        "llm_openai",
        "llm_gemini",
        "baseline_boilerplate",
    ] = "deterministic_grounded"


class ReasonEvalResult(BaseModel):
    """Automated verification score for groundedness, specificity, and safety."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    candidate_id: str
    is_grounded: bool
    cites_candidate_goal: bool
    cites_job_fact: bool
    is_specific: bool
    generic_phrases_found: list[str] = Field(default_factory=list)
    violated_constraints: list[str] = Field(default_factory=list)
    overall_pass: bool
    notes: str = ""


class MatchResult(BaseModel):
    """Ranked match output including score decomposition, reason, and eval audit."""

    model_config = ConfigDict(extra="forbid")

    job: JobPosting
    rank: int
    score: float
    score_breakdown: dict[str, float] = Field(default_factory=dict)
    reason: MatchReason
    violated_exclusions: list[str] = Field(default_factory=list)
    reason_eval: Optional[ReasonEvalResult] = None


class CandidateScenario(BaseModel):
    """Labeled benchmark scenario mapping a candidate profile to expected relevant jobs."""

    model_config = ConfigDict(extra="forbid")

    scenario_name: str
    candidate: CandidateProfile
    expected_relevant_job_ids: list[str]


class BenchmarkSummary(BaseModel):
    """Aggregate comparison metrics produced by the evaluation harness."""

    model_config = ConfigDict(extra="forbid")

    matcher_name: str
    num_candidates: int
    num_jobs: int
    top_k: int = 3
    precision_at_3: float
    mrr: float
    constraint_violation_rate_pct: float
    reason_groundedness_pct: float
    reason_specificity_pct: float
    avg_latency_ms: float
    total_violations: int = 0
    total_recommendations: int = 0
    per_candidate_details: list[dict[str, Any]] = Field(default_factory=list)


class JobIngestRequest(BaseModel):
    """Batch job ingestion request payload."""

    model_config = ConfigDict(extra="forbid")

    jobs: list[JobPosting]


class JobIngestResponse(BaseModel):
    """Batch job ingestion summary."""

    ingested_count: int
    total_jobs_indexed: int
    vocab_size: int


class MatchResponse(BaseModel):
    """API response for candidate matching."""

    candidate_id: str
    matcher: str
    extracted_exclusions: list[HardExclusion] = Field(default_factory=list)
    eligible_job_count: int
    latency_ms: float
    matches: list[MatchResult]


class EvalRunResponse(BaseModel):
    """API response comparing Baseline vs Improved matchers across scenarios."""

    baseline: BenchmarkSummary
    improved: BenchmarkSummary
    deltas: dict[str, float]
