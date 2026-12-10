"""Elip Match & Reason Engine package."""

from elip_engine.evals import evaluate_matcher, evaluate_reason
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
from elip_engine.retrieval import (
    BaselineMatcher,
    ImprovedConstraintMatcher,
    extract_constraints_from_notes,
    merge_candidate_exclusions,
)
from elip_engine.store import ElipStore, check_job_against_exclusions

__all__ = [
    "BaselineMatcher",
    "BenchmarkSummary",
    "CandidateProfile",
    "CandidateScenario",
    "ElipStore",
    "HardExclusion",
    "ImprovedConstraintMatcher",
    "JobPosting",
    "MatchReason",
    "MatchResult",
    "ReasonEvalResult",
    "check_job_against_exclusions",
    "evaluate_matcher",
    "evaluate_reason",
    "extract_constraints_from_notes",
    "merge_candidate_exclusions",
]
