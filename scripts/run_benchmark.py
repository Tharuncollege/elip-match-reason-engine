from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (str(SRC_ROOT), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from data.sample_dataset import get_sample_dataset  # noqa: E402
from elip_engine.evals import evaluate_matcher  # noqa: E402
from elip_engine.retrieval import BaselineMatcher, ImprovedConstraintMatcher  # noqa: E402
from elip_engine.store import ElipStore  # noqa: E402


def main() -> None:
    jobs, scenarios = get_sample_dataset()
    store = ElipStore(db_path=":memory:")
    try:
        store.upsert_jobs(jobs)

        baseline = BaselineMatcher()
        improved = ImprovedConstraintMatcher(use_llm=False)

        base_summary = evaluate_matcher(baseline, store, scenarios, top_k=3)
        imp_summary = evaluate_matcher(improved, store, scenarios, top_k=3)

        print("=" * 78)
        print("Elip Match & Reason Engine — Baseline vs Improved Benchmark")
        print(f"Dataset: {imp_summary.num_candidates} candidate scenarios | {imp_summary.num_jobs} startup jobs | top_k={imp_summary.top_k}")
        print("=" * 78)
        header = f"{'Metric':<34} {'Baseline':>14} {'Improved':>14} {'Delta':>14}"
        print(header)
        print("-" * 78)

        rows = [
            (
                "Precision@3",
                f"{base_summary.precision_at_3:.4f}",
                f"{imp_summary.precision_at_3:.4f}",
                f"{imp_summary.precision_at_3 - base_summary.precision_at_3:+.4f}",
            ),
            (
                "MRR",
                f"{base_summary.mrr:.4f}",
                f"{imp_summary.mrr:.4f}",
                f"{imp_summary.mrr - base_summary.mrr:+.4f}",
            ),
            (
                "Constraint Violation Rate (%)",
                f"{base_summary.constraint_violation_rate_pct:.2f}%",
                f"{imp_summary.constraint_violation_rate_pct:.2f}%",
                f"{imp_summary.constraint_violation_rate_pct - base_summary.constraint_violation_rate_pct:+.2f}%",
            ),
            (
                "Reason Groundedness (%)",
                f"{base_summary.reason_groundedness_pct:.2f}%",
                f"{imp_summary.reason_groundedness_pct:.2f}%",
                f"{imp_summary.reason_groundedness_pct - base_summary.reason_groundedness_pct:+.2f}%",
            ),
            (
                "Reason Specificity (%)",
                f"{base_summary.reason_specificity_pct:.2f}%",
                f"{imp_summary.reason_specificity_pct:.2f}%",
                f"{imp_summary.reason_specificity_pct - base_summary.reason_specificity_pct:+.2f}%",
            ),
            (
                "Avg Latency (ms)",
                f"{base_summary.avg_latency_ms:.3f}",
                f"{imp_summary.avg_latency_ms:.3f}",
                f"{imp_summary.avg_latency_ms - base_summary.avg_latency_ms:+.3f}",
            ),
        ]
        for label, b_val, i_val, d_val in rows:
            print(f"{label:<34} {b_val:>14} {i_val:>14} {d_val:>14}")

        print("-" * 78)
        print(
            f"Violations: Baseline={base_summary.total_violations}/{base_summary.total_recommendations} | "
            f"Improved={imp_summary.total_violations}/{imp_summary.total_recommendations}"
        )

        # Print sample top-1 reason comparison for cand_01
        sample_cand = scenarios[0].candidate
        base_top1 = baseline.match(store, sample_cand, top_k=1)[0]
        imp_top1 = improved.match(store, sample_cand, top_k=1)[0]
        print("\nSample Reason Comparison (cand_01 — Aarav Mehta):")
        print(f"  Baseline Top-1 : [{base_top1.job.job_id}] {base_top1.job.title} @ {base_top1.job.company_name}")
        print(f"    Reason       : {base_top1.reason.explanation}")
        print(f"    Violations   : {base_top1.violated_exclusions}")
        print(f"  Improved Top-1 : [{imp_top1.job.job_id}] {imp_top1.job.title} @ {imp_top1.job.company_name}")
        print(f"    Reason       : {imp_top1.reason.explanation}")
        print(f"    Violations   : {imp_top1.violated_exclusions}")

        print("\nJSON_SUMMARY:")
        print(
            json.dumps(
                {
                    "baseline": base_summary.model_dump(exclude={"per_candidate_details"}),
                    "improved": imp_summary.model_dump(exclude={"per_candidate_details"}),
                },
                indent=2,
            )
        )
    finally:
        store.close()


if __name__ == "__main__":
    main()
