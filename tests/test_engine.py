from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for path in (str(SRC_ROOT), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from data.sample_dataset import get_sample_dataset  # noqa: E402
from elip_engine.api import create_app  # noqa: E402
from elip_engine.evals import evaluate_matcher, evaluate_reason  # noqa: E402
from elip_engine.models import (  # noqa: E402
    CandidateProfile,
    HardExclusion,
    JobPosting,
    MatchReason,
)
from elip_engine.retrieval import (  # noqa: E402
    BaselineMatcher,
    ImprovedConstraintMatcher,
    extract_constraints_from_notes,
    merge_candidate_exclusions,
)
from elip_engine.store import ElipStore, check_job_against_exclusions  # noqa: E402


class TestConstraintExtraction(unittest.TestCase):
    def test_extracts_standard_negative_constraints_and_allowlist(self) -> None:
        notes = (
            "I used to write frontend code, but never take pure frontend again. "
            "No agencies or consulting shops, don't want people management, "
            "no crypto, minimum $140k, and remote or Gurugram only."
        )
        exclusions = extract_constraints_from_notes(notes)
        by_key = {(e.rule_type, e.value): e for e in exclusions}

        self.assertIn(("role_focus", "pure_frontend"), by_key)
        self.assertIn(("company_type", "agency"), by_key)
        self.assertIn(("company_type", "consulting"), by_key)
        self.assertIn(("management_scope", "people_management"), by_key)
        self.assertIn(("domain", "crypto"), by_key)
        self.assertIn(("min_salary", "140000"), by_key)
        self.assertIn(("location_allowlist", "remote,gurugram"), by_key)
        self.assertEqual(
            by_key[("location_allowlist", "remote,gurugram")].allowed_values,
            ["remote", "gurugram"],
        )

    def test_positive_ic_note_does_not_trigger_location_allowlist(self) -> None:
        notes = "Strictly hands-on IC only, no onsite-only offices."
        exclusions = extract_constraints_from_notes(notes)
        rule_types = {e.rule_type for e in exclusions}
        self.assertIn("management_scope", rule_types)
        self.assertIn("work_mode", rule_types)
        self.assertNotIn("location_allowlist", rule_types)


class TestSQLPersistenceAndFiltering(unittest.TestCase):
    def test_sqlite_roundtrip_and_sql_prefilter(self) -> None:
        jobs, scenarios = get_sample_dataset()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test_elip.db"
            store = ElipStore(db_path=db_file)
            try:
                ingested = store.upsert_jobs(jobs)
                self.assertEqual(ingested, 24)
                self.assertEqual(len(store.list_jobs()), 24)
                self.assertGreater(store.vector_index.vocab_size, 50)

                cand = scenarios[0].candidate
                merged = merge_candidate_exclusions(cand)
                cand_with_excl = cand.model_copy(update={"hard_exclusions": merged})
                store.upsert_candidate(cand_with_excl)

                reloaded = store.get_candidate(cand.candidate_id)
                self.assertIsNotNone(reloaded)
                assert reloaded is not None
                self.assertEqual(reloaded.name, cand.name)
                self.assertEqual(len(reloaded.hard_exclusions), len(merged))

                eligible = store.query_eligible_jobs(merged)
                eligible_ids = {j.job_id for j in eligible}
                # Trap jobs for cand_01: job_17 (agency+pure_frontend), job_18 (agency+pure_frontend), job_19 (onsite London)
                self.assertNotIn("job_17", eligible_ids)
                self.assertNotIn("job_18", eligible_ids)
                self.assertNotIn("job_19", eligible_ids)
                for expected_id in scenarios[0].expected_relevant_job_ids:
                    self.assertIn(expected_id, eligible_ids)
            finally:
                store.close()

    def test_gold_relevant_jobs_never_violate_candidate_constraints(self) -> None:
        jobs, scenarios = get_sample_dataset()
        jobs_by_id = {j.job_id: j for j in jobs}
        for scenario in scenarios:
            exclusions = merge_candidate_exclusions(scenario.candidate)
            for job_id in scenario.expected_relevant_job_ids:
                violations = check_job_against_exclusions(jobs_by_id[job_id], exclusions)
                self.assertEqual(
                    violations,
                    [],
                    f"{scenario.candidate.candidate_id} expected {job_id} had violations: {violations}",
                )


class TestRetrievalAndReasonEvals(unittest.TestCase):
    def setUp(self) -> None:
        self.jobs, self.scenarios = get_sample_dataset()
        self.store = ElipStore(db_path=":memory:")
        self.store.upsert_jobs(self.jobs)
        self.baseline = BaselineMatcher()
        self.improved = ImprovedConstraintMatcher(use_llm=False)

    def tearDown(self) -> None:
        self.store.close()

    def test_zero_constraint_leakage_in_improved_vs_baseline_leaks(self) -> None:
        baseline_violations = 0
        improved_violations = 0

        for scenario in self.scenarios:
            exclusions = merge_candidate_exclusions(scenario.candidate)
            b_results = self.baseline.match(self.store, scenario.candidate, top_k=3)
            i_results = self.improved.match(self.store, scenario.candidate, top_k=3)

            for r in b_results:
                baseline_violations += len(check_job_against_exclusions(r.job, exclusions))
            for r in i_results:
                self.assertEqual(
                    check_job_against_exclusions(r.job, exclusions),
                    [],
                    f"Improved matcher leaked excluded job {r.job.job_id} for {scenario.candidate.candidate_id}",
                )
                improved_violations += len(check_job_against_exclusions(r.job, exclusions))

        self.assertGreater(baseline_violations, 0)
        self.assertEqual(improved_violations, 0)

    def test_reason_eval_catches_generic_and_hallucinated_reasons(self) -> None:
        cand = self.scenarios[0].candidate
        job = next(j for j in self.jobs if j.job_id == "job_02")  # Gurugram Hybrid EvalStack

        generic_reason = MatchReason(
            headline=f"{job.title} at {job.company_name}",
            explanation=(
                f"Matches your background in Python and PostgreSQL. "
                f"Good fit for the {job.title} role at {job.company_name}."
            ),
            generation_mode="baseline_boilerplate",
        )
        generic_eval = evaluate_reason(generic_reason, cand, job)
        self.assertFalse(generic_eval.is_specific)
        self.assertFalse(generic_eval.overall_pass)
        self.assertTrue(len(generic_eval.generic_phrases_found) >= 1)

        hallucinated_reason = MatchReason(
            headline=f"{job.title} at {job.company_name}",
            explanation=(
                "Since you want to build LLM evaluation harnesses and retrieval pipelines, "
                "this role lets you write Rust CUDA kernels in Berlin."
            ),
            cited_candidate_goals=[cand.wants_next],
            cited_job_facts=["Rust CUDA kernels in Berlin"],
            generation_mode="deterministic_grounded",
        )
        hallucinated_eval = evaluate_reason(hallucinated_reason, cand, job)
        self.assertFalse(hallucinated_eval.is_grounded)
        self.assertFalse(hallucinated_eval.overall_pass)

        # Improved matcher generated reason must pass all checks
        improved_res = self.improved.match(self.store, cand, top_k=1)[0]
        good_eval = evaluate_reason(improved_res.reason, cand, improved_res.job)
        self.assertTrue(good_eval.is_grounded, good_eval.notes)
        self.assertTrue(good_eval.is_specific, good_eval.notes)
        self.assertTrue(good_eval.cites_candidate_goal, good_eval.notes)
        self.assertTrue(good_eval.cites_job_fact, good_eval.notes)
        self.assertTrue(good_eval.overall_pass, good_eval.notes)

    def test_benchmark_consistency_improved_outperforms_baseline(self) -> None:
        base_summary = evaluate_matcher(self.baseline, self.store, self.scenarios, top_k=3)
        imp_summary = evaluate_matcher(self.improved, self.store, self.scenarios, top_k=3)

        self.assertEqual(imp_summary.num_candidates, 8)
        self.assertEqual(imp_summary.num_jobs, 24)
        self.assertGreater(imp_summary.precision_at_3, base_summary.precision_at_3)
        self.assertGreater(imp_summary.mrr, base_summary.mrr)
        self.assertEqual(imp_summary.constraint_violation_rate_pct, 0.0)
        self.assertGreater(base_summary.constraint_violation_rate_pct, 0.0)
        self.assertEqual(imp_summary.reason_groundedness_pct, 100.0)
        self.assertEqual(imp_summary.reason_specificity_pct, 100.0)
        self.assertEqual(base_summary.reason_specificity_pct, 0.0)


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app(db_path=":memory:", seed_sample_data=True)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.app.state.store.close()

    def test_health_and_evals_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        data = health.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["jobs_indexed"], 24)
        self.assertEqual(data["candidates_registered"], 8)

        eval_resp = self.client.post("/evals/run?top_k=3")
        self.assertEqual(eval_resp.status_code, 200)
        ev = eval_resp.json()
        self.assertEqual(ev["improved"]["constraint_violation_rate_pct"], 0.0)
        self.assertEqual(ev["improved"]["reason_groundedness_pct"], 100.0)
        self.assertGreater(ev["deltas"]["precision_at_3_delta"], 0.0)

    def test_candidate_creation_job_ingest_and_match_persistence(self) -> None:
        new_cand = CandidateProfile(
            candidate_id="cand_custom_99",
            name="Test Candidate",
            current_role="Backend Engineer",
            years_experience=4.0,
            skills=["Python", "PostgreSQL", "Docker", "FastAPI"],
            resume_summary="Built payment APIs and Dockerized background workers.",
            wants_next="Build pgvector retrieval pipelines and automated LLM evaluation suites.",
            conversation_notes="No agencies, no pure frontend, no people management, remote only.",
            team_style_preference="high-ownership-ic",
            preferred_locations=["Remote"],
        )
        post_cand = self.client.post("/candidates", json=new_cand.model_dump())
        self.assertEqual(post_cand.status_code, 201)
        returned_cand = post_cand.json()
        self.assertGreaterEqual(len(returned_cand["hard_exclusions"]), 4)

        new_job = JobPosting(
            job_id="job_custom_99",
            company_name="VectorProof",
            title="Founding Retrieval & Eval Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="high-ownership-ic",
            stage="seed",
            salary_min_usd=160000,
            salary_max_usd=200000,
            required_skills=["Python", "PostgreSQL", "pgvector", "FastAPI", "Docker"],
            description="Build pgvector retrieval pipelines and automated LLM evaluation suites.",
            highlights=[
                "owning pgvector retrieval pipelines and automated LLM evaluation suites",
                "shipping FastAPI inference services as a hands-on IC",
            ],
            posted_day="2026-12-10",
        )
        ingest_resp = self.client.post("/jobs/ingest", json={"jobs": [new_job.model_dump()]})
        self.assertEqual(ingest_resp.status_code, 200)
        self.assertEqual(ingest_resp.json()["ingested_count"], 1)
        self.assertEqual(ingest_resp.json()["total_jobs_indexed"], 25)

        match_resp = self.client.get("/match/cand_custom_99?top_k=3&mode=improved")
        self.assertEqual(match_resp.status_code, 200)
        body = match_resp.json()
        self.assertEqual(body["candidate_id"], "cand_custom_99")
        self.assertEqual(len(body["matches"]), 3)
        self.assertEqual(body["matches"][0]["job"]["job_id"], "job_custom_99")
        for m in body["matches"]:
            self.assertEqual(m["violated_exclusions"], [])
            self.assertTrue(m["reason_eval"]["overall_pass"])

        # Verify match decisions and evals were persisted in SQLite
        store: ElipStore = self.app.state.store
        self.assertEqual(store.count_decisions("cand_custom_99"), 3)
        self.assertEqual(store.count_evals("cand_custom_99"), 3)

        missing = self.client.get("/match/nonexistent_candidate")
        self.assertEqual(missing.status_code, 404)


if __name__ == "__main__":
    unittest.main()
