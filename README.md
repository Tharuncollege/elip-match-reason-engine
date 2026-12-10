# Elip Match & Reason Engine

A constraint-aware startup talent retrieval, plain-English reason generation, and automated evaluation engine built with **Python**, **FastAPI**, **SQL (PostgreSQL 16 + pgvector / SQLite)**, **NumPy**, and **Docker**.

## Elip AI Problem Context

Traditional job matchers rank candidates purely by keyword or embedding similarity against historical resume text. In startup recruiting, that breaks in three ways:

1. **Resumes reflect the past, not the next step:** A backend/AI engineer who previously wrote React dashboards gets bombarded with frontend-only jobs.
2. **Negative constraints are ignored:** Hard dealbreakers shared in conversation (*"no agencies"*, *"never take pure frontend"*, *"don't want people management"*, *"remote or Gurugram only"*) leak into top recommendations.
3. **Generic reasons destroy candidate trust:** Boilerplate explanations like *"Matches your background in Python. Good fit for..."* fail to explain *why* a specific role fits where the candidate wants to go next.

This engine operationalizes **"Good matches have reasons"** through three components:
- Structured negative-constraint extraction from candidate conversations into SQL-enforceable `HardExclusion` rules.
- Hard SQL/attribute pre-filtering followed by hybrid NumPy TF-IDF cosine + goal/skill overlap + trajectory ranking.
- Grounded, friend-style plain-English match explanations verified by an automated evaluation harness.

---

## Architecture: Baseline vs System Improvement

| Stage | `BaselineMatcher` | `ImprovedConstraintMatcher` |
|---|---|---|
| **Preference Parsing** | Ignores `conversation_notes` & `hard_exclusions` | `extract_constraints_from_notes()` parses negation & location allowlists into `HardExclusion` rows |
| **Candidate Filtering** | Searches all `job_postings` | Hard SQL `WHERE` pre-filtering (`company_type`, `role_focus`, `is_people_management`, `work_mode`, `location`, `salary_max_usd`) + boundary domain checks |
| **Vector & Ranking** | Resume + skills TF-IDF cosine similarity | Hybrid: weighted `wants_next` intent NumPy cosine (`0.42`) + goal/skill overlap (`0.28`) + trajectory alignment (`0.20`) + team/location fit (`0.10`) |
| **Reason Generation** | Boilerplate template (`"Matches your background..."`) | Grounded friend-style generator citing `wants_next` + concrete job highlights/stack/stage (with optional `OPENAI_API_KEY` / `GEMINI_API_KEY` hook via `httpx`) |
| **Verification** | Unchecked | `evals.py` checks Constraint Violation Rate, Groundedness, Anti-Hallucination, and Non-Generic Specificity |

### Project Structure

```text
elip-match-reason-engine/
├── data/
│   └── sample_dataset.py       # 8 startup candidate scenarios + 24 postings (incl. trap roles)
├── scripts/
│   └── run_benchmark.py        # Baseline vs Improved benchmark runner
├── sql/
│   └── schema_postgres.sql     # Production PostgreSQL 16 + pgvector schema & indexes
├── src/elip_engine/
│   ├── api.py                  # FastAPI endpoints (/health, /candidates, /jobs/ingest, /match/{id}, /evals/run)
│   ├── evals.py                # Automated CVR, P@3, MRR, groundedness & specificity harness
│   ├── models.py               # Pydantic v2 schemas
│   ├── retrieval.py            # Constraint parser, BaselineMatcher, ImprovedConstraintMatcher
│   └── store.py                # SQLite store mirroring Postgres schema + cached NumPy vector index
├── tests/
│   └── test_engine.py          # unittest suite (constraints, SQL pre-filtering, evals, FastAPI)
├── Dockerfile
├── docker-compose.yml          # FastAPI app + PostgreSQL 16 (pgvector)
└── requirements.txt
```

---

## Measured Benchmark Results

Measured offline using `python scripts/run_benchmark.py` across **8 labeled candidate scenarios** and **24 startup job postings** (`top_k=3`, deterministic grounded generator):

| Metric | Baseline | Improved | Delta |
|---|---:|---:|---:|
| **Precision@3** | 0.5000 | 0.8333 | +0.3333 |
| **MRR** | 0.6042 | 1.0000 | +0.3958 |
| **Constraint Violation Rate (%)** | 45.83% (11/24) | 0.00% (0/24) | -45.83% |
| **Reason Groundedness (%)** | 50.00% | 100.00% | +50.00% |
| **Reason Specificity (%)** | 0.00% | 100.00% | +100.00% |
| **Avg Latency (ms)** | 2.343 ms | 7.676 ms | +5.333 ms |

### Example Output (`cand_01` — Aarav Mehta)

- **Baseline Top-1:** `[job_17] Senior Frontend Engineer (AI Client Dashboards) @ PixelForge Agency`
  - *Reason:* `"Matches your background in Python, TypeScript, React. Good fit for the Senior Frontend Engineer (AI Client Dashboards) role at PixelForge Agency."`
  - *Violations:* `role_focus='pure_frontend'`, `company_type='agency'`
- **Improved Top-1:** `[job_02] LLM Evaluation & Data Engineer @ EvalStack`
  - *Reason:* `"Since you're aiming to transition into AI backend and retrieval systems engineering building LLM evaluation harnesses and PostgreSQL vector search pipelines, EvalStack's LLM Evaluation & Data Engineer role puts you directly on designing PostgreSQL evaluation trace schemas and vector search pipelines. It's a Seed hybrid team in Gurugram, India working with Python, PostgreSQL, Docker with in-house product ownership rather than agency work."`
  - *Violations:* `[]`

---

## Quickstart (Local)

```bash
pip install -r requirements.txt
set PYTHONPATH=src
python -m unittest discover -s tests -v
python scripts/run_benchmark.py
```

Run the FastAPI service locally:

```bash
uvicorn elip_engine.api:app --host 0.0.0.0 --port 8000 --app-dir src
```

### API Endpoints

- `GET /health` — Index counts, registered candidates, and vector vocabulary size.
- `POST /candidates` — Register or update a candidate profile; auto-parses `conversation_notes` into `hard_exclusions`.
- `POST /jobs/ingest` — Batch ingest job postings and rebuild the cached NumPy TF-IDF index.
- `GET /match/{candidate_id}?top_k=3&mode=improved&use_llm=false` — Rank eligible roles, generate grounded plain-English reasons, run `evaluate_reason`, and persist `match_decisions` + `reason_evals`.
- `POST /evals/run?top_k=3` — Run the Baseline vs Improved benchmark across the evaluation scenarios.

---

## Docker & PostgreSQL 16 Setup

The repository includes a production-ready schema at [sql/schema_postgres.sql](sql/schema_postgres.sql) (`candidates`, `candidate_exclusions`, `job_postings`, `match_decisions`, `reason_evals` with GIN and `pgvector` HNSW indexes) alongside `Dockerfile` and `docker-compose.yml`:

```bash
docker compose up --build
```

- PostgreSQL 16 (`pgvector/pgvector:pg16`) initializes automatically from `sql/schema_postgres.sql` on port `5432`.
- FastAPI serves on `http://localhost:8000` (check `GET http://localhost:8000/health`).
- Optional LLM reason refinement can be enabled per request (`use_llm=true`) when `OPENAI_API_KEY` or `GEMINI_API_KEY` is provided in the environment; otherwise the deterministic grounded generator runs with zero external network dependencies.
