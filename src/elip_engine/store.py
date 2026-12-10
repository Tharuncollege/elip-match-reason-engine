from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from elip_engine.models import (
    CandidateProfile,
    HardExclusion,
    JobPosting,
    MatchResult,
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._/-]*")
_PEOPLE_MGMT_TITLE_RE = re.compile(
    r"\b(engineering manager|people manager|head of|director of|vp of)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "with",
        "will",
        "you",
        "your",
    }
)


def tokenize_text(text: str, include_bigrams: bool = True) -> list[str]:
    """Tokenize text into normalized unigrams (plus optional bigrams) using stdlib regex."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    unigrams: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip("._/-")
        if not clean or clean in _STOPWORDS:
            continue
        unigrams.append(clean)
        if "/" in clean or "-" in clean:
            for part in re.split(r"[/-]+", clean):
                if part and part not in _STOPWORDS and part != clean:
                    unigrams.append(part)

    if not include_bigrams or len(unigrams) < 2:
        return unigrams

    bigrams = [f"{unigrams[i]} {unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def job_searchable_text(job: JobPosting) -> str:
    """Canonical job representation used for vector indexing and keyword checks."""
    parts = [
        job.title,
        job.company_name,
        job.role_focus.replace("_", " "),
        job.company_type.replace("_", " "),
        job.work_mode,
        job.location,
        job.team_style.replace("-", " "),
        job.stage,
        " ".join(job.required_skills),
        " ".join(job.highlights),
        job.description,
    ]
    return " ".join(p for p in parts if p)


def check_job_against_exclusions(
    job: JobPosting,
    exclusions: Sequence[HardExclusion],
) -> list[str]:
    """Return human-readable constraint violations if `job` violates any exclusion."""
    violations: list[str] = []
    full_text = job_searchable_text(job).lower()

    for excl in exclusions:
        rtype = excl.rule_type
        val = excl.value.strip().lower()

        if rtype == "company_type":
            if job.company_type.lower() == val:
                violations.append(
                    f"company_type='{job.company_type}' violates exclusion ({excl.source_phrase or val})"
                )

        elif rtype == "role_focus":
            if job.role_focus.lower() == val:
                violations.append(
                    f"role_focus='{job.role_focus}' violates exclusion ({excl.source_phrase or val})"
                )

        elif rtype == "management_scope":
            if job.is_people_management or _PEOPLE_MGMT_TITLE_RE.search(job.title):
                violations.append(
                    f"is_people_management=True violates IC-only constraint ({excl.source_phrase or val})"
                )

        elif rtype == "work_mode":
            if job.work_mode.lower() == val:
                violations.append(
                    f"work_mode='{job.work_mode}' violates exclusion ({excl.source_phrase or val})"
                )

        elif rtype == "stage":
            if job.stage.lower() == val:
                violations.append(
                    f"stage='{job.stage}' violates exclusion ({excl.source_phrase or val})"
                )

        elif rtype == "location_allowlist":
            allowed = [
                item.strip().lower()
                for item in (excl.allowed_values if excl.allowed_values else val.split(","))
                if item.strip()
            ]
            if allowed:
                job_loc_lower = job.location.lower()
                is_remote_job = job.work_mode.lower() == "remote"
                remote_allowed = "remote" in allowed
                city_matched = any(
                    loc != "remote" and loc in job_loc_lower for loc in allowed
                )
                if not ((remote_allowed and is_remote_job) or city_matched):
                    violations.append(
                        f"location='{job.location}' ({job.work_mode}) outside allowed {allowed}"
                    )

        elif rtype == "min_salary":
            try:
                min_req = int(val)
            except ValueError:
                continue
            if job.salary_max_usd is not None and job.salary_max_usd < min_req:
                violations.append(
                    f"salary_max_usd={job.salary_max_usd} below minimum {min_req}"
                )

        elif rtype in ("domain", "keyword"):
            if val and re.search(rf"\b{re.escape(val)}\b", full_text):
                violations.append(
                    f"restricted domain/keyword '{val}' found in posting ({excl.source_phrase or val})"
                )

    return violations


class CachedVectorIndex:
    """In-memory L2-normalized NumPy TF-IDF matrix cache over ingested job postings."""

    def __init__(self) -> None:
        self.job_ids: list[str] = []
        self.id_to_row: dict[str, int] = {}
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.zeros(0, dtype=np.float32)
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def rebuild(self, jobs: Sequence[JobPosting]) -> None:
        self.job_ids = [j.job_id for j in jobs]
        self.id_to_row = {jid: idx for idx, jid in enumerate(self.job_ids)}

        if not jobs:
            self.vocab = {}
            self.idf = np.zeros(0, dtype=np.float32)
            self.matrix = np.zeros((0, 0), dtype=np.float32)
            return

        doc_tokens = [tokenize_text(job_searchable_text(job)) for job in jobs]
        df_counts: dict[str, int] = {}
        for tokens in doc_tokens:
            for term in set(tokens):
                df_counts[term] = df_counts.get(term, 0) + 1

        sorted_terms = sorted(df_counts.keys())
        self.vocab = {term: idx for idx, term in enumerate(sorted_terms)}
        n_docs = len(jobs)
        n_terms = len(sorted_terms)

        idf = np.zeros(n_terms, dtype=np.float32)
        for term, idx in self.vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0
        self.idf = idf

        mat = np.zeros((n_docs, n_terms), dtype=np.float32)
        for row_idx, tokens in enumerate(doc_tokens):
            if not tokens:
                continue
            tf_counts: dict[int, int] = {}
            for tok in tokens:
                col_idx = self.vocab.get(tok)
                if col_idx is not None:
                    tf_counts[col_idx] = tf_counts.get(col_idx, 0) + 1
            for col_idx, cnt in tf_counts.items():
                mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self.matrix = mat / norms

    def encode_weighted_parts(self, parts: Sequence[tuple[str, float]]) -> np.ndarray:
        """Build an L2-normalized NumPy TF-IDF query vector from weighted text segments."""
        if not self.vocab:
            return np.zeros(0, dtype=np.float32)

        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for text, weight in parts:
            if not text or weight <= 0.0:
                continue
            tokens = tokenize_text(text)
            tf_counts: dict[int, int] = {}
            for tok in tokens:
                col_idx = self.vocab.get(tok)
                if col_idx is not None:
                    tf_counts[col_idx] = tf_counts.get(col_idx, 0) + 1
            for col_idx, cnt in tf_counts.items():
                vec[col_idx] += weight * (1.0 + math.log(cnt)) * self.idf[col_idx]

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def cosine_scores(
        self,
        query_vec: np.ndarray,
        subset_job_ids: Optional[Sequence[str]] = None,
    ) -> dict[str, float]:
        """Compute vectorized cosine similarities against all or a SQL-filtered subset of jobs."""
        if self.matrix.shape[0] == 0 or query_vec.shape[0] == 0:
            return {}

        if subset_job_ids is None:
            sims = self.matrix @ query_vec
            return {
                self.job_ids[i]: float(max(0.0, sims[i]))
                for i in range(len(self.job_ids))
            }

        indices: list[int] = []
        valid_ids: list[str] = []
        for jid in subset_job_ids:
            row = self.id_to_row.get(jid)
            if row is not None:
                indices.append(row)
                valid_ids.append(jid)
        if not indices:
            return {}

        sims = self.matrix[indices] @ query_vec
        return {
            valid_ids[i]: float(max(0.0, sims[i]))
            for i in range(len(valid_ids))
        }


class ElipStore:
    """SQLite persistence mirroring sql/schema_postgres.sql + cached NumPy vector index."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self.vector_index = CachedVectorIndex()
        self._init_schema()
        self._rebuild_vector_index()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS candidates (
                    candidate_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    current_role TEXT NOT NULL,
                    years_experience REAL NOT NULL DEFAULT 0.0,
                    skills_json TEXT NOT NULL DEFAULT '[]',
                    resume_summary TEXT NOT NULL,
                    wants_next TEXT NOT NULL,
                    conversation_notes TEXT NOT NULL DEFAULT '',
                    team_style_preference TEXT,
                    preferred_locations_json TEXT NOT NULL DEFAULT '[]',
                    min_salary_usd INTEGER,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS candidate_exclusions (
                    exclusion_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
                    rule_type TEXT NOT NULL,
                    operator TEXT NOT NULL DEFAULT 'not_equals',
                    rule_value TEXT NOT NULL,
                    allowed_values_json TEXT NOT NULL DEFAULT '[]',
                    source_phrase TEXT NOT NULL DEFAULT '',
                    severity TEXT NOT NULL DEFAULT 'hard' CHECK (severity IN ('hard', 'soft')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS job_postings (
                    job_id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    company_type TEXT NOT NULL DEFAULT 'product_startup',
                    role_focus TEXT NOT NULL DEFAULT 'fullstack',
                    is_people_management INTEGER NOT NULL DEFAULT 0,
                    work_mode TEXT NOT NULL DEFAULT 'hybrid' CHECK (work_mode IN ('remote', 'hybrid', 'onsite')),
                    location TEXT NOT NULL DEFAULT 'Remote',
                    team_style TEXT NOT NULL DEFAULT 'high-ownership-ic',
                    stage TEXT NOT NULL DEFAULT 'seed',
                    salary_min_usd INTEGER,
                    salary_max_usd INTEGER,
                    required_skills_json TEXT NOT NULL DEFAULT '[]',
                    description TEXT NOT NULL,
                    highlights_json TEXT NOT NULL DEFAULT '[]',
                    posted_day TEXT NOT NULL DEFAULT '2026-12-10',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS match_decisions (
                    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
                    job_id TEXT NOT NULL REFERENCES job_postings(job_id) ON DELETE CASCADE,
                    matcher_version TEXT NOT NULL,
                    rank_position INTEGER NOT NULL CHECK (rank_position >= 1),
                    score REAL NOT NULL,
                    score_breakdown_json TEXT NOT NULL DEFAULT '{}',
                    headline TEXT NOT NULL,
                    reason_text TEXT NOT NULL,
                    cited_candidate_goals_json TEXT NOT NULL DEFAULT '[]',
                    cited_job_facts_json TEXT NOT NULL DEFAULT '[]',
                    generation_mode TEXT NOT NULL,
                    violated_exclusions_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS reason_evals (
                    eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    decision_id INTEGER REFERENCES match_decisions(decision_id) ON DELETE CASCADE,
                    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
                    job_id TEXT NOT NULL REFERENCES job_postings(job_id) ON DELETE CASCADE,
                    matcher_version TEXT NOT NULL,
                    is_grounded INTEGER NOT NULL,
                    cites_candidate_goal INTEGER NOT NULL,
                    cites_job_fact INTEGER NOT NULL,
                    is_specific INTEGER NOT NULL,
                    generic_phrases_found_json TEXT NOT NULL DEFAULT '[]',
                    violated_constraints_json TEXT NOT NULL DEFAULT '[]',
                    overall_pass INTEGER NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    evaluated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_candidate_exclusions_cand
                    ON candidate_exclusions (candidate_id, rule_type);
                CREATE INDEX IF NOT EXISTS idx_job_postings_filters
                    ON job_postings (company_type, role_focus, is_people_management, work_mode, posted_day DESC);
                CREATE INDEX IF NOT EXISTS idx_match_decisions_cand
                    ON match_decisions (candidate_id, matcher_version, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_reason_evals_cand
                    ON reason_evals (candidate_id, matcher_version, overall_pass);
                """
            )
            self._conn.commit()

    def _row_to_job(self, row: sqlite3.Row) -> JobPosting:
        return JobPosting(
            job_id=row["job_id"],
            company_name=row["company_name"],
            title=row["title"],
            company_type=row["company_type"],
            role_focus=row["role_focus"],
            is_people_management=bool(row["is_people_management"]),
            work_mode=row["work_mode"],
            location=row["location"],
            team_style=row["team_style"],
            stage=row["stage"],
            salary_min_usd=row["salary_min_usd"],
            salary_max_usd=row["salary_max_usd"],
            required_skills=json.loads(row["required_skills_json"]),
            description=row["description"],
            highlights=json.loads(row["highlights_json"]),
            posted_day=row["posted_day"],
        )

    def _rebuild_vector_index(self) -> None:
        jobs = self.list_jobs()
        self.vector_index.rebuild(jobs)

    def upsert_candidate(self, candidate: CandidateProfile) -> CandidateProfile:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id, name, current_role, years_experience, skills_json,
                    resume_summary, wants_next, conversation_notes, team_style_preference,
                    preferred_locations_json, min_salary_usd, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(candidate_id) DO UPDATE SET
                    name = excluded.name,
                    current_role = excluded.current_role,
                    years_experience = excluded.years_experience,
                    skills_json = excluded.skills_json,
                    resume_summary = excluded.resume_summary,
                    wants_next = excluded.wants_next,
                    conversation_notes = excluded.conversation_notes,
                    team_style_preference = excluded.team_style_preference,
                    preferred_locations_json = excluded.preferred_locations_json,
                    min_salary_usd = excluded.min_salary_usd,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    candidate.candidate_id,
                    candidate.name,
                    candidate.current_role,
                    candidate.years_experience,
                    json.dumps(candidate.skills),
                    candidate.resume_summary,
                    candidate.wants_next,
                    candidate.conversation_notes,
                    candidate.team_style_preference,
                    json.dumps(candidate.preferred_locations),
                    candidate.min_salary_usd,
                ),
            )
            self._conn.execute(
                "DELETE FROM candidate_exclusions WHERE candidate_id = ?",
                (candidate.candidate_id,),
            )
            for excl in candidate.hard_exclusions:
                self._conn.execute(
                    """
                    INSERT INTO candidate_exclusions (
                        candidate_id, rule_type, operator, rule_value,
                        allowed_values_json, source_phrase, severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate.candidate_id,
                        excl.rule_type,
                        excl.operator,
                        excl.value,
                        json.dumps(excl.allowed_values),
                        excl.source_phrase,
                        excl.severity,
                    ),
                )
            self._conn.commit()
        return candidate

    def replace_candidate_exclusions(
        self,
        candidate_id: str,
        exclusions: Sequence[HardExclusion],
    ) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM candidate_exclusions WHERE candidate_id = ?",
                (candidate_id,),
            )
            for excl in exclusions:
                self._conn.execute(
                    """
                    INSERT INTO candidate_exclusions (
                        candidate_id, rule_type, operator, rule_value,
                        allowed_values_json, source_phrase, severity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate_id,
                        excl.rule_type,
                        excl.operator,
                        excl.value,
                        json.dumps(excl.allowed_values),
                        excl.source_phrase,
                        excl.severity,
                    ),
                )
            self._conn.commit()

    def get_candidate(self, candidate_id: str) -> Optional[CandidateProfile]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
            if row is None:
                return None

            excl_rows = self._conn.execute(
                "SELECT * FROM candidate_exclusions WHERE candidate_id = ? ORDER BY exclusion_id",
                (candidate_id,),
            ).fetchall()

        exclusions = [
            HardExclusion(
                rule_type=er["rule_type"],
                operator=er["operator"],
                value=er["rule_value"],
                allowed_values=json.loads(er["allowed_values_json"]),
                source_phrase=er["source_phrase"],
                severity=er["severity"],
            )
            for er in excl_rows
        ]
        return CandidateProfile(
            candidate_id=row["candidate_id"],
            name=row["name"],
            current_role=row["current_role"],
            years_experience=row["years_experience"],
            skills=json.loads(row["skills_json"]),
            resume_summary=row["resume_summary"],
            wants_next=row["wants_next"],
            conversation_notes=row["conversation_notes"],
            team_style_preference=row["team_style_preference"],
            preferred_locations=json.loads(row["preferred_locations_json"]),
            min_salary_usd=row["min_salary_usd"],
            hard_exclusions=exclusions,
        )

    def list_candidates(self) -> list[CandidateProfile]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT candidate_id FROM candidates ORDER BY candidate_id"
            ).fetchall()
        out: list[CandidateProfile] = []
        for row in rows:
            cand = self.get_candidate(row["candidate_id"])
            if cand is not None:
                out.append(cand)
        return out

    def upsert_jobs(self, jobs: Iterable[JobPosting]) -> int:
        job_list = list(jobs)
        if not job_list:
            return 0
        with self._lock:
            for job in job_list:
                self._conn.execute(
                    """
                    INSERT INTO job_postings (
                        job_id, company_name, title, company_type, role_focus,
                        is_people_management, work_mode, location, team_style, stage,
                        salary_min_usd, salary_max_usd, required_skills_json,
                        description, highlights_json, posted_day
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        company_name = excluded.company_name,
                        title = excluded.title,
                        company_type = excluded.company_type,
                        role_focus = excluded.role_focus,
                        is_people_management = excluded.is_people_management,
                        work_mode = excluded.work_mode,
                        location = excluded.location,
                        team_style = excluded.team_style,
                        stage = excluded.stage,
                        salary_min_usd = excluded.salary_min_usd,
                        salary_max_usd = excluded.salary_max_usd,
                        required_skills_json = excluded.required_skills_json,
                        description = excluded.description,
                        highlights_json = excluded.highlights_json,
                        posted_day = excluded.posted_day
                    """,
                    (
                        job.job_id,
                        job.company_name,
                        job.title,
                        job.company_type,
                        job.role_focus,
                        1 if job.is_people_management else 0,
                        job.work_mode,
                        job.location,
                        job.team_style,
                        job.stage,
                        job.salary_min_usd,
                        job.salary_max_usd,
                        json.dumps(job.required_skills),
                        job.description,
                        json.dumps(job.highlights),
                        job.posted_day,
                    ),
                )
            self._conn.commit()
            self._rebuild_vector_index()
        return len(job_list)

    def get_job(self, job_id: str) -> Optional[JobPosting]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM job_postings WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row is not None else None

    def list_jobs(self) -> list[JobPosting]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM job_postings ORDER BY posted_day DESC, job_id ASC"
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def query_eligible_jobs(self, exclusions: Sequence[HardExclusion]) -> list[JobPosting]:
        """Run hard SQL pre-filtering on structured columns, followed by boundary keyword checks."""
        where_clauses: list[str] = []
        params: list[object] = []

        excluded_company_types: list[str] = []
        excluded_role_focuses: list[str] = []
        excluded_work_modes: list[str] = []
        excluded_stages: list[str] = []
        disallow_management = False
        min_salary_req: Optional[int] = None
        location_allowlists: list[list[str]] = []

        for excl in exclusions:
            val = excl.value.strip().lower()
            if excl.rule_type == "company_type" and val:
                excluded_company_types.append(val)
            elif excl.rule_type == "role_focus" and val:
                excluded_role_focuses.append(val)
            elif excl.rule_type == "work_mode" and val:
                excluded_work_modes.append(val)
            elif excl.rule_type == "stage" and val:
                excluded_stages.append(val)
            elif excl.rule_type == "management_scope":
                disallow_management = True
            elif excl.rule_type == "min_salary":
                try:
                    parsed = int(val)
                    if min_salary_req is None or parsed > min_salary_req:
                        min_salary_req = parsed
                except ValueError:
                    pass
            elif excl.rule_type == "location_allowlist":
                allowed = [
                    item.strip().lower()
                    for item in (excl.allowed_values if excl.allowed_values else val.split(","))
                    if item.strip()
                ]
                if allowed:
                    location_allowlists.append(allowed)

        if excluded_company_types:
            placeholders = ",".join("?" for _ in excluded_company_types)
            where_clauses.append(f"LOWER(company_type) NOT IN ({placeholders})")
            params.extend(excluded_company_types)

        if excluded_role_focuses:
            placeholders = ",".join("?" for _ in excluded_role_focuses)
            where_clauses.append(f"LOWER(role_focus) NOT IN ({placeholders})")
            params.extend(excluded_role_focuses)

        if excluded_work_modes:
            placeholders = ",".join("?" for _ in excluded_work_modes)
            where_clauses.append(f"LOWER(work_mode) NOT IN ({placeholders})")
            params.extend(excluded_work_modes)

        if excluded_stages:
            placeholders = ",".join("?" for _ in excluded_stages)
            where_clauses.append(f"LOWER(stage) NOT IN ({placeholders})")
            params.extend(excluded_stages)

        if disallow_management:
            where_clauses.append("is_people_management = 0")

        if min_salary_req is not None:
            where_clauses.append("(salary_max_usd IS NULL OR salary_max_usd >= ?)")
            params.append(min_salary_req)

        for allowed in location_allowlists:
            loc_subclauses: list[str] = []
            for item in allowed:
                if item == "remote":
                    loc_subclauses.append("LOWER(work_mode) = 'remote'")
                else:
                    loc_subclauses.append("LOWER(location) LIKE ?")
                    params.append(f"%{item}%")
            if loc_subclauses:
                where_clauses.append(f"({' OR '.join(loc_subclauses)})")

        sql = "SELECT * FROM job_postings"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        sql += " ORDER BY posted_day DESC, job_id ASC"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        sql_candidates = [self._row_to_job(r) for r in rows]
        return [
            job
            for job in sql_candidates
            if not check_job_against_exclusions(job, exclusions)
        ]

    def record_match_and_evals(
        self,
        candidate_id: str,
        matcher_version: str,
        results: Sequence[MatchResult],
        latency_ms: float,
    ) -> None:
        with self._lock:
            for item in results:
                cur = self._conn.execute(
                    """
                    INSERT INTO match_decisions (
                        candidate_id, job_id, matcher_version, rank_position, score,
                        score_breakdown_json, headline, reason_text,
                        cited_candidate_goals_json, cited_job_facts_json,
                        generation_mode, violated_exclusions_json, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate_id,
                        item.job.job_id,
                        matcher_version,
                        item.rank,
                        item.score,
                        json.dumps(item.score_breakdown),
                        item.reason.headline,
                        item.reason.explanation,
                        json.dumps(item.reason.cited_candidate_goals),
                        json.dumps(item.reason.cited_job_facts),
                        item.reason.generation_mode,
                        json.dumps(item.violated_exclusions),
                        latency_ms,
                    ),
                )
                decision_id = cur.lastrowid
                if item.reason_eval is not None:
                    ev = item.reason_eval
                    self._conn.execute(
                        """
                        INSERT INTO reason_evals (
                            decision_id, candidate_id, job_id, matcher_version,
                            is_grounded, cites_candidate_goal, cites_job_fact,
                            is_specific, generic_phrases_found_json,
                            violated_constraints_json, overall_pass, notes
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            decision_id,
                            ev.candidate_id,
                            ev.job_id,
                            matcher_version,
                            1 if ev.is_grounded else 0,
                            1 if ev.cites_candidate_goal else 0,
                            1 if ev.cites_job_fact else 0,
                            1 if ev.is_specific else 0,
                            json.dumps(ev.generic_phrases_found),
                            json.dumps(ev.violated_constraints),
                            1 if ev.overall_pass else 0,
                            ev.notes,
                        ),
                    )
            self._conn.commit()

    def count_decisions(self, candidate_id: Optional[str] = None) -> int:
        with self._lock:
            if candidate_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM match_decisions").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM match_decisions WHERE candidate_id = ?",
                    (candidate_id,),
                ).fetchone()
        return int(row["c"]) if row is not None else 0

    def count_evals(self, candidate_id: Optional[str] = None) -> int:
        with self._lock:
            if candidate_id is None:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM reason_evals").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM reason_evals WHERE candidate_id = ?",
                    (candidate_id,),
                ).fetchone()
        return int(row["c"]) if row is not None else 0
