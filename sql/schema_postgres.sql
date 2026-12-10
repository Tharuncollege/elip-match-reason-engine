-- Production PostgreSQL 16 + pgvector schema for Elip Match & Reason Engine
-- Mirrors the local SQLite store schema in src/elip_engine/store.py

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id           TEXT PRIMARY KEY,
    name                   TEXT NOT NULL,
    current_role           TEXT NOT NULL,
    years_experience       DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    skills                 TEXT[] NOT NULL DEFAULT '{}',
    resume_summary         TEXT NOT NULL,
    wants_next             TEXT NOT NULL,
    conversation_notes     TEXT NOT NULL DEFAULT '',
    team_style_preference  TEXT,
    preferred_locations    TEXT[] NOT NULL DEFAULT '{}',
    min_salary_usd         INTEGER,
    intent_embedding       VECTOR(384),
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS candidate_exclusions (
    exclusion_id           BIGSERIAL PRIMARY KEY,
    candidate_id           TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    rule_type              TEXT NOT NULL,
    operator               TEXT NOT NULL DEFAULT 'exclude',
    rule_value             TEXT NOT NULL,
    allowed_values         JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_phrase          TEXT NOT NULL DEFAULT '',
    severity               TEXT NOT NULL DEFAULT 'hard' CHECK (severity IN ('hard', 'soft')),
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS job_postings (
    job_id                 TEXT PRIMARY KEY,
    company_name           TEXT NOT NULL,
    title                  TEXT NOT NULL,
    company_type           TEXT NOT NULL DEFAULT 'product_startup',
    role_focus             TEXT NOT NULL DEFAULT 'fullstack',
    is_people_management   BOOLEAN NOT NULL DEFAULT FALSE,
    work_mode              TEXT NOT NULL DEFAULT 'hybrid' CHECK (work_mode IN ('remote', 'hybrid', 'onsite')),
    location               TEXT NOT NULL DEFAULT 'Remote',
    team_style             TEXT NOT NULL DEFAULT 'high-ownership-ic',
    stage                  TEXT NOT NULL DEFAULT 'seed',
    salary_min_usd         INTEGER,
    salary_max_usd         INTEGER,
    required_skills        TEXT[] NOT NULL DEFAULT '{}',
    description            TEXT NOT NULL,
    highlights             JSONB NOT NULL DEFAULT '[]'::jsonb,
    posted_day             DATE NOT NULL DEFAULT CURRENT_DATE,
    embedding              VECTOR(384),
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS match_decisions (
    decision_id            BIGSERIAL PRIMARY KEY,
    candidate_id           TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    job_id                 TEXT NOT NULL REFERENCES job_postings(job_id) ON DELETE CASCADE,
    matcher_version        TEXT NOT NULL,
    rank_position          INTEGER NOT NULL CHECK (rank_position >= 1),
    score                  DOUBLE PRECISION NOT NULL,
    score_breakdown        JSONB NOT NULL DEFAULT '{}'::jsonb,
    headline               TEXT NOT NULL,
    reason_text            TEXT NOT NULL,
    cited_candidate_goals  JSONB NOT NULL DEFAULT '[]'::jsonb,
    cited_job_facts        JSONB NOT NULL DEFAULT '[]'::jsonb,
    generation_mode        TEXT NOT NULL,
    violated_exclusions    JSONB NOT NULL DEFAULT '[]'::jsonb,
    latency_ms             DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS reason_evals (
    eval_id                BIGSERIAL PRIMARY KEY,
    decision_id            BIGINT REFERENCES match_decisions(decision_id) ON DELETE CASCADE,
    candidate_id           TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    job_id                 TEXT NOT NULL REFERENCES job_postings(job_id) ON DELETE CASCADE,
    matcher_version        TEXT NOT NULL,
    is_grounded            BOOLEAN NOT NULL,
    cites_candidate_goal   BOOLEAN NOT NULL,
    cites_job_fact         BOOLEAN NOT NULL,
    is_specific            BOOLEAN NOT NULL,
    generic_phrases_found  JSONB NOT NULL DEFAULT '[]'::jsonb,
    violated_constraints   JSONB NOT NULL DEFAULT '[]'::jsonb,
    overall_pass           BOOLEAN NOT NULL,
    notes                  TEXT NOT NULL DEFAULT '',
    evaluated_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Pre-filtering, vector search, and audit indexes
CREATE INDEX IF NOT EXISTS idx_candidate_exclusions_cand
    ON candidate_exclusions (candidate_id, rule_type);

CREATE INDEX IF NOT EXISTS idx_job_postings_filters
    ON job_postings (company_type, role_focus, is_people_management, work_mode, posted_day DESC);

CREATE INDEX IF NOT EXISTS idx_job_postings_location_lower
    ON job_postings (LOWER(location));

CREATE INDEX IF NOT EXISTS idx_job_postings_salary
    ON job_postings (salary_max_usd, salary_min_usd);

CREATE INDEX IF NOT EXISTS idx_job_postings_skills_gin
    ON job_postings USING GIN (required_skills);

CREATE INDEX IF NOT EXISTS idx_job_postings_embedding_hnsw
    ON job_postings USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_match_decisions_cand_matcher
    ON match_decisions (candidate_id, matcher_version, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_reason_evals_cand_pass
    ON reason_evals (candidate_id, matcher_version, overall_pass);
