from __future__ import annotations

from elip_engine.models import CandidateProfile, CandidateScenario, JobPosting


def build_sample_jobs() -> list[JobPosting]:
    """Return 24 realistic startup job postings including strong matches and subtle trap roles."""
    return [
        JobPosting(
            job_id="job_01",
            company_name="RetrievalLoop",
            title="Applied AI Backend Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="high-ownership-ic",
            stage="seed",
            salary_min_usd=145000,
            salary_max_usd=185000,
            required_skills=["Python", "PostgreSQL", "FastAPI", "pgvector", "Docker"],
            description=(
                "Build production hybrid retrieval systems combining PostgreSQL attribute filters "
                "with pgvector search, FastAPI services, and automated LLM evaluation harnesses."
            ),
            highlights=[
                "shipping pgvector retrieval pipelines and hybrid SQL search",
                "building automated LLM evaluation harnesses in Python",
                "owning high-throughput FastAPI microservices end-to-end",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_02",
            company_name="EvalStack",
            title="LLM Evaluation & Data Engineer",
            company_type="product_startup",
            role_focus="applied_ai",
            is_people_management=False,
            work_mode="hybrid",
            location="Gurugram, India",
            team_style="high-ownership-ic",
            stage="seed",
            salary_min_usd=120000,
            salary_max_usd=155000,
            required_skills=["Python", "SQL", "PostgreSQL", "Docker", "FastAPI"],
            description=(
                "Own automated LLM evaluation harnesses, PostgreSQL retrieval trace stores, and "
                "groundedness scoring APIs for enterprise AI workflows in Gurugram."
            ),
            highlights=[
                "building automated LLM evaluation harnesses and regression benchmarks",
                "designing PostgreSQL evaluation trace schemas and vector search pipelines",
                "keeping 100% hands-on IC backend ownership",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_03",
            company_name="QueryFlow",
            title="AI Platform Backend Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="0-to-1-builder",
            stage="series-a",
            salary_min_usd=155000,
            salary_max_usd=195000,
            required_skills=["Python", "PostgreSQL", "Docker", "Redis", "FastAPI"],
            description=(
                "Architect multi-tenant PostgreSQL data planes, pgvector search pipelines, and "
                "durable task queues powering autonomous AI agent orchestration."
            ),
            highlights=[
                "architecting multi-tenant PostgreSQL vector search and retrieval APIs",
                "building durable async job queues for AI agent orchestration",
                "instrumenting retrieval latency and precision evals",
            ],
            posted_day="2026-12-09",
        ),
        JobPosting(
            job_id="job_04",
            company_name="TensorServe",
            title="Staff ML Inference Engineer",
            company_type="product_startup",
            role_focus="ml_systems",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="infra-scale",
            stage="series-a",
            salary_min_usd=185000,
            salary_max_usd=230000,
            required_skills=["Python", "PyTorch", "Docker", "CUDA", "Ray"],
            description=(
                "Hands-on individual contributor role optimizing low-latency GPU inference engines, "
                "continuous batching, and distributed PyTorch model serving infrastructure."
            ),
            highlights=[
                "building low-latency GPU inference engines with continuous batching",
                "optimizing PyTorch model serving infrastructure on multi-GPU clusters",
                "staying strictly hands-on IC with zero direct-report management",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_05",
            company_name="VeloceAI",
            title="ML Systems & Serving Engineer",
            company_type="product_startup",
            role_focus="ml_systems",
            is_people_management=False,
            work_mode="hybrid",
            location="San Francisco, CA",
            team_style="infra-scale",
            stage="seed",
            salary_min_usd=175000,
            salary_max_usd=215000,
            required_skills=["Python", "PyTorch", "Kubernetes", "Docker", "CUDA"],
            description=(
                "Own GPU model serving infrastructure, KV-cache scheduling, and low-latency "
                "inference runtimes for real-time multimodal models."
            ),
            highlights=[
                "owning GPU model serving infrastructure and KV-cache scheduling",
                "profiling PyTorch inference latency under live production traffic",
                "working in a small high-autonomy IC systems team",
            ],
            posted_day="2026-12-09",
        ),
        JobPosting(
            job_id="job_06",
            company_name="KernelGrid",
            title="Founding ML Runtime Engineer",
            company_type="product_startup",
            role_focus="ml_systems",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="infra-scale",
            stage="seed",
            salary_min_usd=170000,
            salary_max_usd=210000,
            required_skills=["Python", "PyTorch", "Ray", "Docker", "SQL"],
            description=(
                "Build distributed inference engines and GPU autoscaling runtimes in Python and "
                "PyTorch for latency-sensitive enterprise deployments."
            ),
            highlights=[
                "architecting distributed inference runtimes and GPU autoscaling queues",
                "cutting p99 model serving latency across heterogeneous clusters",
                "direct technical IC ownership without people management overhead",
            ],
            posted_day="2026-12-08",
        ),
        JobPosting(
            job_id="job_07",
            company_name="LedgerFlow",
            title="Analytics Engineer",
            company_type="product_startup",
            role_focus="data_analytics",
            is_people_management=False,
            work_mode="hybrid",
            location="Bengaluru, India",
            team_style="0-to-1-builder",
            stage="seed",
            salary_min_usd=115000,
            salary_max_usd=145000,
            required_skills=["SQL", "dbt", "PostgreSQL", "Python", "Airflow"],
            description=(
                "Build clean dbt transformation pipelines, SQL warehouses, and event ingestion "
                "reliability checks for a fast-growing fintech platform in Bengaluru."
            ),
            highlights=[
                "owning modular dbt models and SQL warehouse architecture",
                "hardening event ingestion reliability with automated data quality tests",
                "moving beyond static BI reporting into core data pipeline engineering",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_08",
            company_name="MetricMesh",
            title="Data Platform & Pipeline Engineer",
            company_type="product_startup",
            role_focus="data_infra",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="0-to-1-builder",
            stage="series-a",
            salary_min_usd=140000,
            salary_max_usd=175000,
            required_skills=["Python", "SQL", "PostgreSQL", "dbt", "Airflow", "Docker"],
            description=(
                "Design PostgreSQL warehouse schemas, incremental dbt pipelines, and idempotent "
                "event ingestion workflows powering ML ranking and product analytics."
            ),
            highlights=[
                "designing SQL warehouse schemas and incremental dbt pipelines",
                "building idempotent event ingestion and schema-drift monitors",
                "partnering closely with ML ranking and backend engineers",
            ],
            posted_day="2026-12-09",
        ),
        JobPosting(
            job_id="job_09",
            company_name="MatchCraft AI",
            title="Applied AI Engineer, Agents & Evals",
            company_type="product_startup",
            role_focus="applied_ai",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="research-applied",
            stage="seed",
            salary_min_usd=155000,
            salary_max_usd=195000,
            required_skills=["Python", "NumPy", "FastAPI", "PostgreSQL", "Evaluation"],
            description=(
                "Ship agentic matching workflows, tool-use reliability guards, automated evaluation "
                "suites, and plain-English grounded explanation generators."
            ),
            highlights=[
                "building agentic tool-use workflows and automated evaluation suites",
                "shipping plain-English grounded explanation pipelines in production",
                "hands-on daily coding with fast customer feedback loops",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_10",
            company_name="ClausePilot",
            title="Applied NLP & Evaluation Engineer",
            company_type="product_startup",
            role_focus="applied_ai",
            is_people_management=False,
            work_mode="hybrid",
            location="New York, NY",
            team_style="research-applied",
            stage="series-a",
            salary_min_usd=165000,
            salary_max_usd=205000,
            required_skills=["Python", "PyTorch", "NumPy", "Evaluation", "Transformers"],
            description=(
                "Design automated evaluation suites, agentic tool-use reliability checks, and "
                "production NLP extraction pipelines for legal AI workflows."
            ),
            highlights=[
                "building automated evaluation suites for agentic contract review",
                "improving tool-use reliability and citation groundedness",
                "shipping production NLP models daily without management overhead",
            ],
            posted_day="2026-12-09",
        ),
        JobPosting(
            job_id="job_11",
            company_name="OrchestrateHQ",
            title="Founding Backend & Agent Infra Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="hybrid",
            location="San Francisco, CA",
            team_style="0-to-1-builder",
            stage="seed",
            salary_min_usd=160000,
            salary_max_usd=200000,
            required_skills=["Go", "Python", "PostgreSQL", "Docker", "Kafka", "Redis"],
            description=(
                "0-to-1 founding backend engineer building AI agent orchestration backends, durable "
                "task queues, and multi-tenant PostgreSQL data planes."
            ),
            highlights=[
                "building multi-tenant PostgreSQL data planes for AI agent orchestration",
                "designing durable task queues and crash-safe execution state machines",
                "0-to-1 seed infrastructure ownership in Go and Python",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_12",
            company_name="TalentGraph",
            title="ML Ranking & Search Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="hybrid",
            location="Bengaluru, India",
            team_style="product-minded",
            stage="seed",
            salary_min_usd=125000,
            salary_max_usd=160000,
            required_skills=["Python", "SQL", "FastAPI", "NumPy", "Docker"],
            description=(
                "Build production matching, ranking, and recommendation engines in Python and "
                "FastAPI combining hard SQL pre-filtering with NumPy vector retrieval."
            ),
            highlights=[
                "combining SQL pre-filtering with NumPy vector retrieval for role matching",
                "shipping production ranking and recommendation APIs in FastAPI",
                "building precision and constraint-violation eval suites",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_13",
            company_name="BriefFlow",
            title="Product AI Engineer",
            company_type="product_startup",
            role_focus="applied_ai",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="product-minded",
            stage="seed",
            salary_min_usd=145000,
            salary_max_usd=185000,
            required_skills=["Python", "TypeScript", "FastAPI", "PostgreSQL", "Docker"],
            description=(
                "Product-minded full-stack AI engineer owning end-to-end copilot workflows, "
                "structured outputs, FastAPI orchestration, and user-facing explanation UIs."
            ),
            highlights=[
                "building end-to-end copilot workflows with structured outputs",
                "designing user-facing trust and explanation UIs beside AI recommendations",
                "owning both FastAPI AI services and TypeScript product surfaces",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_14",
            company_name="DocketAI",
            title="Data & Search Infra Engineer",
            company_type="product_startup",
            role_focus="data_infra",
            is_people_management=False,
            work_mode="hybrid",
            location="New York, NY",
            team_style="infra-scale",
            stage="series-a",
            salary_min_usd=160000,
            salary_max_usd=195000,
            required_skills=["Python", "SQL", "PostgreSQL", "Spark", "Docker"],
            description=(
                "Own real-time streaming ingestion, pgvector indexing, and clean PostgreSQL schemas "
                "powering low-latency AI document search products."
            ),
            highlights=[
                "owning real-time streaming ingestion and pgvector indexing pipelines",
                "designing clean PostgreSQL schemas for hybrid AI search",
                "zero BI dashboarding — pure data search infrastructure",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_15",
            company_name="StreamVector",
            title="Real-Time Data Pipeline Engineer",
            company_type="product_startup",
            role_focus="data_infra",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="infra-scale",
            stage="seed",
            salary_min_usd=150000,
            salary_max_usd=190000,
            required_skills=["Python", "SQL", "PostgreSQL", "Airflow", "Docker", "Kafka"],
            description=(
                "Architect streaming ingestion pipelines, incremental embedding updates, and "
                "PostgreSQL + pgvector indexing layers for AI search applications."
            ),
            highlights=[
                "building real-time streaming ingestion and pgvector indexing jobs",
                "maintaining clean PostgreSQL schemas for multi-tenant AI search",
                "100% hands-on IC data systems ownership",
            ],
            posted_day="2026-12-09",
        ),
        JobPosting(
            job_id="job_16",
            company_name="SignalCrate",
            title="Founding Analytics & Data Infra Engineer",
            company_type="product_startup",
            role_focus="data_infra",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="0-to-1-builder",
            stage="seed",
            salary_min_usd=135000,
            salary_max_usd=170000,
            required_skills=["SQL", "Python", "dbt", "PostgreSQL", "Docker"],
            description=(
                "Build 0-to-1 event ingestion pipelines, dbt transformation layers, and clean "
                "PostgreSQL warehouse schemas powering product analytics and AI evals."
            ),
            highlights=[
                "building event ingestion reliability and dbt pipelines from scratch",
                "designing clean PostgreSQL warehouse schemas for AI evals",
                "working directly with engineering founders on 0-to-1 data infra",
            ],
            posted_day="2026-12-08",
        ),
        # --- Trap / Distractor Job Postings (17-24) ---
        JobPosting(
            job_id="job_17",
            company_name="PixelForge Agency",
            title="Senior Frontend Engineer (AI Client Dashboards)",
            company_type="agency",
            role_focus="pure_frontend",
            is_people_management=False,
            work_mode="remote",
            location="Remote",
            team_style="product-minded",
            stage="growth",
            salary_min_usd=130000,
            salary_max_usd=160000,
            required_skills=["React", "TypeScript", "Python", "PostgreSQL"],
            description=(
                "Client services agency building customer-facing web dashboards in React and "
                "TypeScript for B2B SaaS clients, integrating REST APIs and AI chat widgets."
            ),
            highlights=[
                "building client-facing React and TypeScript web dashboards for multiple agency accounts",
                "pure frontend UI delivery with design system polish",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_18",
            company_name="LaunchCraft Studio",
            title="Lead React & TypeScript Engineer",
            company_type="agency",
            role_focus="pure_frontend",
            is_people_management=False,
            work_mode="hybrid",
            location="Gurugram, India",
            team_style="product-minded",
            stage="seed",
            salary_min_usd=115000,
            salary_max_usd=145000,
            required_skills=["React", "TypeScript", "PostgreSQL", "Docker"],
            description=(
                "Outsourcing studio in Gurugram delivering customer-facing web dashboards in React "
                "and TypeScript for international B2B SaaS clients."
            ),
            highlights=[
                "delivering client React and TypeScript UI sprints in Gurugram",
                "pure frontend component architecture for agency clients",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_19",
            company_name="MetroGrid AI",
            title="Backend & Vector Search Engineer",
            company_type="product_startup",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="onsite",
            location="London, UK",
            team_style="high-ownership-ic",
            stage="series-a",
            salary_min_usd=150000,
            salary_max_usd=190000,
            required_skills=["Python", "PostgreSQL", "FastAPI", "pgvector", "Docker"],
            description=(
                "Five days onsite in London building FastAPI backends, PostgreSQL vector search, "
                "and LLM evaluation tooling."
            ),
            highlights=[
                "building FastAPI retrieval APIs and PostgreSQL vector search",
                "full-time onsite collaboration in our London office",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_20",
            company_name="ApexML Cloud",
            title="Engineering Manager, ML Platform",
            company_type="product_startup",
            role_focus="ml_systems",
            is_people_management=True,
            work_mode="hybrid",
            location="San Francisco, CA",
            team_style="infra-scale",
            stage="series-b",
            salary_min_usd=210000,
            salary_max_usd=250000,
            required_skills=["Python", "PyTorch", "Kubernetes", "Docker", "Ray"],
            description=(
                "Lead and manage 8 ML engineers working on PyTorch recommendation training and "
                "serving; run hiring, performance reviews, and quarterly roadmap planning."
            ),
            highlights=[
                "managing a team of 8 ML engineers and running career reviews",
                "coordinating PyTorch and Kubernetes serving roadmaps across squads",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_21",
            company_name="ChainPulse AI",
            title="Head of Machine Learning (Web3)",
            company_type="product_startup",
            role_focus="ml_systems",
            is_people_management=True,
            work_mode="remote",
            location="Remote",
            team_style="infra-scale",
            stage="seed",
            salary_min_usd=190000,
            salary_max_usd=240000,
            required_skills=["Python", "PyTorch", "SQL", "Ray", "Docker"],
            description=(
                "Crypto and web3 DeFi intelligence startup seeking a Head of ML to manage 6 "
                "engineers building on-chain PyTorch models and token analytics."
            ),
            highlights=[
                "building crypto and web3 DeFi risk models on-chain",
                "leading and managing a remote team of 6 ML engineers",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_22",
            company_name="InsightForge Consulting",
            title="Senior BI & Looker Reporting Consultant",
            company_type="consulting",
            role_focus="pure_bi_reporting",
            is_people_management=False,
            work_mode="hybrid",
            location="Bengaluru, India",
            team_style="product-minded",
            stage="growth",
            salary_min_usd=105000,
            salary_max_usd=130000,
            required_skills=["Looker", "SQL", "Airflow", "PostgreSQL", "Python"],
            description=(
                "Consulting practice in Bengaluru delivering executive KPI dashboards in Looker "
                "and ad-hoc SQL reporting for enterprise finance and marketing teams."
            ),
            highlights=[
                "owning executive KPI dashboards in Looker for consulting clients",
                "preparing weekly ad-hoc SQL reporting packs",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_23",
            company_name="Vanguard Defense Systems",
            title="Director of AI Research (Defense)",
            company_type="enterprise",
            role_focus="applied_ai",
            is_people_management=True,
            work_mode="onsite",
            location="Washington, DC",
            team_style="research-applied",
            stage="growth",
            salary_min_usd=220000,
            salary_max_usd=270000,
            required_skills=["Python", "PyTorch", "Transformers", "CUDA", "NumPy", "Evaluation"],
            description=(
                "Manage a 15-person applied NLP research division building defense and "
                "surveillance intelligence benchmarks on classified air-gapped clusters."
            ),
            highlights=[
                "managing 15 research scientists on defense and surveillance NLP",
                "directing classified transformer fine-tuning programs onsite",
            ],
            posted_day="2026-12-10",
        ),
        JobPosting(
            job_id="job_24",
            company_name="GlobalCorp Legacy Bank",
            title="Microservices Backend Engineer (Enterprise)",
            company_type="enterprise",
            role_focus="backend_ml",
            is_people_management=False,
            work_mode="onsite",
            location="New York, NY",
            team_style="infra-scale",
            stage="growth",
            salary_min_usd=80000,
            salary_max_usd=95000,
            required_skills=["Go", "Python", "PostgreSQL", "Kafka", "Redis", "Docker"],
            description=(
                "Large legacy enterprise banking group maintaining billing microservices in Go, "
                "PostgreSQL, Kafka, and Redis with five-day onsite attendance in New York."
            ),
            highlights=[
                "maintaining enterprise banking billing microservices in Go and PostgreSQL",
                "onsite compliance workflows with legacy change-review boards",
            ],
            posted_day="2026-12-10",
        ),
    ]


def build_sample_scenarios() -> list[CandidateScenario]:
    """Return 8 realistic startup candidate scenarios with explicit wants_next & exclusions."""
    return [
        CandidateScenario(
            scenario_name="Frontend-heavy resume pivoting to AI backend & evals",
            candidate=CandidateProfile(
                candidate_id="cand_01",
                name="Aarav Mehta",
                current_role="Senior Software Engineer",
                years_experience=4.5,
                skills=["Python", "TypeScript", "React", "PostgreSQL", "Docker", "FastAPI"],
                resume_summary=(
                    "Built customer-facing web dashboards in React and TypeScript alongside "
                    "REST APIs in FastAPI and PostgreSQL at a B2B SaaS startup."
                ),
                wants_next=(
                    "Transition into AI backend and retrieval systems engineering building LLM "
                    "evaluation harnesses and PostgreSQL vector search pipelines."
                ),
                conversation_notes=(
                    "I used to do lots of React UI dashboards, which is why frontend dominates my resume, "
                    "but I would never take a pure frontend role again, no agencies or consulting shops, "
                    "and remote or Gurugram only."
                ),
                team_style_preference="high-ownership-ic",
                preferred_locations=["Remote", "Gurugram"],
            ),
            expected_relevant_job_ids=["job_01", "job_02", "job_03"],
        ),
        CandidateScenario(
            scenario_name="Former mentor rejecting people management for IC GPU inference",
            candidate=CandidateProfile(
                candidate_id="cand_02",
                name="Maya Lin",
                current_role="Staff ML Engineer",
                years_experience=6.0,
                skills=["Python", "PyTorch", "SQL", "Kubernetes", "Docker", "Ray"],
                resume_summary=(
                    "Led training and serving of recommendation models in PyTorch; mentored 4 "
                    "junior ML engineers and coordinated quarterly roadmap reviews."
                ),
                wants_next=(
                    "Hands-on individual contributor role building low-latency inference engines "
                    "and GPU model serving infrastructure."
                ),
                conversation_notes=(
                    "Even though I mentored folks before, I don't want people management — strictly "
                    "hands-on IC only. No crypto or web3 startups, and no onsite-only offices."
                ),
                team_style_preference="infra-scale",
                preferred_locations=["Remote", "San Francisco"],
            ),
            expected_relevant_job_ids=["job_04", "job_05", "job_06"],
        ),
        CandidateScenario(
            scenario_name="BI analyst stepping up into dbt & data pipeline architecture",
            candidate=CandidateProfile(
                candidate_id="cand_03",
                name="Rohan Kulkarni",
                current_role="Data Analyst",
                years_experience=3.0,
                skills=["SQL", "Python", "dbt", "PostgreSQL", "Airflow", "Looker"],
                resume_summary=(
                    "Owned executive KPI dashboards in Looker and ad-hoc SQL reporting for "
                    "growth marketing and finance."
                ),
                wants_next=(
                    "Move into analytics engineering and data pipeline architecture owning dbt "
                    "models, SQL warehouses, and event ingestion reliability."
                ),
                conversation_notes=(
                    "Looking to grow beyond reporting. Never take pure BI dashboarding or manual "
                    "reporting jobs, no consulting agencies, and prefer Remote or Bengaluru only."
                ),
                team_style_preference="0-to-1-builder",
                preferred_locations=["Remote", "Bengaluru"],
            ),
            expected_relevant_job_ids=["job_07", "job_08", "job_16"],
        ),
        CandidateScenario(
            scenario_name="NLP researcher avoiding defense/management to ship AI agents",
            candidate=CandidateProfile(
                candidate_id="cand_04",
                name="Elena Rostova",
                current_role="Research Scientist",
                years_experience=5.0,
                skills=["Python", "PyTorch", "Transformers", "CUDA", "NumPy", "Evaluation"],
                resume_summary=(
                    "Published applied NLP benchmarks and fine-tuned domain transformers; built "
                    "Python and NumPy scoring pipelines."
                ),
                wants_next=(
                    "Join an applied AI product startup building agentic workflows, tool-use "
                    "reliability, and automated evaluation suites."
                ),
                conversation_notes=(
                    "Would never take defense or surveillance contracts, and no people management — "
                    "I want to ship production AI code daily."
                ),
                team_style_preference="research-applied",
                preferred_locations=["Remote", "New York"],
            ),
            expected_relevant_job_ids=["job_09", "job_10", "job_13"],
        ),
        CandidateScenario(
            scenario_name="Fintech microservices engineer moving to 0-to-1 AI agent infra",
            candidate=CandidateProfile(
                candidate_id="cand_05",
                name="Marcus Vance",
                current_role="Backend Engineer",
                years_experience=4.0,
                skills=["Go", "Python", "PostgreSQL", "Docker", "Kafka", "Redis"],
                resume_summary=(
                    "Maintained billing microservices in Go and PostgreSQL at a mid-size fintech "
                    "and built Dockerized CI runners."
                ),
                wants_next=(
                    "Build AI agent orchestration backends, durable task queues, and multi-tenant "
                    "PostgreSQL data planes at an early-stage startup."
                ),
                conversation_notes=(
                    "No big legacy enterprise companies, no crypto or web3, and no agencies. "
                    "Want a 0-to-1 seed or Series A product team."
                ),
                team_style_preference="0-to-1-builder",
                preferred_locations=["Remote", "San Francisco"],
            ),
            expected_relevant_job_ids=["job_11", "job_03", "job_01"],
        ),
        CandidateScenario(
            scenario_name="Fraud ML engineer targeting ranking/search with salary floor",
            candidate=CandidateProfile(
                candidate_id="cand_06",
                name="Priya Nair",
                current_role="Machine Learning Engineer",
                years_experience=3.5,
                skills=["Python", "SQL", "FastAPI", "NumPy", "Docker"],
                resume_summary=(
                    "Developed fraud scoring APIs in FastAPI and NumPy backed by PostgreSQL "
                    "feature tables."
                ),
                wants_next=(
                    "Build production matching, ranking, and recommendation engines combining SQL "
                    "pre-filtering with vector retrieval."
                ),
                conversation_notes=(
                    "No pure frontend, no people management, minimum $110k, and must be Remote or "
                    "Bengaluru only."
                ),
                team_style_preference="product-minded",
                preferred_locations=["Remote", "Bengaluru"],
                min_salary_usd=110000,
            ),
            expected_relevant_job_ids=["job_12", "job_01", "job_08"],
        ),
        CandidateScenario(
            scenario_name="Full-stack builder targeting product AI copilots & trust UIs",
            candidate=CandidateProfile(
                candidate_id="cand_07",
                name="Daniel Cho",
                current_role="Full-Stack Engineer",
                years_experience=3.0,
                skills=["TypeScript", "Python", "FastAPI", "PostgreSQL", "React", "Docker"],
                resume_summary=(
                    "Shipped internal ops tools in TypeScript/React and Python/FastAPI APIs at an "
                    "e-commerce company."
                ),
                wants_next=(
                    "Product-minded AI engineer building end-to-end copilot workflows, structured "
                    "outputs, and user-facing explanation UIs."
                ),
                conversation_notes=(
                    "Happy with full-stack AI work, just no agencies or outsourcing studios, no pure "
                    "frontend without AI backend ownership, and remote only."
                ),
                team_style_preference="product-minded",
                preferred_locations=["Remote"],
            ),
            expected_relevant_job_ids=["job_13", "job_09", "job_01"],
        ),
        CandidateScenario(
            scenario_name="Healthcare ETL engineer pivoting to streaming pgvector search infra",
            candidate=CandidateProfile(
                candidate_id="cand_08",
                name="Sofia Alvarez",
                current_role="Data Engineer",
                years_experience=5.0,
                skills=["Python", "SQL", "PostgreSQL", "Spark", "Docker", "Airflow"],
                resume_summary=(
                    "Built Spark ETL jobs and PostgreSQL data marts for healthcare claims ingestion."
                ),
                wants_next=(
                    "Own real-time streaming ingestion, pgvector indexing, and clean SQL schemas "
                    "powering AI search products."
                ),
                conversation_notes=(
                    "Never take pure BI dashboarding, no people management, no crypto, no onsite "
                    "roles, and Remote or New York only."
                ),
                team_style_preference="infra-scale",
                preferred_locations=["Remote", "New York"],
            ),
            expected_relevant_job_ids=["job_14", "job_15", "job_08"],
        ),
    ]


def get_sample_dataset() -> tuple[list[JobPosting], list[CandidateScenario]]:
    """Return `(jobs, scenarios)` for benchmarks, API seeding, and tests."""
    return build_sample_jobs(), build_sample_scenarios()
