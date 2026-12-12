<div align="center">

# ResearchReview-Agent

**Turn a research question into a literature review grounded in evidence.**

Multi-source search · Structured evidence · Specialist agents · Citation verification

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[中文](README.md) | **English**

[Quick start](#quick-start) · [Usage](#usage) · [How it works](#how-it-works) · [Documentation](#documentation)

</div>

ResearchReview-Agent is an AI agent for academic literature reviews. Give it a topic, a time range, and writing requirements. It searches for papers, organizes evidence, synthesizes research directions, and drafts research backgrounds, state-of-the-art sections, related work, or narrative reviews with references.

Refine the scope through conversation, edit the paper collection, and continue your research. Trace claims in the draft back to papers and source passages.

## What you can build

| Goal | Example input | Deliverable |
| --- | --- | --- |
| Explore a research area | “Map the main research directions in retrieval-augmented generation” | State of the art and research directions |
| Introduce a research problem | “Explain the background and motivation for few-shot action recognition” | Research background with references |
| Position your own work | Supply your research problem, method, and contributions | A related-work section centered on your work |
| Draft a literature review | Specify a topic, years, language, and reference count | A review draft with a bibliography |

## Key features

- **Find papers across sources** — Search arXiv, Semantic Scholar, OpenAlex, and Crossref; deduplicate results and verify metadata.
- **Retrieve at two levels** — Rank papers, then retrieve field-specific evidence from their text using BM25, dense retrieval, RRF, and reranking.
- **Turn papers into evidence** — Use PyMuPDF to parse PDFs page by page, identify sections, then split each page-section span into chunks of up to 512 tokens with 15% target overlap by default. Field-level retrieval supports extraction of research questions, methods, data, findings, and limitations with page numbers and exact source offsets. Previous-page context can help interpret a continuation while quotes are checked against the current page (see `app/tools/chunk_pdf.py` and `app/tools/extract_paper_card.py`).
- **Coordinate specialist agents** — Main plans the research; Search, Analysis, Writing, and Check handle retrieval, evidence analysis, drafting, and verification, then use feedback to guide the next step.
- **Trace claims and citations** — Link draft claims to evidence and check citation identity, semantic support, numbers, and research constraints.
- **Continue and revise research** — Clarify the scope, exclude papers, resume from checkpoints, and regenerate using existing work.
- **Inspect the process** — Follow progress and verification results in Streamlit; explore decisions, tool steps, and model usage in an HTML execution report.

## Quick start

### 1. Clone and install

Use Python 3.11. Conda is the recommended setup:

```bash
git clone https://github.com/Pryer/ResearchReview-Agent.git
cd ResearchReview-Agent
conda env create -f environment.yml
conda activate rragent
```

With an existing Python environment:

```bash
python -m pip install -r requirements.txt
```

### 2. Configure models and storage

Copy `.env.example` to `.env` and fill in these settings:

| Component | Settings |
| --- | --- |
| Chat and writing model | `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`; supports OpenAI-compatible APIs |
| Retrieval models | `DASHSCOPE_API_KEY`, `RETRIEVAL_EMBEDDING_URL`, and `RETRIEVAL_RERANK_URL`; uses native DashScope endpoints |
| Vector storage | PostgreSQL + pgvector by default; set a separate `CARD_VECTOR_DATABASE_URL` |

Application data uses SQLite by default. Full-text vector indexes use separate storage. For a new pgvector deployment, create the database and install the vector extension, then initialize the project tables:

```bash
python scripts/manage_vectorstore.py migrate
python scripts/check_rag_runtime.py
python scripts/check_llm_api.py --target primary
```

`POST /api/library/import_pdf` accepts a `file_path` query parameter pointing to a PDF inside `LIBRARY_IMPORT_DIR`. Importing sends parsed text to the configured analysis model (which may incur model API costs) and persists only cards that pass validation with grounded source evidence.

SQLite automatically adds the `source` column to `paper_cards` during initialization, recording missing legacy sources as `unknown`. Existing deployments using other relational databases must add `source VARCHAR(64) NOT NULL DEFAULT 'unknown'` before upgrading. Separate vector databases require no schema changes.

See [Windows Conda + pgvector](docs/guides/windows-conda-pgvector.md) for database deployment and [retrieval and storage configuration](docs/guides/hierarchical-rag-migration.md) for backend options and migration. All settings are listed in [.env.example](.env.example).

### 3. Start the application

Start the API in one terminal:

```bash
python run_api.py
```

Activate the same environment in a second terminal and start the UI:

```bash
conda activate rragent
python run_chat_frontend.py
```

Open the Streamlit address printed in the terminal and enter your research request. The API uses port `8000` and the UI uses port `8501` by default. Interactive API documentation is available at the backend's `/docs` path.

## Usage

### Research through the UI

```text
Review retrieval-augmented generation for open-domain question answering
from 2020 to 2023. Write the state of the art in English, organize it
by research method, and cite at least 5 distinct papers.
```

The agent interprets the scope, searches and screens papers, organizes evidence, and produces a candidate draft. Inspect papers and citation checks in the UI, then request a revision:

```text
Remove the second paper and revise the section to focus on the role
of different retrievers.
```

### Submit a task through the API

Send this JSON to `POST /api/reviews/jobs`:

```json
{
  "session_id": "rag-review-demo",
  "user_query": "Review retrieval-augmented generation for open-domain question answering from 2020 to 2023. Write the state of the art in English and cite at least 5 distinct papers.",
  "delivery_mode": "draft_first"
}
```

Use the returned task identifier with `GET /api/reviews/jobs/{job_id}` to follow progress and retrieve results.

| Action | Endpoint |
| --- | --- |
| Start research or continue a session | `POST /api/reviews/jobs` |
| Follow task progress | `GET /api/reviews/jobs/{job_id}` |
| Cancel a task | `POST /api/reviews/jobs/{job_id}/cancel` |
| Edit the paper collection and regenerate | `POST /api/reviews/jobs/revise` |
| Read a research session | `GET /api/reviews/sessions/{session_id}` |

The default `draft_first` mode can deliver a draft with outstanding items before further refinement. Choose `strict` to require formal quality gates before delivery. Results report both the delivery status and whether the original requirements are satisfied.

See [examples/](examples/README.md) for related-work requests, scope clarification, and checkpoint recovery.

## How it works

```mermaid
flowchart TD
    U[Research request] --> P[Session and planning: resolve scope and build search plan]
    P -->|Ready| M[Main: coordinate research actions]
    P -->|More input needed| Q[Wait for user clarification]
    P -->|Unsupported request or planning failure| X[Return status and reason]
    M --> G[Server issues a delegation grant]
    G --> R[DelegationRunner: authorized actions]
    R --> S[Search / Analysis / Writing / Check]
    S --> C[Controller: validate and commit]
    C --> F[Delegation outcome and quality feedback]
    F --> M
    M -->|Request delivery| D[Delivery checks and draft publication]
    D -->|Verification and quality gates pass| O[Final review]
    D -->|Draft preflight passes| B[Draft marked partial]
    D -->|Standalone paper lookup| L[Paper results]
    D -->|Delivery pending| M
    M -->|More input needed| Q
    M -->|Blocked, failed, or cancelled| X
```

Main selects a capability, goal, and scope. The server resolves the role and issues a delegation grant. Search and Analysis may run several authorized actions per delegation, with checks and commits at each step. The default local strategy is deterministic. Search and Analysis can use ReAct. Plan-and-Act is available for the Analysis `evidence_build` delegation. Writing and Check use direct execution.

Writing submits a candidate. An independent Check binds its findings to that version and its evidence. Main can delegate a targeted revision and arrange a fresh check. In draft-first mode, a draft can be published after preflight while verification continues. Background jobs and direct Python entry points use the same persistence mechanism. Checkpoints and budgets are stored per session. A direct call without a session ID creates one.

See [the review delegation diagram](docs/core/assets/research-review-flow.svg) for the delegation flow; package layering boundaries are enforced statically by `tests/test_architecture_boundaries.py`.

## Evaluation

Across three topics and 480 frozen candidates with mixed-source relevance labels, RRF + reranking achieved **94.91% Precision@72**, compared with **87.04%** for Dense (**+7.87 percentage points**). Recall@120 was 95.43% and 95.70%, respectively.

In 12 controlled verification cases, all 8 citation/numeric faults were detected and all 4 unchanged controls were accepted. Deterministic checks and the semantic-model-assisted run produced identical classifications (see `scripts/benchmark_review_quality.py` and `tests/test_review_quality_benchmark.py`).

| Validation on 2026-11-18 | Observed result at the time |
| --- | --- |
| Full `rragent` regression at the v2 release | **2,769 tests passed**, including native pgvector integration |
| Live exact-title lookup over HTTP | The background job completed and exported an execution report |
| Draft-first review | One run delivered an editable `partial` draft with five references |
| Strict research-status review | Structure checks passed, followed by revision, independent checking, and claim rebuilding. Two unreferenced synthesis claims blocked formal delivery |

Independent review against the original sources is pending. See the [historical validation record](docs/validation/2026-11-18-v2-live-closeout.md) for conditions, constraints, and outcomes.

## Documentation

See the [documentation index](docs/README.md) for the full catalog.

| Topic | Guide |
| --- | --- |
| Delegation flow and validation archive | [Delegation diagram](docs/core/assets/research-review-flow.svg) · [Validation record](docs/validation/2026-11-18-v2-live-closeout.md) |
| UI and multi-turn research | [UI guide](docs/guides/CHAT_FRONTEND_GUIDE.md) · [Research sessions](docs/guides/multi_turn_research.md) |
| Retrieval models and vector storage | [Retrieval configuration](docs/guides/hierarchical-rag-migration.md) · [Windows Conda & pgvector](docs/guides/windows-conda-pgvector.md) · [.env.example](.env.example) |
| Execution timelines and manual audit | [HTML reports](docs/guides/execution-reports.md) · [Field review](docs/guides/field-review-workflow.md) · [Real E2E audit](docs/guides/real-e2e-audit.md) |
| Release changes and agent rules | [Changelog](CHANGELOG.md) · [AGENTS.md](AGENTS.md) |

CNKI is available through a Selenium adapter that deployment operators can explicitly enable with appropriate access authorization. See [.env.example](.env.example).

## Development and contributions

```powershell
conda activate rragent
$env:RRA_OFFLINE_TESTS = "1"
$env:CNKI_ENABLED = "false"

# Install static analysis tools aligned with CI
python -m pip install fastapi==0.115.0 pydantic==2.9.2 pydantic-settings==2.5.2 sqlalchemy==2.0.35
python -m pip install ruff==0.17.7 mypy==1.18.2 types-requests==2.32.4.20250913
ruff check .
python -m mypy

# Architecture/invariant guards and full offline regression suite
python -m pytest -q tests/test_architecture_boundaries.py tests/test_doc_invariants_guard.py
python -m pytest -q
```

Mypy checks the modules listed in `tool.mypy.files` in `pyproject.toml`, covering state contracts, data models, the runtime kernel, evidence recovery, and PDF library import. Offline tests use the V2 scheduler by default, while legacy protocol compatibility tests opt in explicitly via the `legacy_pipeline` fixture. Application code lives in `app/`, tests in `tests/`, and standard requests in `examples/`. Layering and invariant checks live in `tests/test_architecture_boundaries.py` and `tests/test_doc_invariants_guard.py`; project rules live in [AGENTS.md](AGENTS.md).

The latest offline regression run on 2026-12-12 passed **3,025 tests (18 skipped)** (the 18 skipped tests require a standalone PostgreSQL/pgvector test database); live provider runs and independent human review are tracked separately in the validation record above.

Bug reports, feedback, feature ideas, and pull requests are welcome. Open an [Issue](https://github.com/Pryer/ResearchReview-Agent/issues) with your environment, reproduction steps, and redacted error details.
