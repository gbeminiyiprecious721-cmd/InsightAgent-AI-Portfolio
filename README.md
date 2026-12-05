# InsightAgent AI

[![Tests](https://github.com/gbeminiyiprecious721-cmd/InsightAgent-AI-Portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/gbeminiyiprecious721-cmd/InsightAgent-AI-Portfolio/actions/workflows/tests.yml)

**An analytics assistant designed to withhold any answer it cannot verify against approved documents, with its failures measured and published.** InsightAgent AI answers questions about NYC Yellow Taxi data in two separate ways: SQL computes every metric, and a local language model explains approved project documents. Every claim the model makes must quote its source, and deterministic checks on numbers, negation, scope and completeness decide whether an answer is shown, shown as partial, or withheld.

> **Portfolio status:** local development preview, not a public hosted application. The public repository runs on synthetic data; the development-build screenshots and trial results are separately labelled. The held-out claim-verification evaluation has known failures.

![InsightAgent AI Executive Overview showing the NYC Yellow Taxi analytics dashboard](docs/screenshots/dev-build-executive-overview.png)

*Executive Overview — screenshot from the local development build (29 November 2026), using validated January 2025 NYC Yellow Taxi data. This is a screenshot, not a live dashboard link.*

**Start here:** [Dashboard screenshots](#screenshots) · [Architecture](#architecture) · [Evaluation and limitations](docs/evaluation.md) · [Run the synthetic snapshot](#install-and-run)

## What the trials show

Three small live trials, each asking seven fixed questions (six the corpus can answer and one out of scope) through the real Ask AI page on a local `qwen3:8b` model:

- **No unsupported claim was shown as verified** in any trial, and the out-of-scope question was refused every time.
- **Trial 1:** one answer verified (correct but incomplete). **Trial 2:** one verified, one partial. **Trial 3:** four complete and correct, one partial, one wrongly withheld.
- Trial 3 missed its target of five complete answers out of six, and the fix for the wrongly withheld answer is not yet validated in a live run.
- **A separate held-out test of the claim checks (24 November 2026, 40 claim pairs, run once) failed 8 of its 14 gates**, including 7 of 16 contradicting claims accepted as supported by the deterministic support check. The trials above used development questions, so they are not a held-out result.

Seven questions, each run once and each displayed answer checked against its sources without an independent reviewer, show that the withhold-first design behaved as intended on these questions. They do not show that the checks are reliable, and the held-out test says they are not yet. Details and limits: [docs/evaluation.md](docs/evaluation.md).

## The problem

Operations and finance teams want quick answers about trip volume, fares, zones
and data quality, and they need to trust those answers. Dashboards are reliable
but rigid. Chat assistants are flexible but can invent numbers or misstate
rules. InsightAgent AI keeps the two roles apart:
- **SQL computes every metric**, through fixed, reviewed queries and a read-only
  database role.
- **The language model only explains approved documents.** Every claim must
  quote its source. Claims that fail verification are withheld rather than
  shown.

## What this repository contains

A public snapshot that runs on **synthetic data**: generated trips and zones, a generated Markdown corpus, and deterministic stand-ins for the model. The private development build is ahead of it and holds the real January 2025 data (3,475,204 recorded trips) and the live-model trials. You can run the unit tests and the citation-and-abstention fixture without PostgreSQL, Ollama or a network connection; see [Install and run](#install-and-run).

> **Status: local development preview, not production-ready.** One machine, loopback only, no production authentication or deployment, no independent validation of the assistant, and answer-verification defects still being corrected.

## Six workspaces

This repository is a **public snapshot** that runs on synthetic data. The
private development build is ahead of it. The table shows where each workspace
stands in each.

| Workspace | Purpose | This repository (synthetic demo) | Development build |
|---|---|---|---|
| Executive Overview | Trip, fare and tip totals; daily, hourly and weekday activity | Working | Working on real January 2025 data |
| Geographic Intelligence | Pickup-zone map, rankings, boroughs, origin and destination | Working (the map needs optional geometry) | Working on real data |
| Data Quality | Validation flags, record categories and KPI eligibility | Working | Working on real data |
| Ask AI | Questions answered from approved documents, with verified citations | Citation and abstention test fixture; live model disabled | Working; controlled live-model trials |
| Trip Analytics | Distance, duration, fares, tips, payment methods and outliers | Placeholder page | Working on real data |
| Document Intelligence | Browse the approved document corpus and hand questions to Ask AI | Placeholder page | Working |

## Architecture

```mermaid
flowchart LR
    Raw[Taxi trip records] --> Pipeline[Python validation and quality flags]
    Pipeline --> DB[(PostgreSQL, socket only)]
    DB -->|read-only role, named SQL queries| UI[Streamlit workspaces]
    Docs[Approved project documents] --> Index[Passages and vector index]
    Index --> Retrieval[Hybrid retrieval]
    Retrieval --> LLM[Local model via Ollama]
    LLM --> Verify[Claim and citation verification]
    Verify -->|verified, partial or withheld| UI
```

- **Python pipeline.** It validates each monthly Parquet file, flags rather than
  deletes questionable records, and loads PostgreSQL.
- **PostgreSQL.** It runs without a TCP listener. Streamlit reads only
  reporting views, through a read-only reader role with a 5-second statement
  timeout.
- **Streamlit.** It runs each workspace from allowlisted, named SQL queries.
- **RAG.** An approved document corpus is split into passages and embedded.
  Retrieval combines vector and keyword search. In the development build, a
  local model served by [Ollama](https://ollama.com) (`qwen3:8b`, with
  `nomic-embed-text` embeddings) drafts each claim together with a quote.
- **Verification.** Each quote must appear in its cited passage. Checks cover
  numbers, negation, scope, field identity and completeness. The answer is
  shown as verified, as partial (naming the missing condition) or withheld.
  No paid API is used.

In this repository the model calls are replaced by a deterministic fixture, so
the citation and abstention path runs without Ollama or a downloaded model. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the snapshot's component
diagram.

## Screenshots

These come from the **local development build** (browser checks, 29 November
2026). They are not produced by this repository's synthetic demo, which has a
simpler interface and placeholder pages for two workspaces.

| Executive Overview: real January 2025 data | Geographic Intelligence: real January 2025 data |
|---|---|
| ![Executive Overview showing 3,475,204 recorded trips, signed fares and tips, and daily, hourly and weekday charts](docs/screenshots/dev-build-executive-overview.png) | ![Geographic Intelligence with a pickup-zone map and the top 10 pickup zones](docs/screenshots/dev-build-geographic-intelligence.png) |
| **Trip Analytics: real January 2025 data** | **Ask AI: synthetic test mode, no live model** |
| ![Trip Analytics showing the distance distribution, percentiles and excluded records](docs/screenshots/dev-build-trip-analytics.png) | ![Ask AI showing one verified answer with its source and one question with no verified evidence](docs/screenshots/dev-build-ask-ai-synthetic.png) |

## Data: real, synthetic and live-model results

| Kind | Where | What it covers |
|---|---|---|
| **Real analytics** | Development build only; no TLC records are shipped here | January 2025 Yellow Taxi trip records from [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), validated and loaded into PostgreSQL |
| **Synthetic data** | This repository | Generated trips and zones for the dashboard demo; generated Markdown, embeddings and model responses for the RAG test fixture |
| **Controlled live-model trials** | Development build only | Seven fixed questions asked through the real Ask AI page on a local model, each run approved in advance |

## Results

These are measured results with their date and source. Development-build
figures come from its project status record, which this repository does not
include.

| Result | Value | Date | Source |
|---|---|---|---|
| January 2025 source records | 3,475,226 | 28 Nov 2026 | Development build, real data |
| Recorded trips (pickup in January) | 3,475,204; the raw file, validated file and database agree | 28 Nov 2026 | Development build, real data |
| Signed recorded fares and tips | $59,362,716.98 and $10,285,923.40 | 28 Nov 2026 | Development build, real data |
| Pickup zones with trips; mapped trip coverage | 261; 99.7% | 28 Nov 2026 | Development build, real data |
| Approved RAG corpus | 4 documents, 30 passages | 29 Nov 2026 | Development build |
| Development test suite | 447 passed, 1 skipped; six-workspace browser check 45/45 | 29 Nov 2026 | Development build |
| Live-model trials (6 answerable questions and 1 out of scope each) | Trial 1: 1 verified (correct but incomplete). Trial 2: 1 verified, 1 partial. Trial 3: 4 complete and correct, 1 partial, 1 wrongly withheld. The out-of-scope question was refused every time | 30 Nov 2026 | Development build, local `qwen3:8b` |
| Unsupported claims shown as verified in those trials | 0 | 30 Nov 2026 | Development build; each displayed answer checked against its sources (not an independent review) |
| This repository's test suite | 136 passed, 1 expected failure (a documented gap) | 1 Dec 2026 | The pinned lock on macOS (arm64), Python 3.14, with no PostgreSQL, Ollama or network access; CI runs Python 3.12 on Ubuntu |

Trial 3 missed its target of 5 complete answers out of 6. A correction for the
wrongly withheld answer is under review and has not been validated in a live
run. The assistant has had no independent evaluation, so these small trials do
not demonstrate production quality.

## Install and run

These instructions were validated on **Apple Silicon macOS** with Python 3.12
and PostgreSQL 18. Other platforms have not been tested; GitHub Actions runs only
the unit tests, on Linux (see [Tests](#tests)).

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-portfolio.lock
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q tests/unit
```

### Synthetic dashboard

This needs the PostgreSQL 18 tools (`initdb`, `pg_ctl`, `createdb`). Use a short
scratch path for the Unix socket. If several PostgreSQL versions are installed,
make sure `pg_config` points to version 18.

```bash
demo_home="$(mktemp -d)"
/usr/bin/env -i HOME="$demo_home" PATH=/usr/bin:/bin TMPDIR=/tmp \
  INSIGHTAGENT_DEMO_PGBIN="$(pg_config --bindir)" \
  INSIGHTAGENT_DEMO_PYTHON="$PWD/.venv/bin/python" \
  /bin/bash scripts/local_dashboard_demo.sh
```

Open <http://127.0.0.1:8515>. Set `INSIGHTAGENT_DEMO_PORT` to use a different
loopback port.
- **What it starts:** a disposable PostgreSQL database with generated records,
  and Streamlit on loopback only.
- **Stopping:** Ctrl-C stops both processes. The scratch directory is kept for
  inspection.
- **What is unavailable:** Ask AI live inference stays disabled, and the map
  panel shows an unavailable state without the optional zone geometry.

### Ask AI citation fixture

```bash
.venv/bin/python -m pytest -v tests/unit/test_portfolio_rag.py
```

The fixture builds a real index from generated Markdown, retrieves passages,
verifies a citation and abstains on an out-of-scope question. Embeddings and
model responses are deterministic, so it measures neither model quality nor
latency.

## Tests

The [Tests workflow](.github/workflows/tests.yml) runs on every push and pull
request:
- Ubuntu, Python 3.12, the pinned `requirements-portfolio.lock`;
- `pytest tests/unit`.

All 137 unit tests (136 passing, plus one strict expected failure that documents a known gap in the claim checks) are portable. Database access is mocked and the RAG test uses
fixtures, so no test needs PostgreSQL, Ollama, private paths or evaluation data.
**No test is excluded.** The queries behind each dashboard page run concurrently, so the tests that check them compare the set of queries, not their order.

The dashboard launcher and browser checks are not part of CI, because they need
a local PostgreSQL 18 and a browser.

## Limitations

- This is a single-machine development preview. It has no production
  authentication, deployment, monitoring or backup configuration.
- The repository ships synthetic data only. The real-data and live-model results
  above come from the development build and cannot be reproduced from this
  snapshot.
- The AI assistant has had no independent evaluation. The live trials are small
  and were run once per question.
- The setup is tested only on Apple Silicon macOS. Linux runs only the unit
  tests, in CI.

## Licence and attribution

**BuiltByPrecious.** The original project code in this repository is copyright
2026 Gbeminiyi Precious Awolade and released under the [MIT License](LICENSE).
Third-party libraries and referenced inputs remain under their own licences.

The analytics design is based on the public
[NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
This repository contains no TLC records, zone shapes, model weights, private
service configuration, evaluation data or operational logs.

See:
- [Attribution](ATTRIBUTION.md);
- [Third-party notices](THIRD_PARTY_NOTICES.md);
- [Dependency and input references](docs/THIRD_PARTY.md).
