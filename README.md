# InsightAgent AI

InsightAgent AI pairs deterministic taxi analytics with evidence-backed
document question answering. This portfolio snapshot demonstrates the code
paths with synthetic inputs on a single machine.

- **Dashboard:** Streamlit reads fixed PostgreSQL reporting queries through a
  restricted role. The demo seeds a disposable database from generated records.
- **RAG:** A local document corpus and hybrid retrieval feed an answer
  verifier. The reproducible fixture builds a vector index, verifies a citation,
  and abstains on an out-of-scope question using deterministic model responses.

## Architecture

A Python pipeline validates generated records and loads them into a disposable
PostgreSQL database. Streamlit uses named SQL queries through a restricted
reporting role. The separate Ask AI fixture builds a corpus and vector index
from synthetic Markdown, retrieves passages and verifies answer citations.

See [Architecture](docs/ARCHITECTURE.md) for the component diagram.

## Install

Use Python 3.12 and PostgreSQL 18 tools (`initdb`, `pg_ctl`, `createdb`).
The commands were validated on Apple Silicon macOS. The install resolves
pinned packages from PyPI. No package binaries are included.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-portfolio.lock
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q tests/unit
```

The RAG test can be run on its own.

```bash
.venv/bin/python -m pytest -v tests/unit/test_portfolio_rag.py
```

It uses generated Markdown and fixture embeddings and model responses, so it
requires neither Ollama nor a downloaded model. It exercises real index build,
retrieval, citation verification and abstention. It does not measure model
quality or generation latency.

## Run the synthetic dashboard

Use a short scratch path for the Unix socket. Point `pg_config` to your
PostgreSQL 18 installation if multiple versions are installed.

```bash
demo_home="$(mktemp -d)"
/usr/bin/env -i HOME="$demo_home" PATH=/usr/bin:/bin TMPDIR=/tmp \
  INSIGHTAGENT_DEMO_PGBIN="$(pg_config --bindir)" \
  INSIGHTAGENT_DEMO_PYTHON="$PWD/.venv/bin/python" \
  /bin/bash scripts/local_dashboard_demo.sh
```

Open <http://127.0.0.1:8515>. The dashboard binds only to loopback. PostgreSQL
has no TCP listener. The launcher prints the synthetic workspace path and
stops both processes on Ctrl-C. The private scratch directory is retained for
local inspection. Use a different loopback port by setting
`INSIGHTAGENT_DEMO_PORT` in the command above.

The dashboard launcher keeps Ask AI live inference disabled. Run the RAG
fixture above to demonstrate the citation and abstention workflow. The
Geographic Intelligence tables can use synthetic zone labels. The map panel
requires optional geometry and has an unavailable state in this export.

## Verification and limitations

The exported suite passed 109 tests in an isolated Python 3.12 installation on
Apple Silicon macOS with PostgreSQL 18.7. The dashboard returned HTTP 200,
rendered synthetic metrics through its SCRAM reader and rejected a database
write by that reader.

The demo is intended for the local operator. It binds to loopback and does
not include production authentication or deployment configuration. Raw TLC
records and private service settings are outside the demo. The fixture uses
deterministic embeddings and responses, so it supplies no independent model
quality or performance measurements.

## Attribution and licences

The original analytics design uses [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
The snapshot uses generated data and ships no TLC records, zone shapes, model
weights, private service configuration, evaluation data or operational evidence.
BuiltByPrecious. Owner-controlled original project code is available under
the [MIT License](LICENSE). Third-party components retain their own terms.
See [attribution](ATTRIBUTION.md), [third-party notices](THIRD_PARTY_NOTICES.md)
and [dependency and input references](docs/THIRD_PARTY.md).
