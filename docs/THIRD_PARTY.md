# Third-party inputs and dependencies

| Component | Portfolio treatment |
|---|---|
| [NYC TLC trip records and zone references](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | Upstream public download source for the original analytics design. Trips, lookups, maps and derived datasets are excluded. The portfolio demo creates synthetic inputs. |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) and [Nomic Embed Text v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | The upstream model cards list Apache 2.0. Neither the upstream weights nor the Ollama-packaged artifacts are included. |
| [PostgreSQL](https://www.postgresql.org/about/licence/) | Install separately under the PostgreSQL License. No binaries are bundled. |
| Python packages | Install the pinned versions from PyPI. Package notices and licences are supplied with their distributions. This snapshot contains dependency declarations only. |

Key resolved package metadata includes Apache-2.0 (Streamlit, PyArrow),
MIT (Plotly, DuckDB), BSD-3-Clause (pandas), LGPL-3.0-only (psycopg and
psycopg-binary) and MPL-2.0 (certifi). NumPy's wheel metadata lists multiple
licences. Any future package or model bundling would need its own notices
and redistribution review.
