# Portfolio architecture

```mermaid
flowchart LR
    Rows[Synthetic trip rows and zones] --> Pipeline[Python validation and load]
    Pipeline --> DB[(Socket-only PostgreSQL)]
    DB -->|Restricted reader and named queries| UI[Loopback Streamlit dashboard]
    Doc[Synthetic Markdown] --> Index[Corpus and vector index]
    Index --> Retrieval[Hybrid retrieval]
    Retrieval --> Verification[Answer and citation checks]
    Fixture[Deterministic model responses] --> Verification
    Verification --> Result[Citation or abstention]
```

The dashboard and the RAG fixture run separately. Dashboard startup generates
a PostgreSQL data directory and Unix socket. The application connects through
a dedicated SCRAM reader which is restricted to reporting views. The separate
RAG test uses temporary corpus and index paths and does not publish a corpus
or call the database, model server, or private infrastructure.
