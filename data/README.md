# `data/`

Stores local US BTS On-Time Performance datasets and derived tables (gitignored).

- `raw/` — Unmodified source files downloaded from US BTS (CSV/ZIP).
- `interim/` — Validated, typed, deduplicated Parquet/DuckDB datasets.
- `processed/` — Leakage-free, model-ready pre-departure feature tables.
