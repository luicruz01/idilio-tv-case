# Idilio TV Case Study — Database-First Pipeline

## Overview

This project analyzes Idilio TV user behavior to build an end-to-end analytics pipeline: **ingestion → feature engineering → EDA/cohorts → segmentation → predictive models → KPIs/insights**.

The implementation is **Postgres-first** (no Parquet intermediates), using Docker, Alembic (migrations), and SQL templates (Jinja2). All Python scripts reuse a single DB execution layer (`src/db/*`), and the orchestrator (`src/main.py`) can run the full pipeline with one command.

---

## Project Structure

```
idilio-tv-case/
├─ .env.example
├─ docker-compose.yml
├─ requirements.txt
├─ README.md
├─ alembic.ini
├─ alembic/
│  ├─ env.py
│  ├─ script.py.mako
│  └─ versions/                 # schema migrations
├─ db/
│  └─ init/                     # optional bootstrap SQL (pre-Alembic tasks)
│     ├─ 00_schemas.sql
│     ├─ 01_tables.sql
│     ├─ 02_indexes.sql
│     └─ 03_roles.sql
├─ data/
│  └─ raw/
│     ├─ idilio_user_data.csv
│     └─ idilio_analytics_events.csv
├─ sql/                         # Jinja2 SQL templates by layer
│  ├─ raw/
│  ├─ stg/
│  ├─ interim/
│  ├─ features/
│  ├─ processed/
│  └─ analytics/
├─ src/
│  ├─ config.yaml
│  ├─ main.py                   # orchestrator (CLI)
│  ├─ utils.py
│  ├─ db/
│  │  ├─ engine.py              # SQLAlchemy engine from .env
│  │  ├─ run_sql.py             # execute/refresh helpers
│  │  └─ sql_loader.py          # Jinja2 renderer
│  ├─ setup/
│  │  ├─ bootstrap_db.py        # COPY FROM /data/raw → raw.*
│  │  └─ cleanup_legacy_artifacts.py
│  ├─ build_data/
│  │  ├─ merge_users_events.py  # interim.merged_events (MV)
│  │  └─ build_sessions.py      # interim.sessions (MV)
│  ├─ feature_engineering/
│  │  ├─ aggregate_event_metrics.py  # features.user_features (TABLE)
│  │  └─ select_features.py          # processed.* datasets (TABLE)
│  ├─ segmentation/
│  │  ├─ prepare_clustering_dataset.py
│  │  └─ segment_users.py       # labels+profiles → processed.cluster_*
│  ├─ modeling/
│  │  ├─ create_synthetic_targets.py       # (if needed)
│  │  ├─ prepare_supervised_dataset.py     # (optional split from 6.1)
│  │  └─ train_predictive_models.py
│  ├─ evaluation/
│  │  ├─ evaluate_segmentation.py
│  │  └─ evaluate_models.py
│  └─ analytics/
│     └─ build_analytics_views.py
└─ notebook/
   ├─ analytics/
   │  ├─ 1.0.0_ingest_validation.ipynb
   │  ├─ 2.5.0_sessions_exploration.ipynb
   │  ├─ 4.0.0_cohort_retention.ipynb
   │  └─ 7.0.0_kpis_and_insights.ipynb
   ├─ feature_enginnering/  # (sic)
   │  └─ 2.0.0_feature_engineering.ipynb
   └─ modeling/
      ├─ 3.0.0_eda_behavior_patterns.ipynb
      ├─ clustering/5.0.0_segmentation_clustering.ipynb
      └─ churn/6.0.0_predictive_modeling.ipynb
```

---

## Architecture (Layers)

All data flows through PostgreSQL:

- **raw** — CSV ingestion via `COPY` (`sql/raw/*.sql.j2` → `raw.users`, `raw.events`)
- **stg** — minimal standardization (`sql/stg/*.sql.j2` → `stg.users`, `stg.events`)
- **interim** — MATERIALIZED VIEWS (reproducible)
  - `interim.merged_events`, `interim.sessions`
- **features** — engineered features TABLES
  - `features.user_features`
- **processed** — modeling-ready TABLES
  - `processed.clustering_dataset`, `processed.churn_purchase_dataset`, `processed.cluster_*`
- **analytics** — final MVs/Views for business consumption
  - `analytics.user_behavior_daily_mv`, `analytics.usage_by_dimension_mv`, `analytics.cluster_summary`, `analytics.cluster_actions`

**MV concurrency:** For `REFRESH MATERIALIZED VIEW CONCURRENTLY`, ensure a unique index on the MV query key (e.g., `(user_id, event_date)`). If missing, the code falls back to non-concurrent refresh and logs a warning.

---

## Quick Start

### 1) Environment

```bash
# Python 3.13
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2) Database

1. **Copy and edit env:**

```bash
cp .env.example .env
# set POSTGRES_PASSWORD, etc.
```

2. **Start Postgres:**

```bash
docker compose up -d
```

3. **Apply migrations:**

```bash
alembic upgrade head
```

4. **Load raw CSVs (COPY):**

```bash
python -m src.setup.bootstrap_db
```

> `docker-compose.yml` mounts `./data/raw` to `/data/raw` (read-only) for `COPY`.

### 3) Orchestrator (CLI)

Use `src/main.py` to run phases individually or end-to-end:

```bash
# help
python -m src.main --help

# run everything (canonical order)
python -m src.main --only all

# dry-run: just print the plan
python -m src.main --only all --dry-run

# run a range (e.g., from processed to analytics)
python -m src.main --from-phase processed --to-phase analytics

# run all but skip analytics and kpis
python -m src.main --only all --skip analytics,kpis

# debug mode with detailed logging
python -m src.main --only features --log-level DEBUG
```

**Canonical order:**

```
infra → raw → stg → interim → features → processed → segmentation → models → evaluation → analytics → kpis
```

---

## Notebooks (read from DB)

All notebooks query Postgres (no Parquet I/O):

- **analytics/**
  - `1.0.0_ingest_validation.ipynb` — sanity checks on `raw.*`
  - `2.5.0_sessions_exploration.ipynb` — distributions & diagnostics from `interim.sessions`
  - `4.0.0_cohort_retention.ipynb` — monthly cohorts from `raw`/`stg.users`
  - `7.0.0_kpis_and_insights.ipynb` — storytelling & KPIs

- **feature_enginnering/**
  - `2.0.0_feature_engineering.ipynb` — audit of `features.user_features`

- **modeling/**
  - `3.0.0_eda_behavior_patterns.ipynb` — EDA from `features.*`
  - `clustering/5.0.0_segmentation_clustering.ipynb` — profiles & visuals
  - `churn/6.0.0_predictive_modeling.ipynb` — model comparison & metrics

---

## Quality Gates

- **Idempotent:** Scripts use `CREATE OR REPLACE` or safe drop/create patterns.
- **Anti-leakage:** Feature windows (7d/30d) and targets outside the window.
- **Ratios:** Guarded divisions (denominator > 0 → else 0.0).
- **Indexes:** Especially for MVs to support `REFRESH ... CONCURRENTLY`.
- **Targets:** `processed.churn_purchase_dataset` has clean 0/1 targets.
- **Logging:** `loguru`, no secrets in logs.
- **No Parquet:** All reads/writes via Postgres.

---

## What This Repository Answers

Per the case requirements:

1. **User behavior** — `analytics.user_behavior_daily_mv` / `features.user_features` (opens, plays, sessions, exit-rate, etc.)
2. **Patterns by country/device/subscription/language** — `analytics.usage_by_dimension_mv` + EDA notebooks
3. **Segments & profiles** — `processed.cluster_labels` + `processed.cluster_profiles` + `analytics.cluster_summary`
4. **Churn & purchase propensity** — `processed.churn_purchase_dataset` + model training & evaluation
5. **Actions** — `analytics.cluster_actions` (rule-based recommendations) + insights in KPI notebook

---

## Database Connection

### Python API

```python
from src.db.engine import get_engine
from src.db.run_sql import fetch_df, execute_sql, create_table_as, refresh_mat_view

# Query data
df = fetch_df("SELECT * FROM raw.users LIMIT 10")

# Execute DDL/DML
execute_sql("TRUNCATE TABLE stg.temp_users")

# Create table from query
create_table_as(
    "features.user_aggregates",
    "SELECT user_id, COUNT(*) as event_count FROM raw.events GROUP BY user_id"
)

# Refresh materialized view
refresh_mat_view("interim.sessions", concurrently=True)
```

### SQL Templates

Templates use Jinja2 for dynamic SQL generation:

```python
from src.db.sql_loader import render_sql
from src.db.run_sql import execute_sql

sql = render_sql("raw/ingest_users.sql.j2")
execute_sql(sql)
```

---

## Troubleshooting

### DB not ready
```bash
docker compose logs -f postgres
# Wait until "database system is ready to accept connections"
```

### COPY fails
- Ensure `./data/raw` exists and is mounted read-only to `/data/raw`
- Check CSV headers match expected columns
- Verify permissions on CSV files

### MV concurrent refresh error
- Add a unique index over the MV result key columns
- Or run without `--concurrently` flag
- Check logs for specific missing index recommendation

### Missing targets
- Use `src/modeling/create_synthetic_targets.py` (if provided)
- Rebuild processed tables: `python -m src.main --only processed`

### Permissions
- Optionally apply `db/init/03_roles.sql` for custom roles
- Check `.env` file has correct `POSTGRES_USER` and `POSTGRES_PASSWORD`

### Connection Issues
```bash
# Test connection manually
psql -h localhost -U idilio_user -d idilio

# Check container health
docker compose ps
```

---

## FAQ

**Q: How do I force a full rebuild?**  
A: Use the orchestrator from raw onward: `python -m src.main --from-phase raw --to-phase analytics`

**Q: Where do I change session gap or windows?**  
A: Edit `src/config.yaml` → `session_gap_minutes`, `windows_days`, feature lists, preprocessing rules, modeling options.

**Q: Can I refresh only interim?**  
A: Yes: `python -m src.main --only interim`

**Q: How are SQL templates organized?**  
A: `sql/<layer>/*.sql.j2` rendered via `src/db/sql_loader.py` and executed by `src/db/run_sql.py`.

**Q: How do I add an index to support concurrent refresh?**  
A: Create an Alembic migration with `CREATE UNIQUE INDEX` over the MV key columns.

**Q: How do I query from notebooks?**  
A: Use `from src.db.run_sql import fetch_df; df = fetch_df("SELECT ...")`

**Q: How do I back up the database?**  
A: Use `pg_dump`: `docker compose exec postgres pg_dump -U idilio_user idilio > backup.sql`

**Q: How do I restore from backup?**  
A: Use `psql`: `docker compose exec -T postgres psql -U idilio_user idilio < backup.sql`

---

## Development Workflow

### Making Schema Changes
```bash
# Create a new migration
alembic revision -m "add user segments table"

# Edit the generated file in alembic/versions/
# Add upgrade() and downgrade() logic

# Apply migration
alembic upgrade head

# Rollback if needed
alembic downgrade -1
```

### Refreshing Data
```bash
# Reload raw data (truncates and reloads)
python -m src.setup.bootstrap_db

# Refresh materialized views
python -m src.main --only interim
```

### Adding New SQL Templates
1. Create `.sql.j2` file in appropriate `sql/` subdirectory
2. Use `render_sql()` to load and execute
3. Pass variables via `**params` for dynamic values

---

## Logging

All database operations use `loguru` for consistent logging:
- **INFO**: Successful operations, row counts
- **ERROR**: Query failures, connection issues
- **DEBUG**: SQL statements (use `--log-level DEBUG`)

Secrets (passwords, connection strings) are never logged.

---

## License

Internal use — Idilio TV case study.
