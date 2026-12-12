# ExecuAI – Intelligent Executive Dashboard (AgentAI-041)

ExecuAI is a spatial glassmorphism executive business intelligence (BI) platform built with **Streamlit**, **DuckDB**, **Prophet**, **scikit-learn**, **Plotly**, **ReportLab**, and **LangChain**. It unifies 42 semantic-layer KPIs across six business domains with role-based access control (RBAC), statistical anomaly detection, 90-day forecasting, conversational Q&A, automated executive summaries, board reports, risk scoring, and scenario simulation.

> **Important:** All datasets in `data/` and `sample_data/` (as well as `output/benchmarks.csv`) are **synthetic demonstration data** generated deterministically by `scripts/generate_data.py` (seed `42`).

---

## Features

- **Command Center (CEO Cockpit)**: Composite KPI Health Index (0–100), hero financial card with INR Lakh/Crore formatting, 2×2 highlighted KPI cluster, completed-month revenue & EBITDA charts (excluding incomplete trailing calendar months), 5-column priority KPI sparkline matrix, risk overview, recent anomalies, and one-click weekly executive summary.
- **KPI Deep-Dive**: Multi-grain time series (`day`, `week`, `month`, `quarter`), dimensional breakdowns (`channel`, `department`, `weekday`, `month`, `quarter`), weekly correlation matrix (`association ≠ causation`), 3-month formatted forecast table (`Period`, `Forecast`, `Lower Bound`, `Upper Bound`), and 4-line AI explanation.
- **Anomaly Detection**: Dual-method statistical detection combining rolling 30-day weekday-adjusted Z-score and multivariate `IsolationForest`, interactive anomaly inspector, readable precision/recall evaluation cards, and hedged AI explanations (explicitly stating when the cause is unknown due to absent correlated KPIs).
- **Trends & Forecasts**: Multi-horizon momentum matrix (`WoW`, `MoM`, `QoQ`, `YoY`, trajectory), Prophet 90-day forecasts with 80% prediction intervals (Holt-Winters fallback), INR/percentage/count table formatting, and chronological 90-day holdout MAPE benchmarks.
- **ExecuAI Assistant (Ask ExecuAI)**: Deterministic LangChain tool routing (`kpi_retrieval`, `trend_analysis`, `anomaly_retrieval`, `forecast_retrieval`, `risk_analysis`, `secure_sql`), topbar quick AI search bar, frosted-glass loading animation, inline Plotly charts, SQL citations, and read-only SQL console (for `Analyst`, `Admin`, `CEO`).
- **Executive Summary Generator**: Role-scoped `weekly`, `monthly`, and `quarterly` briefings with live Gemini/OpenAI commentary (or clearly labelled Demo Mode), persisted in session state, with single-page weekly PDF and Markdown exports.
- **Board Report & Board Deck**: Multi-page ReportLab PDF board packet (`ExecuAI Board Report`, `INR` formatting, embedded charts, 15-KPI appendix) and 14-slide JSON board presentation deck with speaker talking points (`CEO`, `Board`, `Admin`).
- **Risk Radar & Peer Benchmarks**: Likelihood-impact risk matrix across all 6 domains, KPI-specific mitigation actions, and clearly labelled synthetic mock peer quartile benchmarks.
- **What-If Simulator**: Non-destructive 30-day sensitivity modeling (revenue growth, pricing, gross margin, opex, headcount, CAC) with live baseline comparison, Cash Runway calculation, and scenario explanation.
- **Admin Panel**: Editable KPI targets (`semantic_layer/metrics.yml`), Health Index weights (`config/health_weights.json`), role matrix inspection, **Inject New Day** live simulator (with immediate date refresh), confirmation-gated **Reset Synthetic Dataset**, model retraining, Audit/Security/GenAI log viewers, runtime diagnostics cards, and **Change Password**.

---

## Technologies Used

- **UI & Visualization**: Streamlit (`>=1.36`), Plotly, custom spatial glassmorphism CSS with Dark/Light modes and sticky icon dock (`components/ui.py`)
- **Semantic Layer & Data**: DuckDB, Pandas, NumPy, PyYAML
- **Forecasting & ML**: Prophet (with `statsmodels` Holt-Winters fallback), `scikit-learn` (`IsolationForest`), XGBoost, Joblib
- **Generative AI**: LangChain (`langchain-core`), `langchain-google-genai` (Gemini), `langchain-openai` (OpenAI)
- **Reporting**: ReportLab, Kaleido (with native ReportLab chart fallback)
- **Testing**: `pytest`, Streamlit `AppTest`

---

## Architecture

```text
scripts/generate_data.py ──▶ data/*.csv (synthetic daily tables, 6 domains)
                                │
                                ▼
                        DuckDB in-memory views (services/db.py)
                                │
                                ▼
semantic_layer/metrics.yml (42 KPI SQL definitions & rollup rules)
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
services/rbac.py        services/anomaly.py     services/forecast.py
(PBKDF2 auth, RBAC,     (Z-score + IsoForest)   (Trends + Prophet 90d)
 role-scoped frames)            │                       │
        │                       ▼                       ▼
        ├──────────────▶ services/risk.py & services/sim.py
        ├──────────────▶ services/sqlguard.py & services/qa.py
        └──────────────▶ services/llm.py & services/reports.py
                                │
                                ▼
                     app.py + components/ui.py
```

Derived pipeline artifacts are written to `output/`, and operational/security/GenAI logs are recorded in `logs/`.

---

## Installation & Local Run

```bash
git clone <your-repo-url>
cd ExecuAI
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # optional: configure GEMINI_API_KEY or OPENAI_API_KEY
streamlit run app.py
```

- On first run, if `output/kpi_health.csv`, `output/forecasts.csv`, or `output/risk_radar.csv` are missing, the app automatically executes `scripts/run_pipeline.py` (`~15–60s`).
- To regenerate pipeline outputs manually:
  ```bash
  python scripts/run_pipeline.py
  ```
- To rebuild synthetic data and semantic targets from scratch:
  ```bash
  python scripts/generate_data.py && python scripts/build_semantic.py
  ```

---

## Environment Configuration (`.env`)

Copy `.env.example` to `.env` (never commit `.env` or `config/users.json` to GitHub):

| Variable | Description | Default |
|---|---|---|
| `LLM_PROVIDER` | Active LLM provider (`gemini` or `openai`) | `openai` (set `gemini` in `.env.example`) |
| `GEMINI_API_KEY` | Google Gemini API key | `""` |
| `GEMINI_MODEL` | Gemini model ID (e.g. `gemini-2.5-flash`) | `gemini-1.5-flash` |
| `OPENAI_API_KEY` | OpenAI API key | `""` |
| `OPENAI_MODEL` | OpenAI model ID | `gpt-4o-mini` |
| `EXECUAI_DEMO_PASSWORD` | Optional bootstrap password if `config/users.json` does not exist yet | `ExecuAI@Demo1` |
| `EXECUAI_USERS_JSON` | Optional JSON string to pre-seed `config/users.json` on fresh deployment | `""` |

Without a configured API key, ExecuAI runs in clearly labelled **Demo Mode** using deterministic, data-grounded templates. API timeouts, rate limits, or errors fall back safely to templates with a visible warning banner and never leak raw tracebacks, API keys, or response metadata.

---

## KPIs, Dataset Schema & Rollup Rules

### Synthetic Sample Datasets (`data/` & `sample_data/`)
- `finance.csv`: `date, revenue, cogs, gross_margin, opex, ebitda, cash, accounts_receivable, accounts_payable`
- `sales.csv`: `date, bookings, deals_closed, deals_won, pipeline, arr, churn_arr`
- `marketing.csv`: `date, spend, spend_search, spend_social, spend_email, spend_events, impressions, mqls, sqls, new_customers, attributed_revenue`
- `operations.csv`: `date, orders, on_time_orders, defects, units, total_cost, capacity`
- `hr.csv`: `date, headcount, hires, leavers_engineering, leavers_sales, leavers_support, leavers, enps, time_to_hire_days, training_hours`
- `customer.csv`: `date, nps, csat, active_customers, churned_customers, tickets, tickets_within_sla, ltv`
- `anomaly_labels.csv`: `date, table, kpi, kind` (9 labelled synthetic shock events)

### 42 KPIs Across 6 Domains (`semantic_layer/metrics.yml`)
- **Finance (10)**: `revenue`, `cogs`, `gross_margin_pct`, `opex`, `ebitda`, `ebitda_margin_pct`, `cash_balance`, `accounts_receivable`, `accounts_payable`, `dso_days`
- **Sales (7)**: `bookings`, `pipeline`, `arr`, `win_rate_pct`, `avg_deal_size`, `churn_arr`, `deals_won`
- **Marketing (7)**: `marketing_spend`, `impressions`, `mqls`, `sqls`, `cac`, `roas`, `mql_to_sql_pct`
- **Operations (6)**: `orders`, `on_time_delivery_pct`, `defect_rate_pct`, `cost_per_unit`, `capacity_utilisation_pct`, `units_produced`
- **HR (6)**: `headcount`, `hires`, `attrition_pct`, `enps`, `time_to_hire_days`, `training_hours`
- **Customer (6)**: `nps`, `csat`, `active_customers`, `churn_pct`, `support_sla_pct`, `ltv`

### Rollup & Health Index Rules
- **`sum`** (additive flows like `revenue`, `bookings`, `orders`): Summed over the period; targets scale by `period_days / 30`.
- **`avg`** (snapshot/level metrics like `cash_balance`, `arr`, `headcount`, `nps`): Averaged over the period; targets stay fixed.
- **`ratio`** (`gross_margin_pct`, `cac`, `roas`, `on_time_delivery_pct`, `attrition_pct`, etc.): Numerator and denominator are aggregated over the full period before dividing (never averaged daily ratios).
- **`period_ratio`** (`churn_pct`): Period-level ratio whose target scales with `period_days / 30`.
- **Health Index**: Domain-weighted mean (`config/health_weights.json`) of `100 × (1 − min(1, |actual − target| / |target|))` over the latest 30 days vs monthly target (`Green ≥ 75`, `Amber 50–74`, `Red < 50`).
- **Completed-Period Charting**: When plotting monthly or quarterly charts for `sum` and `period_ratio` KPIs, incomplete trailing calendar months/quarters are excluded from completed-period bars/lines and labelled so partial-month totals are not misread as declines.

---

## Role-Based Access Control (RBAC) Policy

Enforced in the data-access layer (`services/rbac.py` & `services/sqlguard.py`):

| Role | Authorised Scope | Exact KPI Count |
|---|---|---|
| **CEO** | All 6 domains (`*`) | **42** |
| **Admin** | All 6 domains (`*`) + Admin Panel | **42** |
| **Analyst** | Sales (7), Marketing (7), Operations (6), HR (6), Customer (6) + `revenue` | **33** |
| **Board** | Designated 15 priority KPIs (`PRIORITY`) + Board Report / Deck | **15** |
| **CMO** | Marketing (7) + Sales (7) | **14** |
| **CFO** | Finance (10) + `cost_per_unit`, `cac` | **12** |
| **COO** | Operations (6) + Customer (6) | **12** |
| **CHRO** | HR (6) | **6** |

> **Note on Role Counts:** Compared to early draft summaries that estimated ~10 KPIs for CMO, the semantic layer defines 7 sales and 7 marketing KPIs (`14` total for CMO), and `Analyst` spans all non-finance domains plus `revenue` (`33` total).

- Passwords use PBKDF2-HMAC-SHA256 (`200,000` iterations, random 16-byte salt per user) in `config/users.json` (gitignored; bootstrapped automatically from `EXECUAI_USERS_JSON` or `EXECUAI_DEMO_PASSWORD` on fresh deployments).
- `rbac.series()` raises `PermissionError` on unauthorised KPIs; `sqlguard` restricts SQL to `SELECT`/`WITH` single statements over role-scoped in-memory `kpi_daily`/`kpi_monthly` views (500-row limit). All decisions are logged to `logs/security_log.csv`.

---

## Testing & Evaluation

Run the full test suite:
```bash
pytest -q tests
```

Run the automated evaluation script (writes `output/evaluation.json`):
```bash
python scripts/evaluate.py
```

---

## Deployment

### Streamlit Community Cloud
1. Push the repository to GitHub (`.env`, `config/users.json`, `logs/`, and `venv/` are excluded via `.gitignore`).
2. Create a new Streamlit Community Cloud app pointing to `app.py`.
3. Add Secrets in the app settings (`LLM_PROVIDER`, `GEMINI_API_KEY`, `GEMINI_MODEL`, and optionally `EXECUAI_DEMO_PASSWORD` or `EXECUAI_USERS_JSON`).

### Render (`render.yaml` included)
1. Connect the GitHub repository as a Web Service (Render detects `render.yaml`).
2. Build command: `pip install -r requirements.txt`
3. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Configure environment variables (`GEMINI_API_KEY`, etc.) in the Render dashboard.
5. Note: Cloud disks are ephemeral unless a persistent disk is mounted at `data/`, `output/`, `logs/`, and `config/`.

---

## Known Limitations

- **Synthetic Data & Mock Benchmarks**: All metrics and peer benchmarks are synthetic; real enterprise connectors are not attached.
- **Health Index Circularity**: `ebitda` is both part of the Health Index and used in the historical correlation check (`r = 0.85`).
- **30-Day Early Warning**: Synthetic one-day shocks have no built-in multi-week precursors (`0/9` prior flags in `output/early_warning_eval.json`), so 30-day early warning is **not** demonstrated.
- **Executive Time Reduction (90%)**: Not measured (requires a timed human baseline study).
- **Live Browser & Mobile Visual Verification**: UI flows and responsive CSS were verified via Streamlit `AppTest` and source inspection; live Chrome/mobile screenshot verification could not run because Chrome remote debugging was unavailable in this environment.
- **Board Deck Format**: Exports structured JSON (`output/board_decks/*.json`); native `.pptx` export is not implemented.
- **Session Management**: Uses Streamlit `session_state` with 60-minute expiry rather than enterprise SSO/OAuth.
