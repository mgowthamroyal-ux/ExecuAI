# Implementation & Testing Checklist

## Completed and Verified (Automated)
- **Synthetic Data & Semantic Layer**: 6 synthetic datasets (`730+` daily rows, 9 labelled shocks) and 42-KPI semantic layer (`semantic_layer/metrics.yml`, `targets.yml`) evaluated live via DuckDB.
- **KPI Health Index**: Weighted domain score verified in `output/health_validation.json` (24-month correlation with EBITDA `0.85 >= 0.70`, revenue `0.93` — partly circular consistency check).
- **Forecasting (Prophet + 90-day Holdout MAPE)**: Finance mean MAPE `2.86% (< 10%)`, non-finance mean MAPE `4.72% (< 15%)`, `95.2%` of KPIs meeting target (`output/evaluation.json`). Incomplete trailing calendar months/quarters are excluded from completed-period charts (`sum`/`period_ratio` rollups).
- **Anomaly Detection**: Rolling 30-day weekday-adjusted Z-score + IsolationForest (`output/evaluation.json`: `80.0%` precision [`8/10`], `88.9%` recall [`8/9`] on base 730-day dataset; `output/anomaly_eval.json`: `72.7%` [`8/11`], `88.9%` recall [`8/9`] with current injected day). Evaluates cleanly in UI cards without raw JSON; unknown-cause handling when correlated KPIs are absent.
- **RBAC & Security**: All 8 roles (`CEO: 42`, `Admin: 42`, `Analyst: 33`, `Board: 15`, `CMO: 14`, `CFO: 12`, `COO: 12`, `CHRO: 6`) enforced in `services/rbac.py` and `services/sqlguard.py`; `5/5` bypass attempts blocked; PBKDF2-SHA256 authentication + Admin **Change Password** feature verified without mutating other accounts.
- **GenAI & Reporting**:
  - Gemini structured content-block extraction (`services/llm.py`) prevents metadata/signature/thinking leaks across all AI features.
  - Q&A Demo Mode grounded accuracy `100%` (`30/30`) and citation correctness `100%` (`30/30`) in `output/evaluation.json`.
  - Weekly executive summary structural rubric `5.0/5.0` (`~285` words deterministic; `~330–375` words with live Gemini commentary, fits on 1 PDF page).
  - Board report PDF (`ExecuAI Board Report` title, `INR` formatting, 4 pages, embedded charts, 15-KPI appendix) and 14-slide Board Deck JSON verified.
- **Spatial Glass UI & UX**:
  - Modern executive office skyline backdrop, floating pill topbar, sticky vertical icon dock, light/dark modes, responsive CSS (`1920px`, `1366px`, `768px`, `390px`, `360px`).
  - Two-phase loading indicators and duplicate-click prevention on Sign in, Ask ExecuAI, Executive Summary, Board Report, Board Deck, KPI/Anomaly/Risk/What-If explanations, Inject New Day (with immediate date refresh), Reset Dataset (with confirmation checkbox), and Model Retraining.
  - Forecast tables formatted with `INR` Lakh/Crore notation (2 decimals), 2-decimal percentages, comma-separated counts, and readable column headers (`Period`, `Forecast`, `Lower Bound`, `Upper Bound`).
  - Full `pytest` suite (`22` tests after final edits) and multi-role `AppTest` checks passed.

## Known Unverified / Not Implemented Items
- **Live-LLM Quantitative Accuracy Benchmark**: Live Gemini calls were smoke-tested in `AppTest` and report tests, but the 30-question grounded accuracy benchmark in `scripts/evaluate.py` runs deterministically in Demo Mode.
- **30-Day Early Warning**: Measured `0/9` prior flags on synthetic one-day shocks (`output/early_warning_eval.json`); not demonstrated.
- **90% Executive Time Reduction**: Not measured (requires timed human baseline study).
- **Live Browser / Physical Mobile Device Visual QA**: Verified via Streamlit `AppTest` and CSS/source inspection; headless/remote Chrome browser inspection was unavailable in this environment.
- **PPTX Export & Enterprise SSO**: Board Deck exports JSON (`output/board_decks/`); authentication uses local PBKDF2-SHA256 (`config/users.json`) and Streamlit `session_state`.
