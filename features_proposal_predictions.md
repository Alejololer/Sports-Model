# Features Proposal — Prediction Quality & New Features

Date: 2026-05-10

Objective
- Improve predictive accuracy, calibration, and interpretability of match and prop predictions while keeping the project's local-first GPU workflow.

Priority areas
1. Data Signals (High Impact)
  - Bookmaker integration: ingest multiple bookmakers and timestamped odds to compute consensus implied probabilities, measure market movement, and use live odds where available.
  - Lineup & injury ingestion: scrape official lineups and injury reports (team announcements, social feeds). Create signals: `expected_starting_xg`, `absent_key_players`, `squad_depth_index`.
  - External model ensemble: fetch expected-goals (xG) previews from public/niche providers (or compute simplified xG from historical shot data) as a secondary signal.
  - Weather & pitch conditions: scrape basic weather forecasts and pitch reports; include as features affecting scoring rates.

2. Feature Engineering & Model Improvements (High Impact)
  - Calibrated probabilities: apply Platt scaling or isotonic regression on validation folds; store calibration models and apply before presenting probabilities.
  - Ensemble stacking: add a simple stacked meta-model (logistic regression) combining XGB, simple Poisson/xG model and market-implied features.
  - Uncertainty estimates: output probability intervals (e.g., via bootstrap, Bayesian logistic regression, or conformal prediction) so frontend can show confidence bands.
  - Better time-decay features: weight recent matches more strongly using exponential decay; make decay factor configurable.

3. Labeling, Targets & Multi-task (Medium Impact)
  - Multi-target predictions: predict `win/draw/loss` multinomially, as well as expected goals (regression) and over/under markets.
  - Player prop targets: add player-level features for top markets (goals, assists, cards) to enable prop predictions.

4. Training & Evaluation (High Impact)
  - Feature importance drift detection: compute feature importances per-run and alert if top features change suddenly.
  - Continuous calibration monitoring: store calibration_gap and Brier score per run; visualize trends.
  - A/B experiment harness: support running two model versions and compare live lookback metrics for a selected period.

5. Data Infrastructure & Observability (Medium)
  - Feature store snapshots: store the feature vectors used for each prediction alongside model version and run_id.
  - Prediction provenance: include `model_hash`, `feature_snapshot_id`, and `pipeline_run_id` on each `Prediction` record.
  - Run metadata: persist per-step status (sync, sentiment, predict, lookback) and structured logs in a `PipelineRun` model.

6. Frontend UX (Quick Wins)
  - Show probability calibration and uncertainty (confidence interval) per prediction.
  - Add `Model version` and `Run ID` columns to prediction tables; allow filtering/sorting by model version.
  - Lookback visualizations: interactive calibration plot and bucketed hit rates with sample sizes per bucket.

Implementation notes & quick wins
- Quick win: add Platt scaling as a post-process calibration step using scikit-learn's `CalibratedClassifierCV` during `train_and_save` (only on validation folds) and persist calibration model.
- Quick win: persist `model_hash` (sha256 of the saved model file) in `Prediction` to improve traceability.
- Medium: add Bookmakers ingestion module (`scrapers/bookmakers.py`) that stores `Odds` with `bookmaker` field; implement simple consensus `implied_prob` aggregator.
- Longer: lineup ingestion requires creating `Player` and `Lineup` models, plus scrapers/parsers for team pages and match reports.

Suggested directory & models
- `backend/propbets/services/pipeline_orchestrator.py` — new service to encapsulate `run_analysis` logic, return structured `PipelineRun`.
- `backend/propbets/models.py` additions:
  - `PipelineRun` model (start, end, step statuses, warnings JSON)
  - add `model_hash`, `pipeline_run` FK to `Prediction`
  - `FeatureSnapshot` model referencing match and storing JSON features

Roadmap (3 milestones)
- Milestone 1 (2 weeks): Bookmaker consensus + `model_hash` persistence + Platt scaling calibration + UI display of model version.
- Milestone 2 (4-6 weeks): Lineup ingestion prototype + uncertainty intervals via bootstrap + feature store snapshots.
- Milestone 3 (8-12 weeks): Ensemble stacking, A/B experiment harness, player-prop pipelines.

Success metrics
- Decrease Brier score by X% (benchmark after Milestone 1).
- Calibration gap within ±0.03 for high-confidence bucket (≥0.75).
- Faster diagnosis: median time to root-cause a failed run under 10 minutes due to persisted `PipelineRun` logs.

Next steps
- I can scaffold `PipelineRun` + `model_hash` fields and add Platt-scaling calibration in `train_and_save` as a PR/patch now if you'd like.
