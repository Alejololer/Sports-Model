# Sports Model - Elegance & Maintainability Improvements

Date: 2026-05-10

This document proposes concrete features that make the codebase cleaner, easier to evolve, and safer in production without changing your local-first + GPU-aware workflow.

## 1) Service Layer for Pipeline Orchestration (High Impact)

Current state:
- Main orchestration logic for analysis/training is concentrated in API views.

Recommendation:
- Add an application service module that encapsulates use-cases:
  - `run_analysis_pipeline()`
  - `run_training_pipeline()`
  - `run_lookback_snapshot()`
- Keep views thin: request validation + response formatting only.

Why it improves elegance:
- Better separation of concerns.
- Easier unit testing of business flow without HTTP context.
- Lower risk when adding new data sources or pipeline steps.

Suggested location:
- `backend/propbets/services/pipeline_orchestrator.py`

## 2) Typed Contracts for API Payloads (High Impact)

Current state:
- Frontend and backend share implicit response shapes.

Recommendation:
- Introduce explicit response schema contracts and shared typing discipline:
  - Backend: dedicated serializer/DTO classes for `status`, `run-analysis`, `train-model` responses.
  - Frontend: mirror with strict TypeScript interfaces grouped by endpoint.

Why it improves elegance:
- Prevents silent breakages.
- Makes refactors discoverable by static checks.

## 3) Idempotent and Observable Pipeline Steps (High Impact)

Current state:
- Pipeline runs are synchronous and logged as strings.

Recommendation:
- Add a `PipelineRun` model to persist each run with:
  - start/end timestamps
  - step statuses (`sync`, `sentiment`, `predict`, `lookback`)
  - warnings/errors JSON
  - counters (new fixtures, predictions saved, lookback metrics)
- Return `run_id` in API responses.

Why it improves elegance:
- Clear historical trace.
- Easier debugging than reading ad-hoc logs.
- Supports future async execution without redesign.

## 4) Domain Guardrails for LigaPro-Only Logic (High Impact)

Current state:
- Competition filtering appears in multiple places.

Recommendation:
- Introduce centralized domain predicates:
  - `is_target_competition(match)`
  - `is_eligible_for_prediction(match)`
  - `is_eligible_for_lookback(prediction)`
- Use in views, pipeline, and tests.

Why it improves elegance:
- Removes duplicated business rules.
- Reduces drift between prediction and reporting behavior.

## 5) Configuration Consolidation (Quick Win)

Current state:
- Magic values are scattered (`days_back`, thresholds, caps, model alias).

Recommendation:
- Add a single typed settings module:
  - lookback threshold
  - ESPN sync windows
  - max sentiment articles
  - LLM model tag fallback list
  - minimum training sample constraints

Why it improves elegance:
- One place to reason about behavior.
- Cleaner experimentation and safer tuning.

## 6) Data Quality Layer for Team Aliases (High Impact)

Current state:
- Alias handling is critical and manual.

Recommendation:
- Add alias governance features:
  - management command: `audit_team_aliases`
  - report unknown ESPN team names
  - suggest likely canonical matches (string similarity)
  - fail-safe metric in `/api/status/` for unresolved teams

Why it improves elegance:
- Prevents duplicate team records and hidden model drift.
- Makes promotions/new season updates operationally safe.

## 7) Prediction Provenance & Versioning (High Impact)

Current state:
- Predictions are stored, but model/data provenance can be richer.

Recommendation:
- Save metadata for each prediction:
  - model file hash/version
  - feature set version
  - run id
  - input data snapshot timestamp
- Expose in admin and selected API endpoints.

Why it improves elegance:
- Enables auditability and trustworthy retrospective analysis.
- Makes lookback interpretations much stronger.

## 8) Lightweight Feature Store Cache (Medium Impact)

Current state:
- Features are recomputed per run from operational DB context.

Recommendation:
- Add optional cached feature snapshots for upcoming fixtures:
  - keyed by match id + computation timestamp
  - invalidated on match updates/new sentiment/odds updates

Why it improves elegance:
- Faster runs.
- Deterministic comparisons across experiments.

## 9) Frontend: Domain-Driven UI Sections (Quick Win)

Current state:
- Main page handles multiple responsibilities.

Recommendation:
- Split into components by domain:
  - `PipelineControls`
  - `PredictionTable`
  - `LookbackPanel`
  - `DataHealthPanel`
- Add view-model hooks to centralize fetch/retry/loading behavior.

Why it improves elegance:
- Smaller components with clearer intent.
- Easier styling and iteration without logic regressions.

## 10) Structured Error Taxonomy (Medium Impact)

Current state:
- Mixed exception handling with generic messages.

Recommendation:
- Define custom exceptions by boundary:
  - `DataSyncError`, `SentimentProviderError`, `ModelNotAvailableError`, `LookbackComputationError`
- Map these to consistent API error codes/messages.

Why it improves elegance:
- Better UX and operability.
- More actionable errors for both frontend and logs.

## 11) Test Architecture Upgrade (High Impact)

Current state:
- Good E2E coverage exists, but layering can be expanded.

Recommendation:
- Add 3 explicit test layers:
  - Unit tests for services and domain predicates
  - Contract tests for API response schemas
  - E2E smoke tests for full run paths
- Add fixtures/factories for teams, matches, predictions, snapshots.

Why it improves elegance:
- Faster feedback loops.
- Confidence to refactor views and pipeline orchestration safely.

## 12) Developer Experience Command Surface (Quick Win)

Current state:
- Key operations are known but spread across docs.

Recommendation:
- Add a single task runner script or Make-like interface (cross-platform Python CLI) for:
  - `sync`
  - `analyze`
  - `train`
  - `lookback`
  - `test`
  - `status`
- Keep local-host execution as default to preserve VRAM control.

Why it improves elegance:
- Reduces cognitive load.
- Standardizes team workflows and onboarding.

---

## Suggested Implementation Order (30-60 Day Plan)

1. Service layer extraction + typed contracts.
2. Centralized config + domain guardrails.
3. PipelineRun observability model + structured errors.
4. Alias audit command + provenance metadata.
5. Frontend component split + test layering upgrade.

## Success Metrics

- Fewer lines in API view orchestration (target: reduce by 40-60%).
- Higher unit-test ratio vs E2E-only tests.
- Time-to-diagnose failed run reduced via persisted step logs.
- Zero unresolved team alias incidents during season updates.
