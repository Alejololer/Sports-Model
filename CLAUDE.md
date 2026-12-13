# Project: Sports Model (Sports Predictions and Betting)

## Project Objective
The main objective of this project is to develop an advanced analysis and prediction platform for physical sports, focused on evaluating match results and *prop bets* (player performance proposition bets).

**Regional Focus**: The project prioritizes the **LATAM** market, with special emphasis on **Ecuador**, which allows for easier verification of local sports information accuracy. Given this, one of the biggest challenges of the project lies in the **lack of structured public APIs or simplified scraping techniques for verified sources** in the region, meaning data extraction must be robust and ingenious.

The platform uses a modern architecture that combines:
- Extraction of statistical data and real-time news, adapting to complex regional sources.
- Machine Learning models and Large Language Models (LLMs) to analyze contexts and output assertive predictions.
- An interactive web interface to visualize predictions and processed bets.

## Project Structure

The project follows a component-based architecture to clearly separate the client, server, and AI processing:

### 1. `backend/` (API and Business Logic)
Developed in **Django** and **Django REST Framework**, orchestrating asynchronous tasks with **Celery**.
- **`core/`**: General configurations (settings, asgi, wsgi) and Celery setup.
- **`scrapers/`**: Tools to extract useful data. Includes integrations with sports APIs (`api_football.py`) and context scraping (`news_scraper.py`).
- **`predictions/`**: Models and views (API) to manage general match predictions.
- **`propbets/`**: Specific models and views (API) for odds and individual player performance analysis.
- **`ml/`**: Links to Machine Learning processing routines (`pipeline.py`).
- **`inference/`**: Dedicated scripts to query and interact with AI/LLM APIs (`llm_client.py`).

### 2. `frontend/` (User Interface)
Built with **Next.js** (App Router), **React**, and **TypeScript**.
- **`src/app/`**: Contains the routing logic and main views of the application.
- Maintained with modern tools like ESLint, Tailwind CSS, and PostCSS.

### 3. `ml-pipeline/`
Folder intended to store, train, and version Machine Learning pipelines (algorithm training, Jupyter notebooks, etc.) separated from the backend's hot execution.

### 4. Infrastructure
- **Local Environment**: Running services in the **local environment (host)** is prioritized over forcing all services through Docker. This is a key architectural decision to maintain granular control over hardware, specifically to efficiently manage the loading and unloading of GPU **VRAM** when starting and stopping AI models.
  - **Processor**: Intel Core i5-14600K
  - **RAM**: 32 GB
  - **Graphics Card (GPU)**: NVIDIA GeForce RTX 5060 Ti with ~16 GB of VRAM
- Even if `Dockerfile` or `docker-compose.yml` files exist, development, testing, and inference interact directly with the local environment.

## Operations Guide for Agents (AI)

1. **Resource Management and Inference**: It is critical to run the environment **locally** to manage VRAM allocation. Special care must be taken to offload variables and close processes that consume GPU memory when they are no longer in use.
2. **AI Pipelines**: Logical isolation between the backend and the ML training pipeline (`ml-pipeline`) must be ensured, but avoiding strict container encapsulations that limit GPU observability.
3. **Version Control and Dependencies**: 
   - Backend uses `requirements.txt`.
   - Frontend uses NPM/Yarn/PNPM (`package.json`).
   - Always review these two files when suggesting new libraries.

## Data Pipeline (as of April 2026)

### Data Sources
| Source | Purpose | Key detail |
|--------|---------|------------|
| **API-Football** (`api_football.py`) | Historical finished matches — training data only | Free plan covers seasons 2022–2024 (LEAGUE_ID=242, LigaPro Serie A). Fetches all three seasons (~726 matches). **Not used for upcoming fixtures** — free plan cannot serve 2026 live data. |
| **ESPN public API** (`ligapro_fixtures.py`) | Upcoming fixtures + recent results | No API key required. `https://site.api.espn.com/apis/site/v2/sports/soccer/ecu.1/scoreboard`. Syncs ±3 days for results + 7 days ahead for scheduling. This is the primary source for what to predict. |
| **StudioFutbol, El Universo, El Comercio** (`news_scraper.py`) | LigaPro news for sentiment analysis | Sentiment extracted via Ollama (llama3). If Ollama is offline all sentiment defaults to neutral 5.0 — predictions still work but lose the news signal. |

### Team Name Aliasing — Critical
ESPN and API-Football use different team names. `scrapers/ligapro_fixtures.py` has a `TEAM_ALIASES` dict that maps ESPN names to the canonical DB names (which come from API-Football standings). **Always update this dict when new teams are promoted** rather than letting duplicates accumulate. Key mappings:
- `"Liga de Quito"` → `"LDU de Quito"`
- `"Delfín"` → `"Delfin SC"`
- `"Técnico Universitario"` → `"Tecnico Universitario"`
- `"Macará"` → `"Macara"`
- `"Universidad Católica (Quito)"` → `"Universidad Catolica"`

### New / Promoted Teams
Teams with no historical data (e.g., Leones, Manta FC — promoted 2026) default to mid-table feature values. The model will systematically underestimate the gap between these teams and established clubs. Flag this when interpreting predictions involving them.

### Model Training vs Prediction — Separated by Design
- **Train once** (or after each matchday): `python manage.py train_model --sync --save`
  - `--sync` re-fetches all API-Football historical seasons + ESPN upcoming
  - `--save` writes model to `ml/models/logreg_ligapro.joblib` (scikit-learn logistic regression, `make_model()` in `ml/pipeline.py`)
- **Predict** (frontend "Run Analysis" button or `POST /api/run-analysis/`): loads saved model, syncs ESPN upcoming only, runs predictions. **Never retrains on click.**
- Always use `retrain=False` in `run_pipeline()` during normal operation.

### ML Features (21 total)
The model uses these feature groups — all computed only from matches played before the fixture:
- **Standings**: `league_pos`, `points`, `goal_diff` (home + away), from that year's earlier matches (`_season_table`), not the static `Team` columns
- **Form**: season win rate, `win_rate_at_home` / `win_rate_away` (role-specific), `recent_win_rate` last 5, `streak` (consecutive W/L)
- **Attack/Defence**: `avg_goals_scored` and `avg_goals_conceded` last 6 matches in role — **the main signal for team momentum beyond points**
- **H2H**: `h2h_home_win_rate`, `h2h_draw_rate`
- **Sentiment** (LLM): scraped and stored, but **not a model feature** until there is news history for past matches. Only `acclimatization_prep` from the previous 7 days adjusts the altitude difference
- **Geography**: `altitude_diff_km`
- **Market** (not a model feature; used only for edge/Kelly): `implied_prob_home` — falls back to 0.40 (2.50 decimal) when no bookmaker odds stored; **do not trust Kelly stakes until real odds are loaded**

### Known Limitations
- **No live bookmaker odds**: All edge/Kelly calculations use 0.40 implied probability fallback. The directional model calls are valid; the stake sizes are not until odds are wired in (The Odds API key in `.env` as `ODDS_API_KEY`).
- **Sentiment**: Ollama must be running with `llama3:8b`. It does not currently affect predictions (see ML Features).
- **Model quality**: as of 2026-12-13 logistic regression beats a constant home-win-rate over 2026 only marginally (not statistically established); XGBoost did worse than the constant.
- **Venv location**: `backend/venv/` — always use `venv/Scripts/python.exe` on Windows, never the system Python.
- **Frontend**: Next.js 16.2.4 + React 19 — uses App Router + `"use client"` hooks. Tailwind v4 via `@tailwindcss/postcss`.

## Key Commands

```bash
# From backend/ with venv active (Windows: venv\Scripts\activate)
python manage.py migrate
python manage.py train_model --sync --save    # full retrain with data sync
python manage.py train_model --save           # retrain on existing DB data (fast)
python manage.py test tests.test_e2e          # end-to-end test suite
python manage.py runserver                    # start API on :8000

# From frontend/
npm run dev                                   # start UI on :3000
```