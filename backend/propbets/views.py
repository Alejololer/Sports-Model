import traceback
from rest_framework import viewsets
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .models import Match, Prediction
from .serializers import MatchSerializer, PredictionSerializer, PredictionLookbackSnapshotSerializer


def _latest_lookback_payload():
    from propbets.services.lookback import get_latest_prediction_lookback_snapshot

    latest_snapshot = get_latest_prediction_lookback_snapshot()
    if not latest_snapshot:
        return None
    return PredictionLookbackSnapshotSerializer(latest_snapshot).data


class MatchViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Match.objects.all().order_by('-match_date')
    serializer_class = MatchSerializer


class PredictionViewSet(viewsets.ReadOnlyModelViewSet):
    queryset = Prediction.objects.select_related(
        'match', 'match__home_team', 'match__away_team'
    ).order_by('-model_edge')
    serializer_class = PredictionSerializer


@api_view(['GET'])
def lookback_status(request):
    return Response({
        "lookback": _latest_lookback_payload(),
    })


@api_view(['POST'])
def run_analysis(request):
    """
    End-to-end pipeline: sync data → train model → generate predictions.
    Returns predictions for upcoming national (LigaPro) matches only.
    Runs synchronously so the frontend gets immediate results.
    """
    from scrapers.api_football import APIFootballClient
    from scrapers.news_scraper import scrape_all_sources
    from inference.llm_client import get_ollama_completion, parse_sentiment_scores
    from ml.pipeline import run_pipeline
    from .tasks import _find_team_in_text

    logs = []

    # Step 1 — Sync current season results + upcoming fixtures from ESPN
    try:
        from scrapers.ligapro_fixtures import sync_season, sync_from_espn
        from django.utils import timezone as tz
        r1 = sync_season(tz.now().year)
        r2 = sync_from_espn(days_back=2, days_ahead=7)
        finished_count = Match.objects.filter(status="FINISHED").count()
        scheduled_count = Match.objects.filter(status="SCHEDULED").count()
        logs.append(
            f"ESPN sync — {r1['new_finished']} new results, {r1['results_updated']} updated, "
            f"{r2['new_scheduled']} new upcoming | DB: {finished_count} finished, {scheduled_count} upcoming"
        )
    except Exception as e:
        logs.append(f"ESPN sync warning: {e}")

    # Step 2 — Scrape news and extract sentiment (best-effort, skip if LLM unavailable)
    try:
        news = scrape_all_sources(max_per_source=5)
        processed_sentiment = 0
        for article in news[:15]:
            title = article.get("title", "")
            team = _find_team_in_text(title)
            if not team:
                continue
            prompt = (
                "Analyze the following Spanish football news headline. "
                "Return exactly four comma-separated numbers (0-10) in this order: "
                "injury_severity, team_morale, travel_fatigue, acclimatization_prep. "
                "acclimatization_prep is 0 unless the headline explicitly mentions the team "
                "training at altitude or doing a pre-match altitude camp this week. "
                "Only return the four numbers."
            )
            # Use llama3:8b since the machine doesn't have the bare 'llama3' tag installed
            raw = get_ollama_completion(prompt=prompt, text=title, model="llama3:8b", keep_alive=0)
            scores = parse_sentiment_scores(raw)
            from .models import SentimentScore
            SentimentScore.objects.create(
                team=team,
                injury_severity=scores["injury_severity"],
                team_morale=scores["team_morale"],
                travel_fatigue=scores["travel_fatigue"],
                acclimatization_prep=scores["acclimatization_prep"],
                source="news_scraper",
                raw_text_snippet=title[:500],
            )
            processed_sentiment += 1
        logs.append(f"Sentiment: {processed_sentiment} scores saved from {len(news)} articles")
    except Exception as e:
        logs.append(f"Sentiment skipped: {e}")

    # Step 3 — Predict with saved model (no retraining — run train_model mgmt command to retrain)
    try:
        from ml.pipeline import MODEL_PATH
        import os
        if not os.path.exists(MODEL_PATH):
            logs.append("No trained model found. Run: python manage.py train_model --sync --save")
        else:
            predictions_data = run_pipeline(retrain=False)
            saved = 0
            for result in predictions_data:
                match = result['match']
                edge = result['model_edge']
                Prediction.objects.update_or_create(
                    match=match,
                    market="Match Winner - Home",
                    defaults={
                        "predicted_probability": result['predicted_probability'],
                        "bookmaker_odds": result['bookmaker_odds'],
                        "model_edge": edge,
                        "kelly_criterion_stake": result['kelly_criterion_stake'],
                        "confidence_score": result['predicted_probability'],
                    }
                )
                saved += 1
            logs.append(f"Predictions: {len(predictions_data)} fixtures evaluated, {saved} saved")
    except Exception as e:
        logs.append(f"Prediction error: {e}")
        logs.append(traceback.format_exc())

    lookback_payload = None
    try:
        from propbets.services.lookback import store_prediction_lookback_snapshot

        lookback_snapshot = store_prediction_lookback_snapshot(threshold=0.75)
        lookback_payload = PredictionLookbackSnapshotSerializer(lookback_snapshot).data
        logs.append(
            "Lookback: "
            f"{lookback_snapshot.eligible_predictions} eligible, "
            f"{lookback_snapshot.high_confidence_predictions} high-confidence, "
            f"hit rate={lookback_snapshot.high_confidence_hit_rate:.1%}, "
            f"calibration gap={lookback_snapshot.calibration_gap:.3f}"
        )
    except Exception as e:
        logs.append(f"Lookback error: {e}")
        logs.append(traceback.format_exc())

    # Return all current predictions for upcoming national matches
    predictions_qs = Prediction.objects.select_related(
        'match', 'match__home_team', 'match__away_team'
    ).filter(
        match__status="SCHEDULED",
        match__competition__icontains="LigaPro",
    ).order_by('-model_edge')

    serializer = PredictionSerializer(predictions_qs, many=True)

    return Response({
        "status": "complete",
        "logs": logs,
        "predictions": serializer.data,
        "lookback": lookback_payload,
        "training_matches": Match.objects.filter(status="FINISHED").count(),
        "upcoming_matches": Match.objects.filter(status="SCHEDULED").count(),
    })


@api_view(['POST'])
def train_model_view(request):
    """
    Full monthly retrain: sync API-Football historical seasons + ESPN upcoming,
    train XGBoost on all LigaPro data, save model to disk.
    """
    logs = []

    # Step 1 — Sync API-Football historical seasons (2022-2024)
    try:
        from scrapers.api_football import APIFootballClient
        client = APIFootballClient()
        client.run_full_sync()
        finished = Match.objects.filter(status="FINISHED", home_goals__isnull=False).count()
        logs.append(f"API-Football historical sync complete — {finished} finished matches in DB")
    except Exception as e:
        logs.append(f"API-Football sync warning: {e}")

    # Step 2 — Sync current season + upcoming from ESPN
    try:
        from scrapers.ligapro_fixtures import sync_season, sync_from_espn
        from django.utils import timezone as tz
        r1 = sync_season(tz.now().year)
        r2 = sync_from_espn(days_back=2, days_ahead=7)
        logs.append(
            f"ESPN sync — {r1['new_finished']} new results, {r1['results_updated']} updated, "
            f"{r2['new_scheduled']} new upcoming"
        )
    except Exception as e:
        logs.append(f"ESPN sync warning: {e}")

    finished_count = Match.objects.filter(status="FINISHED", home_goals__isnull=False).count()
    if finished_count < 10:
        logs.append(f"Not enough data: only {finished_count} finished matches (need ≥10).")
        return Response({"status": "error", "logs": logs, "trained_on": 0})

    trained_on = 0
    try:
        from ml.features import build_training_matrix, FEATURE_COLS
        from ml.pipeline import MODEL_PATH
        import pandas as pd
        import xgboost as xgb
        import os

        df = build_training_matrix()
        trained_on = len(df)
        X = df[FEATURE_COLS]
        y = df['target']
        sample_weight = df['sample_weight'] if 'sample_weight' in df.columns else None
        logs.append(
            f"Feature matrix: {trained_on} rows, {len(FEATURE_COLS)} features — "
            f"{y.mean():.1%} home wins"
        )

        if trained_on >= 200:
            from ml.pipeline import WalkForwardValidator
            validator = WalkForwardValidator(n_splits=5, initial_train_size=100)
            try:
                results = validator.validate(X, y, sample_weight=sample_weight)
                for _, row in results.iterrows():
                    logs.append(
                        f"  Split {int(row['split'])}: "
                        f"acc={row['accuracy']:.3f}, brier={row['brier_score']:.3f}, "
                        f"train={int(row['train_size'])}"
                    )
            except ValueError as ve:
                logs.append(f"Walk-forward skipped: {ve}")
        else:
            logs.append(f"Walk-forward skipped — need 200+ rows (have {trained_on})")

        model = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            random_state=42,
        )
        model.fit(X, y, sample_weight=sample_weight)
        logs.append(f"XGBoost trained on {trained_on} matches")

        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        model.save_model(MODEL_PATH)
        logs.append(f"Model saved → {MODEL_PATH}")

        importances = sorted(
            zip(FEATURE_COLS, model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )
        top = ", ".join(f"{f}={v:.3f}" for f, v in importances[:5])
        logs.append(f"Top features: {top}")

    except Exception as e:
        logs.append(f"Training error: {e}")
        logs.append(traceback.format_exc())
        return Response({"status": "error", "logs": logs, "trained_on": trained_on})

    return Response({
        "status": "complete",
        "logs": logs,
        "trained_on": trained_on,
        "training_matches": Match.objects.filter(status="FINISHED").count(),
        "upcoming_matches": Match.objects.filter(status="SCHEDULED").count(),
    })


@api_view(['GET'])
def pipeline_status(request):
    """Quick health check: returns DB counts and latest predictions."""
    predictions_qs = Prediction.objects.select_related(
        'match', 'match__home_team', 'match__away_team'
    ).filter(
        match__status="SCHEDULED",
    ).order_by('-model_edge')

    serializer = PredictionSerializer(predictions_qs, many=True)
    return Response({
        "training_matches": Match.objects.filter(status="FINISHED").count(),
        "upcoming_matches": Match.objects.filter(status="SCHEDULED").count(),
        "predictions": serializer.data,
        "lookback": _latest_lookback_payload(),
    })
