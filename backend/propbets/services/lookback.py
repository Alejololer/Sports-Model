from __future__ import annotations

from collections import defaultdict

from sklearn.metrics import brier_score_loss

from propbets.models import PredictionLookbackSnapshot
from propbets.services.prediction_history import (
    get_finished_home_win_prediction_queryset,
    iter_eligible_finished_home_win_predictions,
)

HIGH_CONFIDENCE_DEFAULT = 0.75

BUCKETS = [
    (0.00, 0.50, "0.00-0.49"),
    (0.50, 0.60, "0.50-0.59"),
    (0.60, 0.70, "0.60-0.69"),
    (0.70, 0.75, "0.70-0.74"),
    (0.75, 0.80, "0.75-0.79"),
    (0.80, 0.90, "0.80-0.89"),
    (0.90, 1.01, "0.90-1.00"),
]


def _bucket_label(probability: float) -> str:
    for lower, upper, label in BUCKETS:
        if lower <= probability < upper or (label == "0.90-1.00" and probability <= 1.0):
            return label
    return "0.90-1.00"


def _safe_rate(wins: int, total: int) -> float:
    return wins / total if total else 0.0


def _actual_home_win(match) -> int:
    return int(match.home_goals is not None and match.away_goals is not None and match.home_goals > match.away_goals)


def evaluate_prediction_lookback(threshold: float = HIGH_CONFIDENCE_DEFAULT) -> dict:
    queryset = get_finished_home_win_prediction_queryset()

    total_predictions = queryset.count()
    eligible_rows: list[dict] = []

    for prediction, match in iter_eligible_finished_home_win_predictions(queryset):

        actual_home_win = _actual_home_win(match)
        predicted_probability = float(prediction.predicted_probability or 0.0)
        row = {
            "prediction_id": prediction.id,
            "match_id": match.id,
            "home_team": match.home_team.name,
            "away_team": match.away_team.name,
            "match_date": match.match_date.isoformat(),
            "created_at": prediction.created_at.isoformat(),
            "predicted_probability": predicted_probability,
            "actual_home_win": actual_home_win,
            "correct": bool(actual_home_win),
            "bucket": _bucket_label(predicted_probability),
            "is_high_confidence": predicted_probability >= threshold,
            "is_hit": actual_home_win == 1,
            "model_edge": float(prediction.model_edge or 0.0),
        }
        eligible_rows.append(row)

    eligible_predictions = len(eligible_rows)
    finished_predictions = total_predictions
    leakage_excluded_predictions = max(finished_predictions - eligible_predictions, 0)

    if eligible_rows:
        probabilities = [row["predicted_probability"] for row in eligible_rows]
        actuals = [row["actual_home_win"] for row in eligible_rows]
        average_predicted_probability = sum(probabilities) / eligible_predictions
        actual_win_rate = sum(actuals) / eligible_predictions
        calibration_gap = abs(average_predicted_probability - actual_win_rate)
        brier_score = float(brier_score_loss(actuals, probabilities))
    else:
        average_predicted_probability = 0.0
        actual_win_rate = 0.0
        calibration_gap = 0.0
        brier_score = 0.0

    high_confidence_rows = [row for row in eligible_rows if row["is_high_confidence"]]
    high_confidence_predictions = len(high_confidence_rows)
    high_confidence_hits = sum(1 for row in high_confidence_rows if row["is_hit"])
    high_confidence_hit_rate = _safe_rate(high_confidence_hits, high_confidence_predictions)

    bucket_map: dict[str, dict] = {
        label: {
            "bucket": label,
            "count": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "average_predicted_probability": 0.0,
            "actual_win_rate": 0.0,
            "calibration_gap": 0.0,
            "upset_rate": 0.0,
        }
        for _, _, label in BUCKETS
    }

    grouped_probabilities: dict[str, list[float]] = defaultdict(list)
    grouped_actuals: dict[str, list[int]] = defaultdict(list)
    for row in eligible_rows:
        grouped_probabilities[row["bucket"]].append(row["predicted_probability"])
        grouped_actuals[row["bucket"]].append(row["actual_home_win"])
        bucket = bucket_map[row["bucket"]]
        bucket["count"] += 1
        bucket["hits"] += int(row["is_hit"])

    for label, bucket in bucket_map.items():
        count = bucket["count"]
        hits = bucket["hits"]
        probs = grouped_probabilities[label]
        actuals = grouped_actuals[label]
        bucket["hit_rate"] = _safe_rate(hits, count)
        bucket["average_predicted_probability"] = sum(probs) / count if count else 0.0
        bucket["actual_win_rate"] = sum(actuals) / count if count else 0.0
        bucket["calibration_gap"] = abs(bucket["average_predicted_probability"] - bucket["actual_win_rate"])
        bucket["upset_rate"] = 1.0 - bucket["hit_rate"] if count else 0.0

    ordered_buckets = [bucket_map[label] for _, _, label in BUCKETS]

    sample_predictions = sorted(
        eligible_rows,
        key=lambda row: (row["predicted_probability"], row["match_date"]),
        reverse=True,
    )[:10]

    summary = {
        "threshold": threshold,
        "total_predictions": total_predictions,
        "finished_predictions": finished_predictions,
        "eligible_predictions": eligible_predictions,
        "leakage_excluded_predictions": leakage_excluded_predictions,
        "high_confidence_predictions": high_confidence_predictions,
        "high_confidence_hits": high_confidence_hits,
        "high_confidence_hit_rate": high_confidence_hit_rate,
        "average_predicted_probability": average_predicted_probability,
        "actual_win_rate": actual_win_rate,
        "calibration_gap": calibration_gap,
        "brier_score": brier_score,
        "bucket_summary": ordered_buckets,
        "sample_predictions": sample_predictions,
        "notes": "Automatically generated from stored predictions and finished matches.",
    }

    return summary


def store_prediction_lookback_snapshot(threshold: float = HIGH_CONFIDENCE_DEFAULT) -> PredictionLookbackSnapshot:
    summary = evaluate_prediction_lookback(threshold=threshold)
    snapshot = PredictionLookbackSnapshot.objects.create(
        threshold=summary["threshold"],
        total_predictions=summary["total_predictions"],
        finished_predictions=summary["finished_predictions"],
        eligible_predictions=summary["eligible_predictions"],
        leakage_excluded_predictions=summary["leakage_excluded_predictions"],
        high_confidence_predictions=summary["high_confidence_predictions"],
        high_confidence_hits=summary["high_confidence_hits"],
        high_confidence_hit_rate=summary["high_confidence_hit_rate"],
        average_predicted_probability=summary["average_predicted_probability"],
        actual_win_rate=summary["actual_win_rate"],
        calibration_gap=summary["calibration_gap"],
        brier_score=summary["brier_score"],
        bucket_summary=summary["bucket_summary"],
        sample_predictions=summary["sample_predictions"],
        notes=summary["notes"],
    )
    return snapshot


def get_latest_prediction_lookback_snapshot() -> PredictionLookbackSnapshot | None:
    return PredictionLookbackSnapshot.objects.order_by("-created_at", "-id").first()