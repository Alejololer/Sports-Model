from __future__ import annotations

from typing import Iterator, Tuple

from django.db.models import QuerySet

from propbets.models import Match, Prediction


def get_finished_home_win_prediction_queryset() -> QuerySet[Prediction]:
    return (
        Prediction.objects.select_related("match", "match__home_team", "match__away_team")
        .filter(
            market="Match Winner - Home",
            match__status="FINISHED",
            match__home_goals__isnull=False,
            match__away_goals__isnull=False,
        )
        .order_by("match_id", "created_at", "id")
    )


def iter_eligible_finished_home_win_predictions(
    queryset: QuerySet[Prediction] | None = None,
) -> Iterator[Tuple[Prediction, Match]]:
    source_queryset = queryset if queryset is not None else get_finished_home_win_prediction_queryset()

    for prediction in source_queryset:
        match = prediction.match
        if prediction.created_at >= match.match_date:
            continue
        yield prediction, match