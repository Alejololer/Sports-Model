from datetime import timedelta

import pandas as pd
from django.db.models import F, Q
from collections import defaultdict
from propbets.models import Match, SentimentScore, Odds
from propbets.services.prediction_history import iter_eligible_finished_home_win_predictions

FEATURE_COLS = [
    # Standings strength
    'home_league_pos', 'away_league_pos',
    'home_points', 'away_points',
    'home_goal_diff', 'away_goal_diff',
    # Form signals
    'home_form', 'away_form',
    'home_win_rate_at_home', 'away_win_rate_away',
    'home_recent_win_rate', 'away_recent_win_rate',
    'home_streak', 'away_streak',
    # Attack / defence strength from historical goals
    'home_avg_goals_scored', 'away_avg_goals_scored',
    'home_avg_goals_conceded', 'away_avg_goals_conceded',
    # Head-to-head history
    'h2h_home_win_rate', 'h2h_draw_rate',
    # Sentiment is stored but deliberately not a feature: there is almost no news
    # history, so it only encoded team identity. Re-add once it covers past matches.
    # Geography — altitude difference in km (positive = away team travels to higher ground)
    'altitude_diff_km',
    # implied_prob_home is in each row for edge/Kelly but is not a feature: without odds
    # history it is constant in training, and a few real values would look extreme.
]

# Home-ground elevation in metres for each LigaPro club.
# Default is 1500m (rough Ecuador midpoint) for promoted/unknown teams.
_TEAM_ELEVATION_M: dict[str, int] = {
    # Quito highlands
    "LDU de Quito":          2812,
    "Universidad Catolica":  2812,
    "Aucas":                 2850,
    "El Nacional":           2812,
    "Deportivo Quito":       2812,
    # Sangolquí valley (east of Quito)
    "Independiente del Valle": 2500,
    # Ambato
    "Macara":                2577,
    "Tecnico Universitario": 2577,
    "Mushuc Runa SC":        2577,
    # Cuenca
    "Deportivo Cuenca":      2550,
    # Loja
    "Deportivo Loja":        2060,
    "Libertad":              2060,
    # Guayaquil / coast (sea level)
    "Barcelona SC":          5,
    "Emelec":                5,
    "Orense SC":             5,
    "Leones":                5,
    "CS Norteamerica":       5,
    # Manta / coast
    "Delfin SC":             6,
    "Manta F.C.":            6,
    "Guayaquil City FC":     5,
}
_DEFAULT_ELEVATION_M = 1500


_LIGAPRO_AVG_GOALS = 1.25  # conservative LigaPro Serie A average goals per team per game
_HIGH_CONFIDENCE_FEEDBACK_THRESHOLD = 0.75
_MAX_FEEDBACK_WEIGHT = 2.5


def _season_table(match_date):
    """
    Standings per team_id using only matches of that year played before match_date.
    ponytail: one cumulative table; ignores LigaPro phase splits and point penalties.
    """
    played = Match.objects.filter(
        status="FINISHED", home_goals__isnull=False, away_goals__isnull=False,
        match_date__year=match_date.year, match_date__lt=match_date,
    ).values_list('home_team_id', 'away_team_id', 'home_goals', 'away_goals')
    table = defaultdict(lambda: {'points': 0, 'gd': 0, 'gf': 0, 'wins': 0, 'played': 0})
    for home_id, away_id, hg, ag in played:
        for team_id, gf, ga in ((home_id, hg, ag), (away_id, ag, hg)):
            t = table[team_id]
            t['played'] += 1
            t['gf'] += gf
            t['gd'] += gf - ga
            t['wins'] += gf > ga
            t['points'] += 3 if gf > ga else int(gf == ga)
    order = sorted(table, key=lambda i: (table[i]['points'], table[i]['gd'], table[i]['gf']), reverse=True)
    for pos, team_id in enumerate(order, 1):
        table[team_id]['pos'] = pos
    return table


def _standing(table, team):
    t = table.get(team.id)
    if not t:  # no matches yet this season: mid-table
        return {'pos': 8, 'points': 0, 'gd': 0, 'form': 0.4}
    return {'pos': t['pos'], 'points': t['points'], 'gd': t['gd'], 'form': t['wins'] / t['played']}


def _recent_win_rate(team, role, before_date, n=5):
    if role == 'home':
        qs = Match.objects.filter(
            home_team=team, status="FINISHED", match_date__lt=before_date
        ).order_by('-match_date')[:n]
        wins = sum(1 for m in qs if m.home_goals is not None and m.home_goals > m.away_goals)
    else:
        qs = Match.objects.filter(
            away_team=team, status="FINISHED", match_date__lt=before_date
        ).order_by('-match_date')[:n]
        wins = sum(1 for m in qs if m.away_goals is not None and m.away_goals > m.home_goals)
    count = qs.count()
    return wins / count if count > 0 else 0.4


def _role_win_rate(team, role, before_date, n=8):
    """Win rate specifically as home team (or away team), last n role-specific matches."""
    if role == 'home':
        qs = Match.objects.filter(
            home_team=team, status="FINISHED", match_date__lt=before_date,
            home_goals__isnull=False,
        ).order_by('-match_date')[:n]
        wins = sum(1 for m in qs if m.home_goals > m.away_goals)
    else:
        qs = Match.objects.filter(
            away_team=team, status="FINISHED", match_date__lt=before_date,
            away_goals__isnull=False,
        ).order_by('-match_date')[:n]
        wins = sum(1 for m in qs if m.away_goals > m.home_goals)
    count = qs.count()
    return wins / count if count > 0 else 0.35


def _avg_goals(team, role, before_date, n=6, scored=True):
    """Average goals scored or conceded in last n role-specific matches."""
    if role == 'home':
        qs = list(Match.objects.filter(
            home_team=team, status="FINISHED", match_date__lt=before_date,
            home_goals__isnull=False,
        ).order_by('-match_date')[:n])
        goals = [m.home_goals if scored else m.away_goals for m in qs]
    else:
        qs = list(Match.objects.filter(
            away_team=team, status="FINISHED", match_date__lt=before_date,
            away_goals__isnull=False,
        ).order_by('-match_date')[:n])
        goals = [m.away_goals if scored else m.home_goals for m in qs]
    return sum(goals) / len(goals) if goals else _LIGAPRO_AVG_GOALS


def _win_streak(team, before_date, n=5):
    """
    Returns current winning/losing streak.
    Positive = consecutive wins, negative = consecutive losses, 0 = draw/mixed.
    """
    qs = list(
        Match.objects.filter(
            Q(home_team=team) | Q(away_team=team),
            status="FINISHED", match_date__lt=before_date,
            home_goals__isnull=False,
        ).order_by('-match_date')[:n]
    )
    streak = 0
    for m in qs:
        if m.home_team_id == team.id:
            won = m.home_goals > m.away_goals
            lost = m.home_goals < m.away_goals
        else:
            won = m.away_goals > m.home_goals
            lost = m.away_goals < m.home_goals

        if streak == 0:
            streak = 1 if won else (-1 if lost else 0)
        elif streak > 0 and won:
            streak += 1
        elif streak < 0 and lost:
            streak -= 1
        else:
            break
    return streak


def _h2h_stats(home_team, away_team, before_date=None):
    qs = Match.objects.filter(
        home_team=home_team, away_team=away_team, status="FINISHED"
    )
    if before_date:
        qs = qs.filter(match_date__lt=before_date)
    total = qs.count()
    if total == 0:
        return 0.4, 0.25
    home_wins = qs.filter(home_goals__gt=F('away_goals')).count()
    draws = qs.filter(home_goals=F('away_goals')).count()
    return home_wins / total, draws / total


def _acclimatization(team, match_date):
    """Altitude camp reported in the week before the match (0 if none)."""
    s = SentimentScore.objects.filter(
        team=team, date_recorded__lt=match_date,
        date_recorded__gte=match_date - timedelta(days=7),
    ).order_by('-date_recorded').first()
    return s.acclimatization_prep if s else 0.0


def _implied_prob(match):
    odds = Odds.objects.filter(match=match, market='h2h').order_by('-timestamp').first()
    if odds and odds.home_win and odds.home_win > 1.0:
        return 1.0 / odds.home_win
    return 0.40


def _prediction_feedback_weight(predicted_probability, actual_home_win, threshold=_HIGH_CONFIDENCE_FEEDBACK_THRESHOLD):
    confidence_strength = max(0.0, min(1.0, (float(predicted_probability) - 0.5) * 2.0))
    threshold_bonus = 0.75 if float(predicted_probability) >= threshold else 0.0
    correctness_bonus = 0.25 if actual_home_win else 0.0
    weight = 1.0 + confidence_strength + threshold_bonus + correctness_bonus
    return min(weight, _MAX_FEEDBACK_WEIGHT)


def _prediction_feedback_weights(threshold=_HIGH_CONFIDENCE_FEEDBACK_THRESHOLD):
    grouped_weights = defaultdict(list)
    for prediction, match in iter_eligible_finished_home_win_predictions():

        predicted_probability = float(prediction.predicted_probability or 0.0)
        actual_home_win = int(match.home_goals > match.away_goals)
        grouped_weights[match.id].append(
            _prediction_feedback_weight(
                predicted_probability=predicted_probability,
                actual_home_win=actual_home_win,
                threshold=threshold,
            )
        )

    return {
        match_id: sum(weights) / len(weights)
        for match_id, weights in grouped_weights.items()
        if weights
    }


def _build_row(match, include_target=True):
    home = match.home_team
    away = match.away_team
    when = match.match_date

    h2h_home_wr, h2h_draw_r = _h2h_stats(home, away, when)
    table = _season_table(when)
    home_st, away_st = _standing(table, home), _standing(table, away)
    away_accl = _acclimatization(away, when)

    home_elev = _TEAM_ELEVATION_M.get(home.name, _DEFAULT_ELEVATION_M)
    away_elev = _TEAM_ELEVATION_M.get(away.name, _DEFAULT_ELEVATION_M)
    # Dampen the altitude penalty when the away team has been training at altitude.
    # acclimatization_prep 10/10 = fully prepared → diff collapses to 0.
    altitude_diff = (home_elev - away_elev) / 1000
    if altitude_diff > 0:
        altitude_diff *= max(0.0, 1.0 - away_accl / 10.0)

    row = {
        # Standings
        'home_league_pos': home_st['pos'],
        'away_league_pos': away_st['pos'],
        'home_points': home_st['points'],
        'away_points': away_st['points'],
        'home_goal_diff': home_st['gd'],
        'away_goal_diff': away_st['gd'],
        # Form
        'home_form': home_st['form'],
        'away_form': away_st['form'],
        'home_win_rate_at_home': _role_win_rate(home, 'home', when),
        'away_win_rate_away': _role_win_rate(away, 'away', when),
        'home_recent_win_rate': _recent_win_rate(home, 'home', when),
        'away_recent_win_rate': _recent_win_rate(away, 'away', when),
        'home_streak': _win_streak(home, when),
        'away_streak': _win_streak(away, when),
        # Attack / defence
        'home_avg_goals_scored': _avg_goals(home, 'home', when, scored=True),
        'away_avg_goals_scored': _avg_goals(away, 'away', when, scored=True),
        'home_avg_goals_conceded': _avg_goals(home, 'home', when, scored=False),
        'away_avg_goals_conceded': _avg_goals(away, 'away', when, scored=False),
        # H2H
        'h2h_home_win_rate': h2h_home_wr,
        'h2h_draw_rate': h2h_draw_r,
        # Geography — dampened by away team's acclimatization prep
        'altitude_diff_km': altitude_diff,
        # Market
        'implied_prob_home': _implied_prob(match),
        'match_id': match.id,
    }

    if include_target:
        row['target'] = 1 if (match.home_goals is not None and match.home_goals > match.away_goals) else 0

    return row


def build_training_matrix():
    """
    Build a DataFrame of all finished matches with features + binary target.
    Ordered chronologically to preserve walk-forward validity.
    """
    matches = (
        Match.objects
        .filter(status="FINISHED", home_goals__isnull=False)
        .select_related('home_team', 'away_team')
        .order_by('match_date')
    )
    rows = [_build_row(m, include_target=True) for m in matches]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    feedback_weights = _prediction_feedback_weights()
    df['sample_weight'] = df['match_id'].map(feedback_weights).fillna(1.0).astype(float)
    return df


def build_prediction_rows():
    """
    Build feature rows for upcoming (SCHEDULED) fixtures. No target column.
    Returns list of (match, feature_dict).
    """
    matches = (
        Match.objects
        .filter(status="SCHEDULED")
        .select_related('home_team', 'away_team')
        .order_by('match_date')
    )
    result = []
    for m in matches:
        row = _build_row(m, include_target=False)
        result.append((m, row))
    return result
