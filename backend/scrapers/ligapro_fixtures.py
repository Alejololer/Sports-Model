"""
Scrapes upcoming and recent LigaPro Serie A fixtures from the ESPN public API.
No API key required. Returns structured fixture data and syncs to DB.

ESPN endpoint: https://site.api.espn.com/apis/site/v2/sports/soccer/ecu.1/scoreboard
"""
import requests
from datetime import datetime, timezone as dt_timezone
from django.utils import timezone
from propbets.models import Team, Match


ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/ecu.1/scoreboard"
ESPN_SCHEDULE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/ecu.1/scoreboard?limit=50&dates={date}"

# Name aliases to match what ESPN uses vs what may already exist in DB
TEAM_ALIASES = {
    # LDU Quito variations
    "Liga de Quito": "LDU de Quito",
    "LDU Quito": "LDU de Quito",
    "Liga Deportiva Universitaria": "LDU de Quito",
    # Delfín
    "Delfín": "Delfin SC",
    "Delfin": "Delfin SC",
    # Técnico Universitario
    "Técnico Universitario": "Tecnico Universitario",
    # Universidad Católica
    "Universidad Católica (Quito)": "Universidad Catolica",
    "Universidad Católica": "Universidad Catolica",
    # Macará
    "Macará": "Macara",
    # Mushuc Runa
    "Mushuc Runa": "Mushuc Runa SC",
    # Orense
    "Orense": "Orense SC",
    # Cumbayá
    "Cumbaya FC": "Cumbayá",
    "Cumbaya": "Cumbayá",
    # Aucas
    "SD Aucas": "Aucas",
    # Libertad (Ecuador) — Ecuador-specific to avoid confusion
    "Libertad (Ecuador)": "Libertad",
    # Guayaquil City
    "Guayaquil City FC": "Guayaquil City FC",
}


def _normalize_team_name(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def _get_or_create_team(name: str) -> Team:
    normalized = _normalize_team_name(name)
    team = Team.objects.filter(name__iexact=normalized).first()
    if not team:
        team = Team.objects.filter(name__icontains=normalized.split()[0]).first()
    if not team:
        team = Team.objects.create(name=normalized, country="Ecuador", league="LigaPro")
        print(f"  Created new team: {normalized}")
    return team


def fetch_scoreboard(date_str: str = None) -> list:
    """
    Fetch ESPN scoreboard for LigaPro.
    date_str: YYYYMMDD, YYYYMM, or None for today+upcoming.
    Returns raw list of event dicts.
    """
    if date_str:
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/ecu.1/scoreboard?dates={date_str}&limit=200"
    else:
        url = ESPN_SCOREBOARD_URL

    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        data = r.json()
        return data.get("events", [])
    except Exception as e:
        print(f"ESPN API error: {e}")
        return []


def sync_season(year: int = 2026) -> dict:
    """
    Sync the full current-season results from ESPN, one month (YYYYMM) per request.
    This populates historical results for newly promoted teams (e.g., Leones, Manta FC)
    who have no data in the API-Football training set.
    """
    # ESPN rejects YYYYMMDD-YYYYMMDD ranges (HTTP 400); whole months work.
    now = datetime.now(dt_timezone.utc)
    last_month = 12 if year < now.year else now.month
    events = [e for m in range(1, last_month + 1) for e in fetch_scoreboard(f"{year}{m:02d}")]
    print(f"ESPN season {year}: {len(events)} events fetched")

    synced_finished = 0
    synced_scheduled = 0
    updated_results = 0

    seen = set()
    for event in events:
        if event["id"] in seen:
            continue
        seen.add(event["id"])

        fixture = parse_event(event)
        if not fixture:
            continue

        home_team = _get_or_create_team(fixture["home_name"])
        away_team = _get_or_create_team(fixture["away_name"])

        match_date = fixture["match_date"]
        from django.utils import timezone
        if timezone.is_naive(match_date):
            match_date = timezone.make_aware(match_date)

        espn_int_id = -(int(fixture["espn_id"]) % 2_000_000_000)

        match, created = Match.objects.get_or_create(
            api_football_id=espn_int_id,
            defaults={
                "home_team": home_team,
                "away_team": away_team,
                "match_date": match_date,
                "competition": fixture["competition"],
                "status": fixture["status"],
                "home_goals": fixture["home_goals"],
                "away_goals": fixture["away_goals"],
            }
        )

        if not created and match.match_date != match_date:  # rescheduled fixture
            match.match_date = match_date
            match.save(update_fields=["match_date"])

        if not created and fixture["status"] == "FINISHED" and fixture["home_goals"] is not None:
            if match.status != "FINISHED":
                match.status = "FINISHED"
                match.home_goals = fixture["home_goals"]
                match.away_goals = fixture["away_goals"]
                match.save()
                updated_results += 1

        if created:
            if fixture["status"] == "FINISHED":
                synced_finished += 1
            else:
                synced_scheduled += 1

    return {
        "total_fetched": len(events),
        "new_finished": synced_finished,
        "new_scheduled": synced_scheduled,
        "results_updated": updated_results,
    }


def parse_event(event: dict) -> dict | None:
    """Parse a single ESPN event into a normalized fixture dict."""
    try:
        competition = event["competitions"][0]
        competitors = competition["competitors"]

        home = next((c for c in competitors if c["homeAway"] == "home"), None)
        away = next((c for c in competitors if c["homeAway"] == "away"), None)
        if not home or not away:
            return None

        status_type = event["status"]["type"]["name"]
        start_time_raw = event["date"]  # ISO 8601 UTC

        start_dt = datetime.fromisoformat(start_time_raw.replace("Z", "+00:00"))

        _finished_statuses = {"STATUS_FINAL", "STATUS_FULL_TIME", "STATUS_FT"}
        is_finished = status_type in _finished_statuses

        home_score = int(home.get("score", 0)) if is_finished else None
        away_score = int(away.get("score", 0)) if is_finished else None

        return {
            "espn_id": event["id"],
            "home_name": home["team"]["displayName"],
            "away_name": away["team"]["displayName"],
            "match_date": start_dt,
            "status": "FINISHED" if is_finished else "SCHEDULED",
            "home_goals": home_score,
            "away_goals": away_score,
            "competition": "LigaPro Serie A",
        }
    except (KeyError, IndexError, ValueError) as e:
        print(f"  Parse error for event {event.get('id', '?')}: {e}")
        return None


def sync_from_espn(days_back: int = 3, days_ahead: int = 7) -> dict:
    """
    Fetch and sync fixtures from ESPN covering recent results + upcoming matches.
    Returns summary dict.
    """
    from datetime import timedelta

    today = datetime.now(dt_timezone.utc)
    dates_to_fetch = [
        (today + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in range(-days_back, days_ahead + 1)
    ]

    all_events = []
    for date_str in dates_to_fetch:
        events = fetch_scoreboard(date_str)
        all_events.extend(events)

    # Deduplicate by ESPN id
    seen = set()
    unique_events = []
    for e in all_events:
        if e["id"] not in seen:
            seen.add(e["id"])
            unique_events.append(e)

    print(f"ESPN returned {len(unique_events)} unique fixtures")

    synced_finished = 0
    synced_scheduled = 0
    updated_results = 0

    for event in unique_events:
        fixture = parse_event(event)
        if not fixture:
            continue

        home_team = _get_or_create_team(fixture["home_name"])
        away_team = _get_or_create_team(fixture["away_name"])

        match_date = fixture["match_date"]
        from django.utils import timezone
        if timezone.is_naive(match_date):
            match_date = timezone.make_aware(match_date)

        # Try to find existing match by ESPN id stored in api_football_id field
        # ESPN IDs are strings; store as negative int to avoid collisions with API-Football
        espn_int_id = -(int(fixture["espn_id"]) % 2_000_000_000)

        match, created = Match.objects.get_or_create(
            api_football_id=espn_int_id,
            defaults={
                "home_team": home_team,
                "away_team": away_team,
                "match_date": match_date,
                "competition": fixture["competition"],
                "status": fixture["status"],
            }
        )

        # Always update result and status if available
        changed = False
        if fixture["status"] == "FINISHED" and fixture["home_goals"] is not None:
            if match.status != "FINISHED":
                match.status = "FINISHED"
                match.home_goals = fixture["home_goals"]
                match.away_goals = fixture["away_goals"]
                changed = True
                updated_results += 1

        if created:
            if fixture["status"] == "FINISHED":
                synced_finished += 1
            else:
                synced_scheduled += 1
            status_label = fixture["status"]
            print(f"  [{status_label}] {home_team.name} vs {away_team.name} "
                  f"({match_date.strftime('%Y-%m-%d %H:%M')})")
        elif changed:
            match.save()

    # --- Clean up STALE matches ---
    # Any match that was "SCHEDULED" to start more than 2 days ago but never got a "FINISHED"
    # payload from ESPN is likely postponed, suspended, or an orphaned duplicate.
    from django.utils import timezone
    stale_matches = Match.objects.filter(
        status="SCHEDULED", 
        match_date__lt=timezone.now() - timedelta(days=2)
    )
    stale_count = stale_matches.count()
    if stale_count > 0:
        stale_matches.update(status="POSTPONED")
        print(f"Cleaned up {stale_count} stale/orphaned scheduled matches.")

    return {
        "total_fetched": len(unique_events),
        "new_finished": synced_finished,
        "new_scheduled": synced_scheduled,
        "results_updated": updated_results,
        "stale_cleaned": stale_count,
    }


def get_upcoming_fixtures() -> list:
    """Return list of upcoming LigaPro matches (next 7 days) as dicts."""
    from datetime import timedelta

    today = datetime.now(dt_timezone.utc)
    upcoming = []

    for offset in range(0, 8):
        date_str = (today + timedelta(days=offset)).strftime("%Y%m%d")
        for event in fetch_scoreboard(date_str):
            fixture = parse_event(event)
            if fixture and fixture["status"] == "SCHEDULED":
                upcoming.append(fixture)

    return upcoming


def print_upcoming():
    """Quick CLI check — print upcoming fixtures to stdout."""
    fixtures = get_upcoming_fixtures()
    if not fixtures:
        print("No upcoming LigaPro fixtures found.")
        return
    print(f"\n{'Date/Time (UTC)':<22} {'Home':<28} {'Away'}")
    print("-" * 70)
    for f in fixtures:
        dt = f["match_date"].strftime("%Y-%m-%d %H:%M")
        print(f"{dt:<22} {f['home_name']:<28} {f['away_name']}")
