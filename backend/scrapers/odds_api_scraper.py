import requests
import os
from datetime import datetime, timezone

ODDS_API_KEY = os.environ.get("ODDS_API_KEY", "")
BASE_URL = "https://api.the-odds-api.com/v4"

# Sport keys that include Ecuadorian teams
COVERED_SPORTS = {
    "soccer_conmebol_copa_libertadores": "Copa Libertadores",
    "soccer_conmebol_copa_sudamericana": "Copa Sudamericana",
}

ECUADOR_TEAMS = {
    "LDU Quito", "Independiente del Valle", "Barcelona SC",
    "Emelec", "Deportivo Cuenca", "El Nacional", "Aucas",
    "Mushuc Runa", "Universidad Católica", "Técnico Universitario",
    "Delfín SC", "Macará", "Orense SC", "Libertad FC",
    "Cumbayá", "Guayaquil City", "Imbabura",
}


def _is_ecuador_match(event):
    home = event.get("home_team", "")
    away = event.get("away_team", "")
    return any(t in home or t in away for t in ECUADOR_TEAMS)


def fetch_upcoming_ecuador_events(regions="eu", markets="h2h"):
    """
    Fetch all upcoming events involving Ecuadorian teams across all covered competitions.
    Returns list of dicts: {home_team, away_team, commence_time, competition,
                            home_odds, draw_odds, away_odds, event_id}
    """
    api_key = ODDS_API_KEY or os.environ.get("ODDS_API_KEY", "")
    if not api_key:
        print("ODDS_API_KEY not set")
        return []

    results = []
    for sport_key, competition_name in COVERED_SPORTS.items():
        try:
            r = requests.get(
                f"{BASE_URL}/sports/{sport_key}/odds/",
                params={
                    "apiKey": api_key,
                    "regions": regions,
                    "markets": markets,
                    "oddsFormat": "decimal",
                },
                timeout=15,
            )
            r.raise_for_status()
            events = r.json()
            remaining = r.headers.get("x-requests-remaining", "?")

            for event in events:
                if not _is_ecuador_match(event):
                    continue

                home_team = event["home_team"]
                away_team = event["away_team"]
                commence = event["commence_time"]

                # Extract best available odds (first bookmaker)
                home_odds = draw_odds = away_odds = None
                for bk in event.get("bookmakers", []):
                    for market in bk.get("markets", []):
                        if market["key"] == "h2h":
                            for outcome in market.get("outcomes", []):
                                if outcome["name"] == home_team:
                                    home_odds = outcome["price"]
                                elif outcome["name"] == "Draw":
                                    draw_odds = outcome["price"]
                                elif outcome["name"] == away_team:
                                    away_odds = outcome["price"]
                            break
                    if home_odds:
                        break

                results.append({
                    "event_id": event["id"],
                    "competition": competition_name,
                    "home_team": home_team,
                    "away_team": away_team,
                    "commence_time": commence,
                    "home_odds": home_odds,
                    "draw_odds": draw_odds,
                    "away_odds": away_odds,
                    "implied_prob_home": (1 / home_odds) if home_odds else 0.40,
                    "implied_prob_draw": (1 / draw_odds) if draw_odds else 0.25,
                    "implied_prob_away": (1 / away_odds) if away_odds else 0.35,
                })

            print(f"{competition_name}: {len([e for e in events if _is_ecuador_match(e)])} Ecuador events | API requests remaining: {remaining}")

        except Exception as e:
            print(f"Odds API error [{sport_key}]: {e}")

    return results


def get_best_odds_for_teams(home_team, away_team):
    """Fetch odds for a specific matchup. Returns (home_odds, draw_odds, away_odds) or None."""
    events = fetch_upcoming_ecuador_events()
    for e in events:
        if (e["home_team"] == home_team and e["away_team"] == away_team) or \
           (e["home_team"] == away_team and e["away_team"] == home_team):
            return e["home_odds"], e["draw_odds"], e["away_odds"]
    return None, None, None


if __name__ == "__main__":
    import os
    # Quick test
    key = "6f4844817c6592d0c6db54f5780fc627"
    os.environ["ODDS_API_KEY"] = key
    events = fetch_upcoming_ecuador_events()
    print(f"\nTotal Ecuador events: {len(events)}")
    for e in events:
        print(f"  [{e['competition']}] {e['commence_time'][:10]} | "
              f"{e['home_team']} vs {e['away_team']} | "
              f"Odds: {e['home_odds']}/{e['draw_odds']}/{e['away_odds']}")
