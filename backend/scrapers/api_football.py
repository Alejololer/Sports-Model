import requests
import os
from propbets.models import Team, Match, Odds
from django.utils.dateparse import parse_datetime
from django.utils import timezone


class APIFootballClient:
    LEAGUE_ID = 242   # LigaPro Ecuador Serie A
    TRAIN_SEASONS = [2022, 2023, 2024]  # All historical seasons for maximum training data
    LIVE_SEASON = 2026    # Current season (upcoming fixtures)

    def __init__(self):
        self.api_key = os.environ.get("API_FOOTBALL_KEY", "dummy_key")
        self.base_url = "https://v3.football.api-sports.io"
        self.headers = {
            "x-apisports-key": self.api_key,
            "x-apisports-host": "v3.football.api-sports.io",
        }

    def _get(self, endpoint, params):
        if self.api_key == "dummy_key":
            return None
        try:
            url = f"{self.base_url}/{endpoint}"
            r = requests.get(url, headers=self.headers, params=params, timeout=15)
            r.raise_for_status()
            return r.json().get("response", [])
        except Exception as e:
            print(f"API-Football error [{endpoint}]: {e}")
            return []

    # ------------------------------------------------------------------
    # Fetch methods
    # ------------------------------------------------------------------

    def fetch_fixtures(self, last=30, next_count=10):
        """
        Fetch training fixtures (2022+2023+2024, all finished) and upcoming from live season.
        Free plan allows 2022-2024 for historical; we try live season for upcoming.
        """
        if self.api_key == "dummy_key":
            return self._dummy_fixtures(), []

        # All historical seasons for maximum training coverage
        finished = []
        for season in self.TRAIN_SEASONS:
            season_data = self._get("fixtures", {
                "league": self.LEAGUE_ID, "season": season, "status": "FT"
            }) or []
            finished.extend(season_data)
            print(f"Fetched {len(season_data)} finished fixtures from season {season}")

        # Upcoming from live 2026 season (may return empty on free plan)
        upcoming = self._get("fixtures", {
            "league": self.LEAGUE_ID, "season": self.LIVE_SEASON, "next": next_count
        }) or []

        return finished, upcoming

    def fetch_standings(self):
        """
        Returns a dict keyed by API team_id with standings info.
        Uses most recent training season since free plan restricts live season standings.
        """
        data = self._get("standings", {
            "league": self.LEAGUE_ID, "season": self.TRAIN_SEASONS[-1]
        })
        if not data:
            return {}
        try:
            standings_list = data[0]["league"]["standings"][0]
        except (IndexError, KeyError):
            return {}

        result = {}
        for entry in standings_list:
            team_id = entry["team"]["id"]
            result[team_id] = {
                "team_name": entry["team"]["name"],
                "rank": entry["rank"],
                "points": entry["points"],
                "goal_diff": entry["goalsDiff"],
                "form": entry.get("form", ""),
            }
        return result

    def fetch_fixture_odds(self, fixture_id, bookmaker_id=8):
        """
        Returns {home_win, draw, away_win} decimal odds for the 1X2 market.
        Bookmaker 8 = Bet365.
        """
        data = self._get("odds", {
            "fixture": fixture_id, "bookmaker": bookmaker_id
        })
        if not data:
            return None
        try:
            for bookie in data[0].get("bookmakers", []):
                for bet in bookie.get("bets", []):
                    if bet["name"] == "Match Winner":
                        vals = {v["value"]: float(v["odd"]) for v in bet["values"]}
                        return {
                            "home_win": vals.get("Home"),
                            "draw": vals.get("Draw"),
                            "away_win": vals.get("Away"),
                        }
        except (IndexError, KeyError):
            pass
        return None

    def fetch_injuries(self, fixture_id):
        """
        Returns {team_id: injured_player_count} for a given fixture.
        """
        data = self._get("injuries", {"fixture": fixture_id}) or []
        counts = {}
        for player in data:
            team_id = player.get("team", {}).get("id")
            if team_id:
                counts[team_id] = counts.get(team_id, 0) + 1
        return counts

    # ------------------------------------------------------------------
    # Sync methods
    # ------------------------------------------------------------------

    def sync_standings(self, standings_dict):
        """Update Team records with current standings data."""
        for api_id, info in standings_dict.items():
            team = Team.objects.filter(api_football_id=api_id).first()
            if not team:
                team = Team.objects.filter(name__icontains=info["team_name"]).first()
            if not team:
                team = Team.objects.create(name=info["team_name"])

            team.api_football_id = api_id
            team.league_position = info["rank"]
            team.points = info["points"]
            team.goal_diff = info["goal_diff"]
            team.form_string = info["form"]
            team.save()
            print(f"Updated standings: {team.name} pos={info['rank']} pts={info['points']}")

    def sync_fixtures(self, fixtures_data, status="FINISHED"):
        """Persist fixture list to Match records. Returns list of (Match, fixture_api_id)."""
        synced = []
        for data in fixtures_data:
            fixture_api_id = data["fixture"]["id"]
            home_name = data["teams"]["home"]["name"]
            away_name = data["teams"]["away"]["name"]
            home_api_id = data["teams"]["home"]["id"]
            away_api_id = data["teams"]["away"]["id"]

            home_team, _ = Team.objects.get_or_create(name=home_name)
            if not home_team.api_football_id:
                home_team.api_football_id = home_api_id
                home_team.save()

            away_team, _ = Team.objects.get_or_create(name=away_name)
            if not away_team.api_football_id:
                away_team.api_football_id = away_api_id
                away_team.save()

            match_date_raw = data["fixture"]["date"]
            match_date = parse_datetime(match_date_raw)
            if match_date and timezone.is_naive(match_date):
                match_date = timezone.make_aware(match_date)
            if not match_date:
                match_date = timezone.now()

            match, _ = Match.objects.get_or_create(
                api_football_id=fixture_api_id,
                defaults={
                    "home_team": home_team,
                    "away_team": away_team,
                    "match_date": match_date,
                    "status": status,
                }
            )

            if status == "FINISHED" and data["goals"].get("home") is not None:
                match.home_goals = data["goals"]["home"]
                match.away_goals = data["goals"]["away"]
                match.status = "FINISHED"
                match.save()

            synced.append((match, fixture_api_id))
            print(f"Synced [{status}]: {match}")

        return synced

    def sync_odds(self, match, fixture_api_id):
        """Fetch and store 1X2 odds for a given fixture."""
        odds_data = self.fetch_fixture_odds(fixture_api_id)
        if not odds_data:
            return
        Odds.objects.update_or_create(
            match=match,
            bookmaker="Bet365",
            market="h2h",
            defaults={
                "home_win": odds_data.get("home_win"),
                "draw": odds_data.get("draw"),
                "away_win": odds_data.get("away_win"),
            }
        )
        print(f"Stored odds for {match}: {odds_data}")

    def run_full_sync(self):
        """
        Orchestrates the full data sync:
        1. Standings → update Team standings fields
        2. Recent finished fixtures → Match records + odds
        3. Upcoming fixtures → scheduled Match records + odds
        """
        print("=== API-Football Full Sync ===")

        standings = self.fetch_standings()
        if standings:
            self.sync_standings(standings)
        else:
            print("No standings data (check API key or season)")

        finished, upcoming = self.fetch_fixtures(last=30, next_count=10)

        for match, fixture_id in self.sync_fixtures(finished, status="FINISHED"):
            pass  # Skip per-fixture odds for historical data — saves API quota

        for match, fixture_id in self.sync_fixtures(upcoming, status="SCHEDULED"):
            self.sync_odds(match, fixture_id)  # Only fetch odds for live upcoming matches

        print("=== Sync complete ===")

    # ------------------------------------------------------------------
    # Dummy data for development (no API key)
    # ------------------------------------------------------------------

    def _dummy_fixtures(self):
        return [
            {
                "fixture": {"id": 1001, "date": "2026-04-01T20:00:00+00:00"},
                "teams": {
                    "home": {"id": 501, "name": "LDU Quito"},
                    "away": {"id": 502, "name": "Independiente del Valle"},
                },
                "goals": {"home": 2, "away": 1},
            },
            {
                "fixture": {"id": 1002, "date": "2026-04-05T18:00:00+00:00"},
                "teams": {
                    "home": {"id": 503, "name": "Emelec"},
                    "away": {"id": 504, "name": "Barcelona SC"},
                },
                "goals": {"home": 0, "away": 0},
            },
            {
                "fixture": {"id": 1003, "date": "2026-04-08T20:00:00+00:00"},
                "teams": {
                    "home": {"id": 505, "name": "Aucas"},
                    "away": {"id": 506, "name": "Macará"},
                },
                "goals": {"home": 1, "away": 2},
            },
        ]
