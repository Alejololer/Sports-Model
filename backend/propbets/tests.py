from datetime import datetime, timezone

from django.test import TestCase

from ml.features import _season_table
from propbets.models import Match, Team


class SeasonTableTests(TestCase):
    def test_only_earlier_matches_of_the_same_season_count(self):
        a, b = Team.objects.create(name="A"), Team.objects.create(name="B")

        def play(year, month, hg, ag):
            when = datetime(year, month, 1, tzinfo=timezone.utc)
            Match.objects.create(home_team=a, away_team=b, match_date=when,
                                 status="FINISHED", home_goals=hg, away_goals=ag)
            return when

        play(2025, 5, 0, 9)          # previous season
        play(2026, 3, 2, 0)          # counts
        today = play(2026, 4, 0, 5)  # the match being predicted

        table = _season_table(today)
        self.assertEqual((table[a.id]["points"], table[a.id]["gd"], table[a.id]["pos"]), (3, 2, 1))
        self.assertEqual(table[b.id]["points"], 0)
