"""
End-to-end sanity test for the LigaPro Sports Model pipeline.

Run from the backend/ directory:
    python manage.py test tests.test_e2e

Or directly (Django not required for unit sections):
    cd backend && python tests/test_e2e.py
"""
import os
import sys
import django

# Bootstrap Django when run directly
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings")
    django.setup()

from django.test import TestCase, Client
from django.utils import timezone
from propbets.models import Team, Match, Odds, Prediction, PredictionLookbackSnapshot, SentimentScore
from ml.pipeline import calculate_kelly_criterion, WalkForwardValidator, run_pipeline
from ml.features import build_training_matrix, build_prediction_rows, FEATURE_COLS
from propbets.services.lookback import evaluate_prediction_lookback, store_prediction_lookback_snapshot
import pandas as pd


# ---------------------------------------------------------------------------
# Unit tests — no DB, no API calls
# ---------------------------------------------------------------------------

class KellyCriterionTest(TestCase):
    def test_positive_edge_returns_positive_stake(self):
        stake = calculate_kelly_criterion(probability=0.55, decimal_odds=2.10, fraction=0.25)
        self.assertGreater(stake, 0)

    def test_negative_edge_returns_zero(self):
        # Implied prob = 1/1.5 = 0.667, model says 0.40 — no edge
        stake = calculate_kelly_criterion(probability=0.40, decimal_odds=1.50, fraction=0.25)
        self.assertEqual(stake, 0.0)

    def test_fractional_kelly_halves_stake(self):
        full = calculate_kelly_criterion(probability=0.60, decimal_odds=2.00, fraction=1.0)
        half = calculate_kelly_criterion(probability=0.60, decimal_odds=2.00, fraction=0.5)
        self.assertAlmostEqual(half, full * 0.5, places=5)

    def test_odds_at_or_below_one_returns_zero(self):
        self.assertEqual(calculate_kelly_criterion(0.9, 1.0), 0.0)
        self.assertEqual(calculate_kelly_criterion(0.9, 0.5), 0.0)


# ---------------------------------------------------------------------------
# DB / feature tests — use Django test DB with fixture data
# ---------------------------------------------------------------------------

class FeatureEngineeringTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Seed minimal national fixture data for feature tests."""
        cls.ldu = Team.objects.create(
            name="LDU Quito", api_football_id=501,
            league_position=1, points=30, goal_diff=15, form_string="WWWDW"
        )
        cls.emelec = Team.objects.create(
            name="Emelec", api_football_id=503,
            league_position=5, points=18, goal_diff=2, form_string="WLDLW"
        )
        cls.idv = Team.objects.create(
            name="Independiente del Valle", api_football_id=502,
            league_position=2, points=27, goal_diff=12, form_string="WWLDW"
        )
        cls.barcelona = Team.objects.create(
            name="Barcelona SC", api_football_id=504,
            league_position=3, points=24, goal_diff=8, form_string="WDWLW"
        )

        # 6 finished historical matches
        dates = [
            timezone.now() - timezone.timedelta(days=d)
            for d in [60, 50, 40, 30, 20, 10]
        ]
        results = [
            (cls.ldu, cls.emelec, 2, 0),
            (cls.emelec, cls.idv, 1, 1),
            (cls.idv, cls.barcelona, 3, 1),
            (cls.barcelona, cls.ldu, 0, 2),
            (cls.ldu, cls.idv, 1, 0),
            (cls.emelec, cls.barcelona, 2, 2),
        ]
        for i, (home, away, hg, ag) in enumerate(results):
            m = Match.objects.create(
                home_team=home, away_team=away,
                match_date=dates[i],
                competition="LigaPro Serie A",
                api_football_id=1000 + i,
                home_goals=hg, away_goals=ag,
                status="FINISHED",
            )
            Odds.objects.create(
                match=m, bookmaker="Bet365", market="h2h",
                home_win=1.80, draw=3.50, away_win=4.20
            )

        # 2 upcoming scheduled matches
        cls.upcoming1 = Match.objects.create(
            home_team=cls.ldu, away_team=cls.barcelona,
            match_date=timezone.now() + timezone.timedelta(days=5),
            competition="LigaPro Serie A",
            api_football_id=2001,
            status="SCHEDULED",
        )
        Odds.objects.create(
            match=cls.upcoming1, bookmaker="Bet365", market="h2h",
            home_win=1.75, draw=3.60, away_win=4.50
        )
        cls.upcoming2 = Match.objects.create(
            home_team=cls.emelec, away_team=cls.idv,
            match_date=timezone.now() + timezone.timedelta(days=7),
            competition="LigaPro Serie A",
            api_football_id=2002,
            status="SCHEDULED",
        )

    def test_training_matrix_returns_rows(self):
        df = build_training_matrix()
        self.assertGreater(len(df), 0)
        self.assertIn("target", df.columns)

    def test_training_matrix_has_all_features(self):
        df = build_training_matrix()
        for col in FEATURE_COLS:
            self.assertIn(col, df.columns, f"Missing feature column: {col}")

    def test_target_is_binary(self):
        df = build_training_matrix()
        self.assertTrue(set(df["target"].unique()).issubset({0, 1}))

    def test_training_matrix_ordered_chronologically(self):
        # Rows should be in ascending date order (walk-forward validity)
        df = build_training_matrix()
        ids = df["match_id"].tolist()
        matches = {m.id: m.match_date for m in Match.objects.filter(status="FINISHED")}
        dates = [matches[mid] for mid in ids]
        self.assertEqual(dates, sorted(dates))

    def test_prediction_rows_returns_scheduled_matches(self):
        rows = build_prediction_rows()
        self.assertEqual(len(rows), 2)
        for match, feat_dict in rows:
            self.assertEqual(match.status, "SCHEDULED")
            for col in FEATURE_COLS:
                self.assertIn(col, feat_dict)

    def test_prediction_rows_no_target_column(self):
        rows = build_prediction_rows()
        for _, feat_dict in rows:
            self.assertNotIn("target", feat_dict)

    def test_implied_prob_from_odds(self):
        rows = build_prediction_rows()
        match_with_odds = next(
            (r for r in rows if r[0].id == self.upcoming1.id), None
        )
        self.assertIsNotNone(match_with_odds)
        _, feat = match_with_odds
        expected = 1.0 / 1.75
        self.assertAlmostEqual(feat["implied_prob_home"], expected, places=3)

    def test_default_implied_prob_without_odds(self):
        rows = build_prediction_rows()
        match_no_odds = next(
            (r for r in rows if r[0].id == self.upcoming2.id), None
        )
        self.assertIsNotNone(match_no_odds)
        _, feat = match_no_odds
        self.assertEqual(feat["implied_prob_home"], 0.40)


class MLPipelineTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        """Seed enough data for pipeline to run (needs > 0 finished matches)."""
        teams = []
        ligapro_team_names = [
            "LDU Quito", "Emelec", "Independiente del Valle", "Barcelona SC",
            "Aucas", "Macará", "El Nacional", "Técnico Universitario",
        ]
        for i, name in enumerate(ligapro_team_names):
            teams.append(Team.objects.create(
                name=name, api_football_id=500 + i,
                league_position=i + 1, points=30 - (i * 3),
                goal_diff=10 - i, form_string="WWLDW"
            ))

        base_date = timezone.now() - timezone.timedelta(days=90)
        match_id = 4000
        for i in range(20):
            home = teams[i % len(teams)]
            away = teams[(i + 1) % len(teams)]
            if home == away:
                away = teams[(i + 2) % len(teams)]
            m = Match.objects.create(
                home_team=home, away_team=away,
                match_date=base_date + timezone.timedelta(days=i * 4),
                competition="LigaPro Serie A",
                api_football_id=match_id + i,
                home_goals=i % 3, away_goals=(i + 1) % 3,
                status="FINISHED",
            )
            Odds.objects.create(
                match=m, bookmaker="Bet365", market="h2h",
                home_win=1.90, draw=3.40, away_win=3.80
            )
            match_id += 1

        # 3 upcoming matches
        match_id += 20
        for i in range(3):
            home = teams[i]
            away = teams[i + 4]
            m = Match.objects.create(
                home_team=home, away_team=away,
                match_date=timezone.now() + timezone.timedelta(days=i + 3),
                competition="LigaPro Serie A",
                api_football_id=match_id + i,
                status="SCHEDULED",
            )
            Odds.objects.create(
                match=m, bookmaker="Bet365", market="h2h",
                home_win=2.10, draw=3.20, away_win=3.40
            )

    def test_pipeline_runs_and_returns_predictions(self):
        results = run_pipeline()
        self.assertIsInstance(results, list)
        # Should produce one result per upcoming match
        self.assertGreater(len(results), 0)

    def test_pipeline_result_structure(self):
        results = run_pipeline()
        for r in results:
            self.assertIn("match", r)
            self.assertIn("predicted_probability", r)
            self.assertIn("model_edge", r)
            self.assertIn("kelly_criterion_stake", r)
            self.assertIn("bookmaker_odds", r)

    def test_predicted_probability_in_range(self):
        results = run_pipeline()
        for r in results:
            self.assertGreaterEqual(r["predicted_probability"], 0.0)
            self.assertLessEqual(r["predicted_probability"], 1.0)

    def test_pipeline_returns_empty_on_empty_db(self):
        Match.objects.all().delete()
        results = run_pipeline()
        self.assertEqual(results, [])


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------

class APIEndpointTest(TestCase):
    def setUp(self):
        self.client = Client()
        team_a = Team.objects.create(name="LDU Quito", api_football_id=501)
        team_b = Team.objects.create(name="Emelec", api_football_id=503)
        self.match = Match.objects.create(
            home_team=team_a, away_team=team_b,
            match_date=timezone.now() + timezone.timedelta(days=3),
            competition="LigaPro Serie A",
            api_football_id=9001,
            status="SCHEDULED",
        )
        self.prediction = Prediction.objects.create(
            match=self.match,
            market="Match Winner - Home",
            predicted_probability=0.58,
            bookmaker_odds=2.10,
            model_edge=0.10,
            kelly_criterion_stake=3.2,
            confidence_score=0.58,
        )

    def test_predictions_list_returns_200(self):
        resp = self.client.get("/api/predictions/")
        self.assertEqual(resp.status_code, 200)

    def test_predictions_list_contains_prediction(self):
        resp = self.client.get("/api/predictions/")
        data = resp.json()
        ids = [p["id"] for p in data["results"] if isinstance(data, dict)] \
            if isinstance(data, dict) else [p["id"] for p in data]
        self.assertIn(self.prediction.id, ids)

    def test_matches_list_returns_200(self):
        resp = self.client.get("/api/matches/")
        self.assertEqual(resp.status_code, 200)

    def test_status_endpoint_returns_200(self):
        resp = self.client.get("/api/status/")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("training_matches", body)
        self.assertIn("upcoming_matches", body)
        self.assertIn("predictions", body)
        self.assertIn("lookback", body)

    def test_lookback_endpoint_returns_200(self):
        resp = self.client.get("/api/lookback/")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("lookback", body)

    def test_run_analysis_post_returns_200(self):
        resp = self.client.post("/api/run-analysis/", content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("status", body)
        self.assertIn("logs", body)
        self.assertIn("predictions", body)

    def test_run_analysis_get_returns_405(self):
        resp = self.client.get("/api/run-analysis/")
        self.assertEqual(resp.status_code, 405)

    def test_prediction_serializer_fields(self):
        resp = self.client.get(f"/api/predictions/{self.prediction.id}/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        for field in ["predicted_probability", "model_edge", "kelly_criterion_stake", "match"]:
            self.assertIn(field, data)


# ---------------------------------------------------------------------------
# Sanity check: national-only filter
# ---------------------------------------------------------------------------

class NationalFilterTest(TestCase):
    """Ensure international competitions never appear in run-analysis output."""

    def setUp(self):
        self.client = Client()
        team_a = Team.objects.create(name="LDU Quito", api_football_id=501,
                                     league_position=1, points=30, goal_diff=10, form_string="WWWWW")
        team_b = Team.objects.create(name="Flamengo", api_football_id=999,
                                     country="Brazil", league="Brasileirao")

        # National match
        nat = Match.objects.create(
            home_team=team_a, away_team=team_b,
            match_date=timezone.now() + timezone.timedelta(days=4),
            competition="LigaPro Serie A",
            api_football_id=8001, status="SCHEDULED",
        )
        Prediction.objects.create(
            match=nat, market="Match Winner - Home",
            predicted_probability=0.55, bookmaker_odds=2.0,
            model_edge=0.05, kelly_criterion_stake=1.5, confidence_score=0.55,
        )

        # International match (Copa Libertadores) — should NOT appear
        intl = Match.objects.create(
            home_team=team_a, away_team=team_b,
            match_date=timezone.now() + timezone.timedelta(days=6),
            competition="Copa Libertadores",
            api_football_id=8002, status="SCHEDULED",
        )
        Prediction.objects.create(
            match=intl, market="Match Winner - Home",
            predicted_probability=0.50, bookmaker_odds=2.0,
            model_edge=0.03, kelly_criterion_stake=0.8, confidence_score=0.50,
        )

    def test_run_analysis_excludes_international(self):
        resp = self.client.post("/api/run-analysis/", content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        competitions = [p["match"]["competition"] for p in body["predictions"]]
        for comp in competitions:
            self.assertIn("LigaPro", comp, f"International match leaked: {comp}")


class LookbackEvaluationTest(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.home = Team.objects.create(name="LDU Quito", api_football_id=501)
        cls.away = Team.objects.create(name="Emelec", api_football_id=503)
        cls.other = Team.objects.create(name="Barcelona SC", api_football_id=504)

        now = timezone.now()

        cls.past_match_1 = Match.objects.create(
            home_team=cls.home,
            away_team=cls.away,
            match_date=now - timezone.timedelta(days=5),
            competition="LigaPro Serie A",
            api_football_id=9101,
            home_goals=2,
            away_goals=0,
            status="FINISHED",
        )
        cls.past_prediction_1 = Prediction.objects.create(
            match=cls.past_match_1,
            market="Match Winner - Home",
            predicted_probability=0.86,
            bookmaker_odds=1.50,
            model_edge=0.20,
            kelly_criterion_stake=4.0,
            confidence_score=0.86,
        )
        Prediction.objects.filter(pk=cls.past_prediction_1.pk).update(created_at=now - timezone.timedelta(days=6))

        cls.past_match_2 = Match.objects.create(
            home_team=cls.away,
            away_team=cls.home,
            match_date=now - timezone.timedelta(days=4),
            competition="LigaPro Serie A",
            api_football_id=9102,
            home_goals=0,
            away_goals=1,
            status="FINISHED",
        )
        cls.past_prediction_2 = Prediction.objects.create(
            match=cls.past_match_2,
            market="Match Winner - Home",
            predicted_probability=0.84,
            bookmaker_odds=1.55,
            model_edge=0.22,
            kelly_criterion_stake=4.4,
            confidence_score=0.84,
        )
        Prediction.objects.filter(pk=cls.past_prediction_2.pk).update(created_at=now - timezone.timedelta(days=6))

        cls.past_match_3 = Match.objects.create(
            home_team=cls.home,
            away_team=cls.other,
            match_date=now - timezone.timedelta(days=3),
            competition="LigaPro Serie A",
            api_football_id=9103,
            home_goals=1,
            away_goals=0,
            status="FINISHED",
        )
        cls.past_prediction_3 = Prediction.objects.create(
            match=cls.past_match_3,
            market="Match Winner - Home",
            predicted_probability=0.62,
            bookmaker_odds=2.10,
            model_edge=0.04,
            kelly_criterion_stake=1.0,
            confidence_score=0.62,
        )
        Prediction.objects.filter(pk=cls.past_prediction_3.pk).update(created_at=now - timezone.timedelta(days=4))

        cls.past_match_4 = Match.objects.create(
            home_team=cls.other,
            away_team=cls.home,
            match_date=now - timezone.timedelta(days=1),
            competition="LigaPro Serie A",
            api_football_id=9104,
            home_goals=1,
            away_goals=0,
            status="FINISHED",
        )
        cls.late_prediction = Prediction.objects.create(
            match=cls.past_match_4,
            market="Match Winner - Home",
            predicted_probability=0.91,
            bookmaker_odds=1.20,
            model_edge=0.30,
            kelly_criterion_stake=6.0,
            confidence_score=0.91,
        )
        Prediction.objects.filter(pk=cls.late_prediction.pk).update(created_at=now)

    def test_lookback_excludes_late_predictions(self):
        summary = evaluate_prediction_lookback(threshold=0.75)
        self.assertEqual(summary["eligible_predictions"], 3)
        self.assertEqual(summary["leakage_excluded_predictions"], 1)

    def test_lookback_high_confidence_metrics(self):
        summary = evaluate_prediction_lookback(threshold=0.75)
        self.assertEqual(summary["high_confidence_predictions"], 2)
        self.assertEqual(summary["high_confidence_hits"], 1)
        self.assertAlmostEqual(summary["high_confidence_hit_rate"], 0.5, places=2)
        self.assertGreater(summary["calibration_gap"], 0)
        self.assertGreater(summary["brier_score"], 0)

    def test_store_prediction_lookback_snapshot_persists(self):
        self.assertEqual(PredictionLookbackSnapshot.objects.count(), 0)
        snapshot = store_prediction_lookback_snapshot(threshold=0.75)
        self.assertIsNotNone(snapshot.pk)
        self.assertEqual(PredictionLookbackSnapshot.objects.count(), 1)
        self.assertEqual(snapshot.eligible_predictions, 3)
        self.assertEqual(len(snapshot.bucket_summary), 7)

    def test_training_matrix_uses_prediction_feedback_weights(self):
        df = build_training_matrix()
        weights = df.set_index("match_id")["sample_weight"].to_dict()

        self.assertGreater(weights[self.past_match_1.id], weights[self.past_match_3.id])
        self.assertGreater(weights[self.past_match_2.id], weights[self.past_match_3.id])
        self.assertEqual(weights[self.past_match_4.id], 1.0)
        self.assertTrue(all(weight >= 1.0 for weight in weights.values()))


if __name__ == "__main__":
    import unittest
    # Run only the unit tests that don't require Django DB
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(KellyCriterionTest)
    runner = unittest.TextTestRunner(verbosity=2)
    runner.run(suite)
    print("\nFor full DB tests run: python manage.py test tests.test_e2e")
