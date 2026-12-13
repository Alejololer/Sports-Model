"""
Management command: train the model with all available national data.

Usage:
    python manage.py train_model
    python manage.py train_model --sync          # Re-sync API data first
    python manage.py train_model --sync --save   # Sync + train + save model to disk
"""
from django.core.management.base import BaseCommand
from propbets.models import Match, Team, Prediction


class Command(BaseCommand):
    help = "Train the model on all available LigaPro historical data"

    def add_arguments(self, parser):
        parser.add_argument(
            '--sync', action='store_true',
            help='Re-sync API-Football data (all 2022-2024 seasons) before training'
        )
        parser.add_argument(
            '--save', action='store_true',
            help='Save trained model to ml/models/logreg_ligapro.joblib'
        )
        parser.add_argument(
            '--min-edge', type=float, default=0.02,
            help='Minimum model edge to save a prediction (default: 0.02)'
        )

    def handle(self, *args, **options):
        self.stdout.write(self.style.MIGRATE_HEADING("=== LigaPro Model Training ==="))

        if options['sync']:
            self.stdout.write("Syncing historical seasons from API-Football (2022-2024)...")
            try:
                from scrapers.api_football import APIFootballClient
                client = APIFootballClient()
                client.run_full_sync()
                self.stdout.write(self.style.SUCCESS("API-Football historical sync complete"))
            except Exception as e:
                self.stdout.write(self.style.WARNING(f"API-Football warning: {e}"))

            self.stdout.write("Syncing full 2026 season + upcoming from ESPN...")
            try:
                from scrapers.ligapro_fixtures import sync_season, sync_from_espn
                r1 = sync_season(2026)
                r2 = sync_from_espn(days_back=2, days_ahead=7)
                self.stdout.write(self.style.SUCCESS(
                    f"ESPN season sync: {r1['new_finished']} new finished, {r1['results_updated']} updated | "
                    f"upcoming: {r2['new_scheduled']} new"
                ))
            except Exception as e:
                self.stdout.write(self.style.WARNING(f"ESPN warning: {e}"))

        finished = Match.objects.filter(status="FINISHED", home_goals__isnull=False).count()
        scheduled = Match.objects.filter(status="SCHEDULED").count()
        teams = Team.objects.count()
        self.stdout.write(f"DB state: {finished} finished matches, {scheduled} upcoming, {teams} teams")

        if finished < 10:
            self.stdout.write(self.style.ERROR(
                f"Only {finished} finished matches — not enough to train. "
                "Run with --sync to pull data from API-Football."
            ))
            return

        self.stdout.write("Building feature matrix...")
        from ml.features import build_training_matrix, build_prediction_rows, FEATURE_COLS
        import pandas as pd

        df = build_training_matrix()
        self.stdout.write(f"Training matrix: {len(df)} rows, {len(FEATURE_COLS)} features")

        from ml.pipeline import train_and_save, make_model, MODEL_PATH
        if options['save']:
            model, _, _ = train_and_save(retrain=True)
            self.stdout.write(self.style.SUCCESS(f"Model saved to {MODEL_PATH}"))
        else:
            model = make_model().fit(df[FEATURE_COLS], df['target'])

        self.stdout.write("\nPredicting upcoming fixtures...")
        upcoming = build_prediction_rows()
        if not upcoming:
            self.stdout.write(self.style.WARNING("No upcoming SCHEDULED fixtures found."))
            return

        min_edge = options['min_edge']
        saved = 0
        self.stdout.write(f"{'Match':<45} {'Prob':>6} {'Edge':>7} {'Kelly':>7}")
        self.stdout.write("-" * 68)

        for match, feat_dict in upcoming:
            X_pred = pd.DataFrame([feat_dict])[FEATURE_COLS]
            prob = float(model.predict_proba(X_pred)[0][1])
            implied = feat_dict['implied_prob_home']
            decimal_odds = 1.0 / implied if implied > 0 else 2.0
            edge = prob - implied
            from ml.pipeline import calculate_kelly_criterion
            kelly = calculate_kelly_criterion(prob, decimal_odds, fraction=0.25)

            label = f"{match.home_team.name} vs {match.away_team.name}"
            edge_disp = f"{edge:+.3f}"
            self.stdout.write(f"{label:<45} {prob:.3f} {edge_disp:>7} {kelly:.2f}%")

            if edge > min_edge:
                Prediction.objects.update_or_create(
                    match=match,
                    market="Match Winner - Home",
                    defaults={
                        "predicted_probability": prob,
                        "bookmaker_odds": decimal_odds,
                        "model_edge": edge,
                        "kelly_criterion_stake": kelly,
                        "confidence_score": prob,
                    }
                )
                saved += 1

        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS(
            f"Training complete. {len(upcoming)} fixtures evaluated, "
            f"{saved} predictions saved (edge > {min_edge:.0%})."
        ))
