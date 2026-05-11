from django.db import models

class Team(models.Model):
    name = models.CharField(max_length=100, unique=True)
    country = models.CharField(max_length=50, default="Ecuador")
    league = models.CharField(max_length=50, default="LigaPro")
    is_active = models.BooleanField(default=True)
    api_football_id = models.IntegerField(null=True, blank=True, unique=True)
    league_position = models.IntegerField(null=True, blank=True)
    points = models.IntegerField(null=True, blank=True)
    goal_diff = models.IntegerField(null=True, blank=True)
    form_string = models.CharField(max_length=10, null=True, blank=True)

    def __str__(self):
        return self.name

class Match(models.Model):
    home_team = models.ForeignKey(Team, related_name='home_matches', on_delete=models.CASCADE)
    away_team = models.ForeignKey(Team, related_name='away_matches', on_delete=models.CASCADE)
    match_date = models.DateTimeField()
    competition = models.CharField(max_length=100, default="LigaPro Serie A")
    api_football_id = models.IntegerField(null=True, blank=True, unique=True)
    
    # Outcomes
    home_goals = models.IntegerField(null=True, blank=True)
    away_goals = models.IntegerField(null=True, blank=True)
    
    status = models.CharField(max_length=20, default="SCHEDULED") # e.g., SCHEDULED, FINISHED

    class Meta:
        verbose_name_plural = "Matches"

    def __str__(self):
        return f"{self.home_team.name} vs {self.away_team.name} - {self.match_date.strftime('%Y-%m-%d')}"

class SentimentScore(models.Model):
    team = models.ForeignKey(Team, on_delete=models.CASCADE)
    date_recorded = models.DateTimeField(auto_now_add=True)
    
    # Aggregated or extracted LLM features targeting specific states
    injury_severity = models.FloatField(help_text="0-10 Scale. 10 meaning severe team injuries")
    team_morale = models.FloatField(help_text="0-10 Scale")
    travel_fatigue = models.FloatField(help_text="0-10 Scale")
    acclimatization_prep = models.FloatField(
        default=0.0,
        help_text="0-10 Scale. 10 = team explicitly trained at altitude this week to prepare for a high-altitude away match",
    )
    
    source = models.CharField(max_length=100)
    raw_text_snippet = models.TextField(blank=True)

    def __str__(self):
        return f"{self.team.name} Sentiment on {self.date_recorded.strftime('%Y-%m-%d')}"

class Odds(models.Model):
    match = models.ForeignKey(Match, on_delete=models.CASCADE, related_name='odds')
    bookmaker = models.CharField(max_length=100)
    market = models.CharField(max_length=100) # e.g., 'h2h', 'over_under_corners'
    timestamp = models.DateTimeField(auto_now_add=True)
    
    # Simple win/draw/loss
    home_win = models.FloatField(null=True, blank=True)
    draw = models.FloatField(null=True, blank=True)
    away_win = models.FloatField(null=True, blank=True)
    
    # For prop bets
    prop_type = models.CharField(max_length=100, null=True, blank=True) # e.g. "corners", "yellow_cards"
    over_price = models.FloatField(null=True, blank=True)
    under_price = models.FloatField(null=True, blank=True)

    class Meta:
        verbose_name_plural = "Odds"

class Prediction(models.Model):
    match = models.ForeignKey(Match, on_delete=models.CASCADE)
    market = models.CharField(max_length=100) # What we are predicting
    predicted_probability = models.FloatField()
    
    bookmaker_odds = models.FloatField(null=True, blank=True)
    model_edge = models.FloatField(null=True, blank=True)
    
    kelly_criterion_stake = models.FloatField(help_text="Suggested percentage of bankroll to wager", null=True, blank=True)
    confidence_score = models.FloatField()
    
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction for {self.match} - {self.market}"


class PredictionLookbackSnapshot(models.Model):
    threshold = models.FloatField(default=0.75)
    total_predictions = models.IntegerField(default=0)
    finished_predictions = models.IntegerField(default=0)
    eligible_predictions = models.IntegerField(default=0)
    leakage_excluded_predictions = models.IntegerField(default=0)
    high_confidence_predictions = models.IntegerField(default=0)
    high_confidence_hits = models.IntegerField(default=0)
    high_confidence_hit_rate = models.FloatField(default=0.0)
    average_predicted_probability = models.FloatField(default=0.0)
    actual_win_rate = models.FloatField(default=0.0)
    calibration_gap = models.FloatField(default=0.0)
    brier_score = models.FloatField(default=0.0)
    bucket_summary = models.JSONField(default=list)
    sample_predictions = models.JSONField(default=list)
    notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self):
        return f"Lookback snapshot {self.created_at:%Y-%m-%d %H:%M:%S}"
