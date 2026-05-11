from rest_framework import serializers
from .models import Team, Match, SentimentScore, Odds, Prediction, PredictionLookbackSnapshot

class TeamSerializer(serializers.ModelSerializer):
    class Meta:
        model = Team
        fields = '__all__'

class MatchSerializer(serializers.ModelSerializer):
    home_team = TeamSerializer(read_only=True)
    away_team = TeamSerializer(read_only=True)

    class Meta:
        model = Match
        fields = '__all__'

class OddsSerializer(serializers.ModelSerializer):
    class Meta:
        model = Odds
        fields = '__all__'

class PredictionSerializer(serializers.ModelSerializer):
    match = MatchSerializer(read_only=True)
    home_team = serializers.CharField(source='match.home_team.name', read_only=True)
    away_team = serializers.CharField(source='match.away_team.name', read_only=True)
    edge = serializers.FloatField(source='model_edge', read_only=True)
    kelly_stake = serializers.FloatField(source='kelly_criterion_stake', read_only=True)

    class Meta:
        model = Prediction
        fields = '__all__'


class PredictionLookbackSnapshotSerializer(serializers.ModelSerializer):
    class Meta:
        model = PredictionLookbackSnapshot
        fields = '__all__'
