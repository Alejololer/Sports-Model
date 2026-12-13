from celery import shared_task
from scrapers.api_football import APIFootballClient
from scrapers.news_scraper import scrape_all_sources
from inference.llm_client import get_ollama_completion, parse_sentiment_scores
from .models import Team, SentimentScore, Prediction

# Mapping from article text variations to canonical database team names
TEAM_NAME_MAPPING = {
    # LDU variations
    "LDU Quito": "LDU de Quito",
    "Liga de Quito": "LDU de Quito",
    # Delfín variations
    "Delfín": "Delfin SC",
    "Delfin": "Delfin SC",
    # Técnico Universitario variations
    "Técnico Universitario": "Tecnico Universitario",
    "Técnico": "Tecnico Universitario",
    # Universidad Católica variations
    "Universidad Católica": "Universidad Catolica",
    "Universidad Catolica": "Universidad Catolica",
    # Macará variations
    "Macará": "Macara",
    "Macara": "Macara",
    # Other variations
    "Barcelona SC": "Barcelona SC",
    "Barcelona": "Barcelona SC",
    "SD Aucas": "Aucas",
    "Aucas": "Aucas",
    "IDV": "Independiente del Valle",
    "Independiente del Valle": "Independiente del Valle",
    "Cumbayá": "Cumbayá",
    "Cumbaya": "Cumbayá",
    "Leones del Norte": "Leones",
    "Leones": "Leones",
    "Manta FC": "Manta FC",
    "Manta": "Manta FC",
    "CS Norteamerica": "CS Norteamerica",
    "Deportivo Loja": "Deportivo Loja",
    "Libertad": "Libertad",
    "Orense": "Orense SC",
    "Guayaquil City": "Guayaquil City FC",
    "Imbabura": "Imbabura",
    "Liga de Portoviejo": "Liga de Portoviejo",
    "Deportivo Cuenca": "Deportivo Cuenca",
    "Cuenca": "Deportivo Cuenca",
    "El Nacional": "El Nacional",
    "Mushuc Runa": "Mushuc Runa SC",
    "Emelec": "Emelec",
}


def _find_team_in_text(text):
    """Return the first LigaPro Team DB object found by name mention in text."""
    text_lower = text.lower()
    for variation, canonical_name in TEAM_NAME_MAPPING.items():
        if variation.lower() in text_lower:
            team = Team.objects.filter(name=canonical_name).first()
            if team:
                return team
    return None


@shared_task
def sync_api_football_data():
    """Fetch standings, fixtures, and odds from API-Football and persist to DB."""
    client = APIFootballClient()
    client.run_full_sync()
    return "API-Football sync complete."


@shared_task
def scrape_and_analyze_sentiment():
    """Scrape LigaPro news, extract sentiment scores via LLM, save to SentimentScore."""
    news = scrape_all_sources(max_per_source=8)

    if not news:
        return "No news articles found."

    prompt = (
        "Analyze the following Spanish football news headline. "
        "Return exactly three comma-separated numbers (0-10) in this order: "
        "injury_severity, team_morale, travel_fatigue. "
        "Only return the numbers, no other text."
    )

    saved = 0
    for article in news:
        title = article["title"]
        team = _find_team_in_text(title)
        if not team:
            print(f"No team found in: {title!r}")
            continue

        # Use llama3:8b since the machine doesn't have the bare 'llama3' tag installed
        raw = get_ollama_completion(prompt=prompt, text=title, model="llama3:8b", keep_alive=0)
        scores = parse_sentiment_scores(raw)

        SentimentScore.objects.create(
            team=team,
            injury_severity=scores["injury_severity"],
            team_morale=scores["team_morale"],
            travel_fatigue=scores["travel_fatigue"],
            source="studiofutbol",
            raw_text_snippet=title[:500],
        )
        print(f"Saved sentiment for {team.name}: {scores}")
        saved += 1

    return f"Processed {len(news)} articles, saved {saved} sentiment scores."


@shared_task
def trigger_ml_pipeline():
    """
    Run the full ML pipeline:
    1. Load or train the model on finished match features
    2. Predict upcoming fixtures
    3. Save Prediction objects for any positive edge
    """
    from ml.pipeline import run_pipeline

    try:
        predictions = run_pipeline()
    except ValueError as e:
        return f"Pipeline skipped: {e}"

    saved = 0
    for result in predictions:
        match = result['match']
        edge = result['model_edge']

        if edge <= 0.02:
            continue

        Prediction.objects.update_or_create(
            match=match,
            market="Match Winner - Home",
            defaults={
                "predicted_probability": result['predicted_probability'],
                "bookmaker_odds": result['bookmaker_odds'],
                "model_edge": edge,
                "kelly_criterion_stake": result['kelly_criterion_stake'],
                "confidence_score": result['predicted_probability'],
            }
        )
        saved += 1
        print(f"Saved prediction: {match} edge={edge:.3f}")

    return f"Pipeline complete. {len(predictions)} upcoming fixtures evaluated, {saved} predictions saved."


@shared_task
def run_full_pipeline():
    """Convenience task: sync data, then analyze sentiment, then run ML pipeline."""
    sync_api_football_data()
    scrape_and_analyze_sentiment()
    trigger_ml_pipeline()
    return "Full pipeline run complete."
