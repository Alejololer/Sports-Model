import requests
import re
import os

def get_ollama_completion(prompt, text, model="llama3:8b", keep_alive=0):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    url = f"{host}/api/generate"

    payload = {
        "model": model,
        "prompt": f"{prompt}\n\nText:\n{text}",
        "stream": False,
        "keep_alive": keep_alive  # Flush VRAM after each call on RTX 5060 Ti
    }

    try:
        response = requests.post(url, json=payload, timeout=60)
        response.raise_for_status()
        return response.json().get('response', '')
    except Exception as e:
        print(f"Ollama API Error: {e}")
        return None


def parse_sentiment_scores(raw_response):
    """
    Parses LLM output like "3, 8, 7, 2" into a dict with keys:
      injury_severity, team_morale, travel_fatigue, acclimatization_prep (all 0-10).
    Falls back to neutral 5.0 / 0.0 for any unparseable value.
    """
    neutral = {
        "injury_severity": 5.0,
        "team_morale": 5.0,
        "travel_fatigue": 5.0,
        "acclimatization_prep": 0.0,
    }
    if not raw_response:
        return neutral
    try:
        nums = re.findall(r'\d+(?:\.\d+)?', raw_response)
        values = [min(10.0, max(0.0, float(n))) for n in nums[:4]]
        while len(values) < 4:
            values.append(0.0)
        return {
            "injury_severity": values[0],
            "team_morale": values[1],
            "travel_fatigue": values[2],
            "acclimatization_prep": values[3],
        }
    except Exception:
        return neutral


if __name__ == "__main__":
    test_text = "Macará y Barcelona SC se enfrentan por la fecha 9 de la LigaPro Serie A 2026 con varias lesiones en Barcelona."
    test_prompt = (
        "Analyze the following Spanish football news title. "
        "Return only three comma-separated numbers (0-10) in this order: "
        "injury_severity, team_morale, travel_fatigue."
    )
    print("Testing Ollama connection...")
    raw = get_ollama_completion(test_prompt, test_text, model="llama3:8b")
    print(f"Raw: {raw}")
    print(f"Parsed: {parse_sentiment_scores(raw)}")
