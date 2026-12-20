"""Ocena sentymentu opinii, krok 2: kolorowanie słów według ich wpływu na decyzję modelu.

Wymaga pliku models/sentiment_model.joblib – utwórz go skryptem 05-sentyment/step4_final_model.py.
"""

import re
from pathlib import Path

import joblib
from flask import Flask, render_template, request

PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"  # ten sam wzorzec co w wektoryzatorze modelu

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]
feature_names = vectorizer.get_feature_names_out()

EXAMPLE_TEXT = ("Pokój czysty, śniadania smaczne, ale obsługa w recepcji niemiła. "
                "Niestety nie polecam tego hotelu.")


def contributions(text: str) -> dict[str, float]:
    """Wkład każdej cechy (słowa lub bigramu) = waga TF-IDF w tekście × współczynnik modelu."""
    vector = vectorizer.transform([text])
    return {feature_names[i]: value * classifier.coef_[0][i] for i, value in zip(vector.indices, vector.data)}


def color(value: float, strongest: float) -> str:
    """Zielony dla wkładu dodatniego, czerwony dla ujemnego; im silniejszy wkład, tym mocniejszy kolor."""
    alpha = min(abs(value) / strongest, 1) * 0.8 if strongest else 0
    return f"rgba(0, 160, 0, {alpha:.2f})" if value > 0 else f"rgba(220, 0, 0, {alpha:.2f})"


def segments(text: str, word_contributions: dict[str, float]) -> list[dict]:
    """Dzieli tekst na kawałki: słowa (z kolorem) i to, co między nimi (spacje, interpunkcja)."""
    strongest = max((abs(v) for v in word_contributions.values()), default=0)
    parts, position = [], 0
    for match in re.finditer(TOKEN_PATTERN, text):
        parts.append({"text": text[position:match.start()], "color": None})
        value = word_contributions.get(match.group().lower())
        parts.append({"text": match.group(), "color": color(value, strongest) if value else None})
        position = match.end()
    parts.append({"text": text[position:], "color": None})
    return parts


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = None
    if text.strip():
        features = contributions(text)
        unigrams = {f: v for f, v in features.items() if " " not in f}
        probabilities = model.predict_proba([text])[0]
        result = {
            "label": model.predict([text])[0],
            "probabilities": {label: p * 100 for label, p in zip(model.classes_, probabilities)},
            "segments": segments(text, unigrams),
            "top_features": sorted(features.items(), key=lambda item: -abs(item[1]))[:10],
            "unknown": [w for w in re.findall(TOKEN_PATTERN, text.lower()) if w not in vectorizer.vocabulary_],
        }
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
