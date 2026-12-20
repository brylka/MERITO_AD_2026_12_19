"""Porównanie trzech podejść do sentymentu na jednym zdaniu: słownik, TF-IDF i transformer.

Wymaga pliku models/sentiment_model.joblib (moduł 05, step4_final_model.py)
i pakietów z requirements-transformers.txt.
"""

import re
import time
from pathlib import Path

import joblib
from flask import Flask, render_template, request
from transformers import pipeline

PROJECT_DIR = Path(__file__).resolve().parents[3]
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TRANSFORMER_NAME = "Voicelab/herbert-base-cased-sentiment"
TRANSFORMER_LABELS = {"positive": "pozytywna", "negative": "negatywna", "neutral": "neutralna"}

# słownik z modułu 05, krok 1
POSITIVE = ["polec", "super", "świetn", "wspaniał", "miła", "miły", "mili", "profesjonaln", "dokładn",
            "cierpliw", "kompetent", "zadowol", "dobr", "czyst", "pyszn", "smaczn", "pomocn", "fachow"]
NEGATIVE = ["odradza", "brud", "fataln", "okropn", "tragiczn", "masakr", "niemił", "nieprzyjem",
            "niekompetent", "brak", "smród", "zimn", "drogo", "chamsk", "gorzej", "najgorsz", "niestety"]
NEGATIONS = {"nie", "ani", "bez"}

app = Flask(__name__)
tfidf_model = joblib.load(TFIDF_MODEL_PATH)
transformer = pipeline("text-classification", model=TRANSFORMER_NAME, device=-1)

EXAMPLE_TEXT = "Nie było brudno, obsługa nie była niemiła."


def lexicon_result(text: str) -> dict:
    tokens = re.findall(r"[^\W\d_]+", text.lower())
    score = 0
    for i, token in enumerate(tokens):
        value = 1 if any(token.startswith(p) for p in POSITIVE) else -1 if any(token.startswith(n) for n in NEGATIVE) else 0
        if i > 0 and tokens[i - 1] in NEGATIONS:
            value = -value
        score += value
    label = "pozytywna" if score > 0 else "negatywna" if score < 0 else "neutralna"
    return {"label": label, "details": f"suma punktów: {score:+d}"}


def tfidf_result(text: str) -> dict:
    probabilities = dict(zip(tfidf_model.classes_, tfidf_model.predict_proba([text])[0]))
    label = max(probabilities, key=probabilities.get)
    return {"label": label, "details": ", ".join(f"{k} {v:.0%}" for k, v in probabilities.items())}


def transformer_result(text: str) -> dict:
    scores = {TRANSFORMER_LABELS[item["label"]]: item["score"]
              for item in transformer(text, top_k=None, truncation=True, max_length=512)}
    label = max(scores, key=scores.get)
    return {"label": label, "details": ", ".join(f"{k} {v:.0%}" for k, v in scores.items())}


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    results = []
    if text.strip():
        for name, function, description in [
            ("Słownik", lexicon_result, "ręczna lista słów, zmiana znaku po „nie”"),
            ("TF-IDF + regresja logistyczna", tfidf_result, "38 tys. wag, uczony na PolEmo"),
            ("Transformer HerBERT", transformer_result, "124 mln wag, gotowy model z Hugging Face"),
        ]:
            start = time.perf_counter()
            result = function(text)
            result.update(name=name, description=description, ms=(time.perf_counter() - start) * 1000)
            results.append(result)
    return render_template("index.html", text=text, results=results)


if __name__ == "__main__":
    app.run(debug=True)
