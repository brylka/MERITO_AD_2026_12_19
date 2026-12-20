"""Ocena sentymentu opinii, krok 1: wczytanie zapisanego modelu i przewidywanie.

Wymaga pliku models/sentiment_model.joblib – utwórz go skryptem 05-sentyment/step4_final_model.py.
"""

from pathlib import Path

import joblib
from flask import Flask, render_template, request

PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)  # model wczytujemy raz, przy starcie aplikacji

EXAMPLE_TEXT = "Pani doktor bardzo miła i dokładna, wszystko wyjaśniła. Polecam!"


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = None
    if text.strip():
        probabilities = model.predict_proba([text])[0]
        result = {
            "label": model.predict([text])[0],
            "probabilities": {label: p * 100 for label, p in zip(model.classes_, probabilities)},
        }
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
