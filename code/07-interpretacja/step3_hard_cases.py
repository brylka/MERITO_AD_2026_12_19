"""Testy „pułapek”: te same trudne zdania oceniane przez TF-IDF (moduł 05) i transformer."""

from pathlib import Path

import joblib
import pandas as pd
from transformers import pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TRANSFORMER_NAME = "Voicelab/herbert-base-cased-sentiment"
TRANSFORMER_LABELS = {"positive": "pozytywna", "negative": "negatywna", "neutral": "neutralna"}

HARD_CASES = [
    ("negacja", "Nie polecam tego lekarza."),
    ("podwójna negacja", "Nie było brudno, obsługa nie była niemiła."),
    ("negacja z dystansem", "Nie mogę powiedzieć, żeby lekarz był miły."),
    ("ironia", "No pięknie, trzecia godzina w kolejce. Super organizacja!"),
    ("opinia mieszana", "Lekarz kompetentny, ale recepcja to porażka."),
    ("sam fakt", "Hotel znajduje się przy ulicy Długiej."),
    ("inna dziedzina", "Telefon szybko się rozładowuje."),
    ("bez polskich znaków", "Lekarz bardzo mily i dokladny, polecam."),
    ("literówki", "Nie polecam, lekaż niekompetętny."),
    ("dziedzina: lekarz", "Wizyta trwała 15 minut, zapłaciłem 200 zł."),
    ("dziedzina: hotel", "Pobyt trwał 2 noce, zapłaciłem 200 zł."),
    ("płeć: on", "Lekarz był bardzo stanowczy."),
    ("płeć: ona", "Lekarka była bardzo stanowcza."),
]


def main() -> None:
    tfidf = joblib.load(TFIDF_MODEL_PATH)
    transformer = pipeline("text-classification", model=TRANSFORMER_NAME, device=-1)
    texts = [text for _, text in HARD_CASES]

    tfidf_labels = tfidf.predict(texts)
    tfidf_probabilities = tfidf.predict_proba(texts).max(axis=1)
    transformer_outputs = transformer(texts)

    rows = []
    for (category, text), label, probability, output in zip(HARD_CASES, tfidf_labels, tfidf_probabilities,
                                                            transformer_outputs):
        rows.append({
            "przypadek": category,
            "TF-IDF": f"{label} {probability:.2f}",
            "transformer": f"{TRANSFORMER_LABELS[output['label']]} {output['score']:.2f}",
            "zdanie": text,
        })
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
