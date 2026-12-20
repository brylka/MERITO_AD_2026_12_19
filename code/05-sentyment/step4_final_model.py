"""Model końcowy: trening, jednorazowa ocena na zbiorze testowym i zapis do pliku."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = sorted(STOP_WORDS - KEEP_FOR_SENTIMENT)


def load_binary(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def main() -> None:
    train, test = load_binary("train"), load_binary("test")

    model = Pipeline([
        ("vectorizer", TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2,
                                       stop_words=CUSTOM_STOP_WORDS)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(train["sentence"], train["label"])

    predictions = model.predict(test["sentence"])
    print(f"Zbiór testowy: {len(test)} opinii (model nie widział ich ani przy treningu, ani przy wyborze wariantu)")
    print(f"Trafność: {accuracy_score(test['label'], predictions):.3f}\n")
    print(classification_report(test["label"], predictions, digits=3))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model zapisany: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")

    loaded = joblib.load(MODEL_PATH)
    text = "Bardzo miły personel, czysto i cicho. Na pewno wrócimy!"
    print(f"\nTest wczytanego modelu: „{text}” → {loaded.predict([text])[0]} "
          f"(P = {loaded.predict_proba([text]).max():.2f})")


if __name__ == "__main__":
    main()
