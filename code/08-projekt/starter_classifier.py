"""Szablon projektu klasyfikacji tekstu: dane → punkt odniesienia → TF-IDF + regresja logistyczna → analiza.

Przykład: rozpoznawanie autora po akapicie utworu z Wolnych Lektur.
Żeby użyć szablonu we własnym projekcie, zmień tylko funkcję load_data(): ma zwrócić DataFrame
z kolumnami „text” i „label”.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
MIN_WORDS = 40  # krótsze akapity (dialogi, tytuły) pomijamy


def load_data() -> pd.DataFrame:
    """Akapity utworów (oddzielone pustą linią) z autorem jako etykietą."""
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    rows = []
    for _, source in sources.iterrows():
        text = (BOOKS_DIR / source["file"]).read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if len(paragraph.split()) >= MIN_WORDS:
                rows.append({"text": paragraph.strip(), "label": source["author"], "title": source["title"]})
    return pd.DataFrame(rows)


def main() -> None:
    data = load_data()
    print(f"Liczba tekstów: {len(data)}")
    print(data["label"].value_counts().to_string(), "\n")

    # stratify: w obu częściach te same proporcje klas
    train, test = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=42)

    baseline = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    print(f"Punkt odniesienia (zawsze najczęstsza klasa): {accuracy_score(test['label'], baseline.predict(test['text'])):.3f}")

    model = Pipeline([
        ("vectorizer", TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True, min_df=2)),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])
    model.fit(train["text"], train["label"])
    predictions = model.predict(test["text"])
    print(f"TF-IDF + regresja logistyczna: {accuracy_score(test['label'], predictions):.3f}\n")
    print(classification_report(test["label"], predictions, digits=3, zero_division=0))

    words = model.named_steps["vectorizer"].get_feature_names_out()
    print("Słowa o największych wagach dla każdej klasy:")
    for label, coefficients in zip(model.classes_, model.named_steps["classifier"].coef_):
        top = np.argsort(coefficients)[::-1][:10]
        print(f"  {label}: {', '.join(words[i] for i in top)}")


if __name__ == "__main__":
    main()
