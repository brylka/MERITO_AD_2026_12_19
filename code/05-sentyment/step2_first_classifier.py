"""Pierwszy klasyfikator sentymentu: Bag of Words + regresja logistyczna w Pipeline."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
OUTPUT_DIR = PROJECT_DIR / "output"
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def load_binary(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def main() -> None:
    train, valid = load_binary("train"), load_binary("valid")
    print(f"Liczba opinii: treningowe {len(train)}, walidacyjne {len(valid)}")

    model = Pipeline([
        ("vectorizer", CountVectorizer(token_pattern=TOKEN_PATTERN)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(train["sentence"], train["label"])  # uczy wektoryzator (słownik) i klasyfikator

    predictions = model.predict(valid["sentence"])
    print(f"\nTrafność (accuracy) na zbiorze walidacyjnym: {accuracy_score(valid['label'], predictions):.3f}")
    print("\nRaport klasyfikacji:")
    print(classification_report(valid["label"], predictions, digits=3))

    print("Nowe opinie:")
    examples = ["Pani doktor bardzo miła i dokładna, polecam!",
                "Nie polecam, lekarz był niemiły i spóźnił się godzinę.",
                "Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza."]
    for text, label, proba in zip(examples, model.predict(examples), model.predict_proba(examples)):
        probabilities = ", ".join(f"{c}: {p:.2f}" for c, p in zip(model.classes_, proba))
        print(f"  [{label}] ({probabilities})  {text}")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(valid["label"], predictions, ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Przewidziana klasa")
    ax.set_ylabel("Prawdziwa klasa")
    ax.set_title("Macierz pomyłek (zbiór walidacyjny)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "confusion_binary.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'confusion_binary.png'}")
    plt.show()


if __name__ == "__main__":
    main()
