"""Analiza błędów modelu dwuklasowego i trudniejsze zadanie: cztery klasy sentymentu."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "output"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def load(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data["label"] = data["target"].map(LABEL_NAMES)
    return data


def main() -> None:
    train, test = load("train"), load("test")
    model = joblib.load(MODEL_PATH)

    binary_test = test[test["label"].isin(["pozytywna", "negatywna"])].copy()
    binary_test["predicted"] = model.predict(binary_test["sentence"])
    binary_test["confidence"] = model.predict_proba(binary_test["sentence"]).max(axis=1)
    errors = binary_test[binary_test["predicted"] != binary_test["label"]]
    print(f"Model dwuklasowy: {len(errors)} błędów na {len(binary_test)} opiniach testowych")
    print("\nNajbardziej „pewne siebie” pomyłki:")
    for _, row in errors.sort_values("confidence", ascending=False).head(4).iterrows():
        print(f"\n  prawda: {row['label']}, model: {row['predicted']} (P = {row['confidence']:.2f})")
        print(f"  {row['sentence'][:260]}...")

    others = test[test["label"].isin(["neutralna", "niejednoznaczna"])]
    predicted_others = pd.Series(model.predict(others["sentence"])).value_counts().to_dict()
    print(f"\nCo model dwuklasowy mówi o {len(others)} opiniach neutralnych i niejednoznacznych: {predicted_others}")

    four_classes = clone(model)  # ten sam przepis (wektoryzator + klasyfikator), ale nienauczony
    four_classes.fit(train["sentence"], train["label"])
    predictions = four_classes.predict(test["sentence"])
    print(f"\nModel czteroklasowy, zbiór testowy (liczba opinii: {len(test)}): trafność {accuracy_score(test['label'], predictions):.3f}")
    print(classification_report(test["label"], predictions, digits=3))

    order = ["pozytywna", "negatywna", "neutralna", "niejednoznaczna"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(test["label"], predictions, labels=order, ax=ax,
                                            cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_xlabel("Przewidziana klasa")
    ax.set_ylabel("Prawdziwa klasa")
    ax.set_title("Macierz pomyłek: 4 klasy (zbiór testowy)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "confusion_four_classes.png", dpi=120)
    print(f"Wykres zapisany: {OUTPUT_DIR / 'confusion_four_classes.png'}")
    plt.show()


if __name__ == "__main__":
    main()
