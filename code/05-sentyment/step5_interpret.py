"""Interpretacja modelu: wagi słów w regresji logistycznej i wkład słów w decyzję dla jednej opinii."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "output"
TOP_N = 15

EXAMPLES = [
    "Nie polecam, lekarz był niemiły i spóźnił się godzinę.",
    "Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.",
]


def explain(model, text: str, top_n: int = 6) -> None:
    """Wkład słowa = waga TF-IDF słowa w tej opinii × współczynnik słowa w modelu."""
    vectorizer, classifier = model.named_steps["vectorizer"], model.named_steps["classifier"]
    vector = vectorizer.transform([text])
    words = vectorizer.get_feature_names_out()
    contributions = {words[i]: value * classifier.coef_[0][i] for i, value in zip(vector.indices, vector.data)}
    total = sum(contributions.values()) + classifier.intercept_[0]

    probability = model.predict_proba([text])[0]
    print(f"\n„{text}”")
    print(f"  wynik: {model.predict([text])[0]}  (P(pozytywna) = {probability[1]:.2f})")
    print(f"  suma wkładów + wyraz wolny = {total:.2f}  (> 0 → pozytywna, < 0 → negatywna)")
    for word, value in sorted(contributions.items(), key=lambda item: -abs(item[1]))[:top_n]:
        print(f"    {value:+.2f}  {word}")


def main() -> None:
    model = joblib.load(MODEL_PATH)
    vectorizer, classifier = model.named_steps["vectorizer"], model.named_steps["classifier"]
    words = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]  # dodatnie → klasa „pozytywna” (classes_[1]), ujemne → „negatywna”
    print(f"Klasy modelu: {list(classifier.classes_)}; cech (słów i bigramów): {len(words):,}")

    order = np.argsort(coefficients)
    negative = [(words[i], coefficients[i]) for i in order[:TOP_N]]
    positive = [(words[i], coefficients[i]) for i in order[::-1][:TOP_N]]
    print(f"\n{TOP_N} cech najmocniej wskazujących opinię pozytywną:")
    print("  " + ", ".join(f"{w} ({c:+.2f})" for w, c in positive))
    print(f"\n{TOP_N} cech najmocniej wskazujących opinię negatywną:")
    print("  " + ", ".join(f"{w} ({c:+.2f})" for w, c in negative))

    for text in EXAMPLES:
        explain(model, text)

    fig, ax = plt.subplots(figsize=(8, 8))
    items = negative[::-1] + positive[::-1]
    ax.barh([w for w, _ in items], [c for _, c in items],
            color=["tab:red" if c < 0 else "tab:green" for _, c in items])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Współczynnik w regresji logistycznej")
    ax.set_title("Słowa i bigramy o największym wpływie na sentyment")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "sentiment_coefficients.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'sentiment_coefficients.png'}")
    plt.show()


if __name__ == "__main__":
    main()
