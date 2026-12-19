"""Pierwsze spojrzenie na opinie PolEmo 2.0: etykiety, długości i słowa typowe dla opinii."""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
OUTPUT_DIR = PROJECT_DIR / "output"

LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}
MIN_COUNT = 30  # słowo musi wystąpić co najmniej tyle razy, żeby liczyć dla niego proporcje


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def count_words(texts: pd.Series) -> Counter:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    return counts


def main() -> None:
    reviews = pd.read_csv(TRAIN_PATH)
    reviews["label"] = reviews["target"].map(LABEL_NAMES)
    reviews["words"] = reviews["sentence"].apply(lambda text: len(tokenize(text)))

    print(f"Opinii w zbiorze treningowym: {len(reviews)}\n")
    summary = reviews.groupby("label").agg(
        reviews=("sentence", "count"),
        avg_words=("words", "mean"),
        median_words=("words", "median"),
    ).sort_values("reviews", ascending=False)
    summary["share_%"] = summary["reviews"] / len(reviews) * 100
    print(summary.round(1).to_string())

    print("\nPrzykładowe opinie (pierwsze 150 znaków):")
    for label in LABEL_NAMES.values():
        example = reviews[reviews["label"] == label].iloc[0]["sentence"]
        print(f"\n[{label}] {example[:150]}...")

    positive = count_words(reviews.loc[reviews["label"] == "pozytywna", "sentence"])
    negative = count_words(reviews.loc[reviews["label"] == "negatywna", "sentence"])

    print("\nNajczęstsze słowa:")
    print(f"  pozytywne: {[word for word, _ in positive.most_common(12)]}")
    print(f"  negatywne: {[word for word, _ in negative.most_common(12)]}")

    pos_total, neg_total = sum(positive.values()), sum(negative.values())
    ratios = {}
    for word in set(positive) | set(negative):
        if positive[word] + negative[word] >= MIN_COUNT:
            pos_share = (positive[word] + 1) / pos_total  # +1, żeby nie dzielić przez zero
            neg_share = (negative[word] + 1) / neg_total
            ratios[word] = pos_share / neg_share
    ranked = sorted(ratios, key=ratios.get)

    print(f"\nSłowa najbardziej typowe dla opinii (min. {MIN_COUNT} wystąpień):")
    print("  pozytywnych: " + ", ".join(f"{w} ({ratios[w]:.1f}×)" for w in reversed(ranked[-10:])))
    print("  negatywnych: " + ", ".join(f"{w} ({1 / ratios[w]:.1f}×)" for w in ranked[:10]))

    fig, (ax_counts, ax_len) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_counts.bar(summary.index, summary["reviews"], color="tab:blue")
    ax_counts.set_title("Liczba opinii w klasach")
    ax_counts.set_ylabel("Liczba opinii")
    order = list(summary.index)
    ax_len.boxplot([reviews.loc[reviews["label"] == label, "words"] for label in order],
                   tick_labels=order, showfliers=False)
    ax_len.set_title("Długość opinii (bez wartości odstających)")
    ax_len.set_ylabel("Liczba słów")
    fig.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "reviews_overview.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'reviews_overview.png'}")
    plt.show()


if __name__ == "__main__":
    main()
