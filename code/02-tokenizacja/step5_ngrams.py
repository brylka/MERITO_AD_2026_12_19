"""N-gramy: pary i trójki kolejnych słów zachowują część kontekstu, np. negację."""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def ngrams(tokens: list[str], n: int) -> list[str]:
    """Zwraca n-gramy jako napisy, np. dla n=2: ['lekarz nie', 'nie był', ...]."""
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def is_informative(ngram: str) -> bool:
    """N-gram jest ciekawy, jeśli nie składa się wyłącznie ze stop words (wyjątek: „nie”)."""
    return any(word not in STOP_WORDS or word == "nie" for word in ngram.split())


def main() -> None:
    tokens = tokenize("Lekarz nie był miły i nie polecam.")
    for n in [1, 2, 3]:
        print(f"{n}-gramy: {ngrams(tokens, n)}")

    reviews = pd.read_csv(TRAIN_PATH)
    all_bigrams = Counter(bg for text in reviews["sentence"] for bg in ngrams(tokenize(text), 2))
    print(f"\nRóżnych bigramów w opiniach: {len(all_bigrams):,}")
    print("Najczęstsze bigramy (bez filtrowania):")
    print("  " + ", ".join(bg for bg, _ in all_bigrams.most_common(12)))

    bigrams_by_class = {}
    for label, name in [("__label__meta_plus_m", "pozytywne"), ("__label__meta_minus_m", "negatywne")]:
        texts = reviews.loc[reviews["target"] == label, "sentence"]
        bigrams_by_class[name] = Counter(bg for text in texts for bg in ngrams(tokenize(text), 2))

    for name, counts in bigrams_by_class.items():
        informative = Counter({bg: c for bg, c in counts.items() if is_informative(bg)})
        print(f"\nNajczęstsze bigramy z treścią, opinie {name}:")
        print("  " + ", ".join(f"{bg} ({c})" for bg, c in informative.most_common(15)))

    negative = bigrams_by_class["negatywne"]
    with_negation = Counter({bg: c for bg, c in negative.items() if bg.startswith("nie ")})
    print("\nBigramy z „nie”, opinie negatywne:")
    print("  " + ", ".join(f"{bg} ({c})" for bg, c in with_negation.most_common(15)))

    print("\nTo samo słowo „polecam” w różnych bigramach:")
    for bg in ["serdecznie polecam", "zdecydowanie polecam", "nie polecam"]:
        print(f"  {bg:<22} pozytywne: {bigrams_by_class['pozytywne'][bg]:>4}   "
              f"negatywne: {bigrams_by_class['negatywne'][bg]:>4}")

if __name__ == "__main__":
    main()
