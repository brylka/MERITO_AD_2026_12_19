"""Stop words: gotowa lista spaCy, jej wpływ na opinie i pułapka negacji."""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

# słowa z listy spaCy, które w analizie sentymentu niosą znaczenie
KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = STOP_WORDS - KEEP_FOR_SENTIMENT


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def remove_stop_words(tokens: list[str], stop_words: set[str]) -> list[str]:
    return [token for token in tokens if token not in stop_words]


def main() -> None:
    print(f"Lista stop words spaCy dla języka polskiego: {len(STOP_WORDS)} słów")
    print(f"Przykłady: {sorted(STOP_WORDS)[:25]}")
    print("\nCzy na liście są słowa ważne dla sentymentu?")
    for word in sorted(KEEP_FOR_SENTIMENT):
        print(f"  {word:<7} {'TAK' if word in STOP_WORDS else 'nie'}")

    reviews = pd.read_csv(TRAIN_PATH)
    all_tokens = [token for text in reviews["sentence"] for token in tokenize(text)]
    without_stop = remove_stop_words(all_tokens, STOP_WORDS)
    print(f"\nTokeny w opiniach: {len(all_tokens):,}, po usunięciu stop words: {len(without_stop):,} "
          f"({len(without_stop) / len(all_tokens) * 100:.0f}%)")

    for label, name in [("__label__meta_plus_m", "pozytywne"), ("__label__meta_minus_m", "negatywne")]:
        texts = reviews.loc[reviews["target"] == label, "sentence"]
        counts = Counter(t for text in texts for t in remove_stop_words(tokenize(text), STOP_WORDS))
        print(f"\nNajczęstsze słowa bez stop words, opinie {name}:")
        print("  " + ", ".join(word for word, _ in counts.most_common(15)))

    print("\nPułapka negacji:")
    for sentence in ["Lekarz był bardzo miły.", "Lekarz nie był miły.", "Nie polecam, nic nie pomógł."]:
        tokens = tokenize(sentence)
        print(f"  {sentence}")
        print(f"    lista spaCy:      {remove_stop_words(tokens, STOP_WORDS)}")
        print(f"    lista poprawiona: {remove_stop_words(tokens, CUSTOM_STOP_WORDS)}")


if __name__ == "__main__":
    main()
