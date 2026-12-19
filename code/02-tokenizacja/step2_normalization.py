"""Normalizacja tekstu: jak kolejne kroki zmieniają słownik opinii PolEmo."""

import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

POLISH_TO_ASCII = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def vocabulary_size(texts: list[str], tokenizer) -> int:
    vocabulary = set()
    for text in texts:
        vocabulary.update(tokenizer(text))
    return len(vocabulary)


def remove_polish_chars(text: str) -> str:
    return text.translate(POLISH_TO_ASCII)


def letters_only(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text)


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    steps = [
        ("1. podział po spacjach (split)", lambda t: t.split()),
        ("2. + małe litery (lower)", lambda t: t.lower().split()),
        ("3. + tylko litery (bez cyfr i interpunkcji)", lambda t: letters_only(t.lower())),
        ("4. + bez polskich znaków", lambda t: letters_only(remove_polish_chars(t.lower()))),
    ]
    print(f"Opinii: {len(texts)}\n")
    print("Krok normalizacji                              Rozmiar słownika")
    for name, tokenizer in steps:
        print(f"{name:<46} {vocabulary_size(texts, tokenizer):>10,}")

    counts = Counter(token for text in texts for token in letters_only(text.lower()))
    groups = defaultdict(list)
    for word in counts:
        groups[remove_polish_chars(word)].append(word)

    def show_groups(ascii_forms: list[str]) -> None:
        """Wypisuje, jakie zapisy (z liczbą wystąpień) połączyły się w daną formę bez polskich znaków."""
        for ascii_form in ascii_forms:
            forms = sorted(groups[ascii_form], key=counts.get, reverse=True)
            print(f"  {ascii_form:<10} ← " + ", ".join(f"{w} ({counts[w]})" for w in forms))

    print("\nUsunięcie polskich znaków łączy różne zapisy tego samego słowa:")
    show_groups(["sie", "podejscie", "pozniej", "dziekuje", "sniadanie"])

    print("\n...ale łączy też słowa, które znaczą coś innego:")
    show_groups(["zeby", "zle", "pan", "ja", "te"])


if __name__ == "__main__":
    main()
