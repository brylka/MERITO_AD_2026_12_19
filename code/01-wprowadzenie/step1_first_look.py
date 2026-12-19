"""Pierwsze spojrzenie na tekst: znaki, słowa, słownik i najczęstsze słowa."""

import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOK_PATH = PROJECT_DIR / "data" / "wolnelektury" / "pan-tadeusz.txt"


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    text = BOOK_PATH.read_text(encoding="utf-8")

    print(f"Plik: {BOOK_PATH.name}")
    print(f"Znaki: {len(text):,}")
    print(f"Linie: {len(text.splitlines()):,}")
    print("\nPierwsze niepuste linie:")
    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    print("\n".join(non_empty_lines[:6]))

    tokens = tokenize(text)
    vocabulary = set(tokens)
    print(f"\nTokeny (wszystkie wystąpienia słów): {len(tokens):,}")
    print(f"Typy (różne słowa, czyli słownik):   {len(vocabulary):,}")
    print(f"TTR (typy / tokeny):                  {len(vocabulary) / len(tokens):.3f}")
    print(f"\nPierwsze 15 tokenów: {tokens[:15]}")

    counts = Counter(tokens)
    print("\n20 najczęstszych słów:")
    for rank, (word, count) in enumerate(counts.most_common(20), start=1):
        share = count / len(tokens) * 100
        print(f"{rank:>3}. {word:<10} {count:>6}  ({share:.1f}% tekstu)")

    top20_share = sum(count for _, count in counts.most_common(20)) / len(tokens) * 100
    print(f"\n20 najczęstszych słów to {top20_share:.1f}% wszystkich tokenów.")

    hapaxes = [word for word, count in counts.items() if count == 1]
    print(f"Słowa, które wystąpiły tylko raz: {len(hapaxes):,} "
          f"({len(hapaxes) / len(vocabulary) * 100:.1f}% słownika), np. {hapaxes[:8]}")

    print("\nRóżne formy jednego słowa to dla komputera różne słowa:")
    for word in ["litwa", "litwy", "litwie", "litwo", "litwę"]:
        print(f"  {word:<7} {counts[word]:>4}")


if __name__ == "__main__":
    main()
