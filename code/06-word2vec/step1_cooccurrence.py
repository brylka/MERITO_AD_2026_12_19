"""Hipoteza dystrybucyjna na małym przykładzie: słowo opisane przez słowa z jego otoczenia."""

from collections import Counter

import numpy as np
import pandas as pd

SENTENCES = [
    "kot pije mleko w kuchni",
    "pies pije wodę w kuchni",
    "kot je karmę z miski",
    "pies je karmę z miski",
    "kot śpi na kanapie",
    "pies śpi na kanapie",
    "samochód stoi w garażu",
    "samochód jedzie po drodze",
    "rower stoi w garażu",
    "rower jedzie po drodze",
]
WINDOW = 2  # ile słów w lewo i w prawo uznajemy za kontekst


def cooccurrence_matrix(sentences: list[str], window: int) -> pd.DataFrame:
    """Dla każdego słowa liczy, ile razy inne słowa wystąpiły w jego oknie kontekstu."""
    counts: dict[str, Counter] = {}
    for sentence in sentences:
        tokens = sentence.split()
        for i, word in enumerate(tokens):
            context = tokens[max(0, i - window):i] + tokens[i + 1:i + 1 + window]
            counts.setdefault(word, Counter()).update(context)
    return pd.DataFrame(counts).fillna(0).astype(int).T.sort_index().sort_index(axis=1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    matrix = cooccurrence_matrix(SENTENCES, WINDOW)
    print(f"Macierz współwystąpień (okno ±{WINDOW}), wybrane wiersze i kolumny:")
    columns = ["pije", "je", "śpi", "mleko", "wodę", "karmę", "na", "stoi", "jedzie", "w", "po"]
    print(matrix.loc[["kot", "pies", "samochód", "rower"], columns])

    print(f"\nKażde słowo to wektor o długości {matrix.shape[1]} (tyle, ile różnych słów w korpusie).")
    print("Podobieństwo cosinusowe wektorów kontekstu:")
    for first, second in [("kot", "pies"), ("samochód", "rower"), ("kot", "samochód"), ("mleko", "wodę")]:
        print(f"  {first:>9} – {second:<9} {cosine(matrix.loc[first].values, matrix.loc[second].values):.2f}")

    print("\n„kot” i „pies” nie występują razem w żadnym zdaniu, ale mają podobne konteksty.")


if __name__ == "__main__":
    main()
