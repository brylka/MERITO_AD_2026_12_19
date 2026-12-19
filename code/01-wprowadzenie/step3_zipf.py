"""Prawo Zipfa: częstość słowa jest odwrotnie proporcjonalna do jego miejsca w rankingu."""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    counts = Counter()
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        counts.update(tokenize(path.read_text(encoding="utf-8")))

    total = sum(counts.values())
    ranked = counts.most_common()
    print(f"Korpus: {total:,} tokenów, {len(ranked):,} różnych słów\n")

    print("Ranga  Słowo          Częstość   Ranga × częstość")
    for rank in [1, 2, 3, 10, 100, 1_000, 10_000, 100_000]:
        word, freq = ranked[rank - 1]
        print(f"{rank:>6}  {word:<12} {freq:>10,}   {rank * freq:>12,}")

    covered = 0
    for needed, (_, freq) in enumerate(ranked, start=1):
        covered += freq
        if covered >= total / 2:
            break
    print(f"\nPołowę wszystkich tokenów tworzy zaledwie {needed} najczęstszych słów "
          f"({needed / len(ranked) * 100:.2f}% słownika).")
    once = sum(1 for _, freq in ranked if freq == 1)
    print(f"Słów użytych tylko raz: {once:,} ({once / len(ranked) * 100:.1f}% słownika).")

    ranks = range(1, len(ranked) + 1)
    freqs = [freq for _, freq in ranked]
    # prawo Zipfa: f(r) = C / r; stałą C bierzemy jako medianę iloczynu ranga × częstość
    constant = np.median([r * f for r, f in zip(ranks, freqs)][9:10_000])
    ideal = [constant / r for r in ranks]
    print(f"Stała C (mediana ranga × częstość dla rang 10–10 000): {constant:,.0f}")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ranks, freqs, label="korpus Wolnych Lektur")
    ax.loglog(ranks, ideal, "--", label=f"prawo Zipfa: {constant:,.0f} / r")
    for rank in [1, 10, 100, 1_000]:
        word, freq = ranked[rank - 1]
        ax.annotate(word, (rank, freq), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Ranga słowa (skala logarytmiczna)")
    ax.set_ylabel("Liczba wystąpień (skala logarytmiczna)")
    ax.set_title("Prawo Zipfa w polskiej literaturze")
    ax.legend()
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "zipf.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'zipf.png'}")
    plt.show()


if __name__ == "__main__":
    main()
