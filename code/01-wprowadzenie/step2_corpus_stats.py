"""Statystyki całego korpusu: porównanie utworów i autorów w tabeli pandas."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
SAMPLE_SIZE = 15_000  # tyle tokenów bierzemy z każdego utworu do porównania bogactwa słownictwa


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def split_sentences(text: str) -> list[str]:
    """Bardzo prosty podział na zdania: po kropce, wykrzykniku, pytajniku lub wielokropku."""
    sentences = re.split(r"[.!?…]+", text)
    return [s for s in sentences if tokenize(s)]


def describe_book(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    tokens = tokenize(text)
    sentences = split_sentences(text)
    return {
        "file": path.name,
        "tokens": len(tokens),
        "types": len(set(tokens)),
        "ttr": len(set(tokens)) / len(tokens),
        "sttr": len(set(tokens[:SAMPLE_SIZE])) / SAMPLE_SIZE,
        "avg_word_len": sum(len(t) for t in tokens) / len(tokens),
        "avg_sentence_len": len(tokens) / len(sentences),
    }


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    stats = pd.DataFrame([describe_book(BOOKS_DIR / name) for name in sources["file"]])
    books = sources[["file", "author", "title"]].merge(stats, on="file")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    columns = ["title", "tokens", "types", "ttr", "sttr", "avg_word_len", "avg_sentence_len"]
    print("Utwory (posortowane wg liczby tokenów):")
    print(books.sort_values("tokens", ascending=False)[columns].round(3).to_string(index=False))

    print(f"\nCały korpus: {books['tokens'].sum():,} tokenów")

    by_author = books.groupby("author").agg(
        books=("file", "count"),
        tokens=("tokens", "sum"),
        sttr=("sttr", "mean"),
        avg_sentence_len=("avg_sentence_len", "mean"),
    )
    print("\nAutorzy:")
    print(by_author.sort_values("sttr", ascending=False).round(3).to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    books.to_csv(OUTPUT_DIR / "corpus_stats.csv", index=False)

    plot_data = books.sort_values("sttr")
    authors = plot_data["author"].unique()
    colors = dict(zip(authors, plt.cm.tab10.colors))
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(plot_data["title"], plot_data["sttr"], color=[colors[a] for a in plot_data["author"]])
    ax.set_xlabel(f"Udział różnych słów wśród pierwszych {SAMPLE_SIZE} tokenów (STTR)")
    ax.set_title("Bogactwo słownictwa w utworach z korpusu")
    legend_items = [Patch(color=colors[author], label=author) for author in authors]
    ax.legend(handles=legend_items, title="Autor", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "corpus_sttr.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'corpus_sttr.png'}")
    plt.show()


if __name__ == "__main__":
    main()
