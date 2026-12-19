"""Podobieństwo utworów literackich w modelu Bag of Words: mapa ciepła."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def similarity_matrix(vectorizer: CountVectorizer, texts: list[str], labels: list[str]) -> pd.DataFrame:
    matrix = vectorizer.fit_transform(texts)
    return pd.DataFrame(cosine_similarity(matrix), index=labels, columns=labels)


def most_similar_pairs(similarity: pd.DataFrame, top_n: int = 5) -> list[tuple[str, str, float]]:
    pairs = []
    labels = list(similarity.index)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((labels[i], labels[j], similarity.iloc[i, j]))
    return sorted(pairs, key=lambda pair: -pair[2])[:top_n]


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    short_titles = [title.split(", czyli")[0] for title in sources["title"]]  # „Pan Tadeusz, czyli...” → „Pan Tadeusz”
    labels = [f"{i}. {title} ({author.split()[-1]})"
              for i, (title, author) in enumerate(zip(short_titles, sources["author"]), start=1)]

    variants = {
        "wszystkie słowa": CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000),
        "bez stop words": CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000,
                                          stop_words=sorted(STOP_WORDS)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, (name, vectorizer) in zip(axes, variants.items()):
        similarity = similarity_matrix(vectorizer, texts, labels)
        off_diagonal = similarity.values[~np.eye(len(labels), dtype=bool)]  # bez par „utwór sam ze sobą”
        print(f"\n{name}: podobieństwo od {off_diagonal.min():.3f} do {off_diagonal.max():.3f}")
        print("Najbardziej podobne pary:")
        for first, second, value in most_similar_pairs(similarity):
            print(f"  {value:.3f}  {first}  ↔  {second}")

        image = ax.imshow(similarity, cmap="viridis")
        numbers = [str(i) for i in range(1, len(labels) + 1)]
        ax.set_xticks(range(len(labels)), numbers, fontsize=8)  # na osi X tylko numery utworów
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else numbers, fontsize=8)
        ax.set_title(f"Podobieństwo cosinusowe BoW: {name}")
        fig.colorbar(image, ax=ax, shrink=0.7)

    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "books_similarity.png", dpi=110)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'books_similarity.png'}")
    plt.show()


if __name__ == "__main__":
    main()
