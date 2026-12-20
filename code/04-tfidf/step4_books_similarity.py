"""Podobieństwo utworów: Bag of Words a TF-IDF, w obu przypadkach bez listy stop words."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    short_titles = [title.split(", czyli")[0] for title in sources["title"]]
    labels = [f"{i}. {title} ({author.split()[-1]})"
              for i, (title, author) in enumerate(zip(short_titles, sources["author"]), start=1)]
    numbers = [str(i) for i in range(1, len(labels) + 1)]
    off_diagonal = ~np.eye(len(labels), dtype=bool)

    variants = {
        "Bag of Words": CountVectorizer(token_pattern=TOKEN_PATTERN),
        "TF-IDF": TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True),
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, (name, vectorizer) in zip(axes, variants.items()):
        similarity = cosine_similarity(vectorizer.fit_transform(texts))
        values = similarity[off_diagonal]
        print(f"{name}: podobieństwo par od {values.min():.3f} do {values.max():.3f}, średnio {values.mean():.3f}")

        # dla każdego utworu: najbardziej podobny inny utwór
        np.fill_diagonal(similarity, 0)
        for i in [0, 4, 12, 15]:
            j = similarity[i].argmax()
            print(f"    {short_titles[i]:<22} → {short_titles[j]} ({similarity[i, j]:.3f})")
        np.fill_diagonal(similarity, 1)

        image = ax.imshow(similarity, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), numbers, fontsize=8)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else numbers, fontsize=8)
        ax.set_title(f"Podobieństwo cosinusowe: {name} (wszystkie słowa)")
        fig.colorbar(image, ax=ax, shrink=0.7)

    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "books_similarity_tfidf.png", dpi=110)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'books_similarity_tfidf.png'}")
    plt.show()


if __name__ == "__main__":
    main()
