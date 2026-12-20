"""Porównanie CBOW i Skip-gram oraz wpływu szerokości okna kontekstu."""

import re
import time
from pathlib import Path

from gensim.models import Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
WORDS = ["dobry", "szabla", "pies", "zamek"]


def load_book_sentences() -> list[list[str]]:
    sentences = []
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        for fragment in re.split(r"[.!?…;:\n]+", path.read_text(encoding="utf-8")):
            tokens = re.findall(r"[^\W\d_]+", fragment.lower())
            if len(tokens) >= 3:
                sentences.append(tokens)
    return sentences


def main() -> None:
    sentences = load_book_sentences()
    variants = {
        "CBOW, okno 5": dict(sg=0, window=5),
        "Skip-gram, okno 5": dict(sg=1, window=5),
        "Skip-gram, okno 2": dict(sg=1, window=2),
        "Skip-gram, okno 10": dict(sg=1, window=10),
    }
    models = {}
    for name, params in variants.items():
        start = time.perf_counter()
        models[name] = Word2Vec(sentences, vector_size=100, min_count=5, epochs=10, workers=4, seed=42, **params)
        print(f"{name:<19} trening {time.perf_counter() - start:4.0f} s")

    for word in WORDS:
        print(f"\n„{word}”")
        for name, model in models.items():
            similar = [w for w, _ in model.wv.most_similar(word, topn=6)]
            print(f"  {name:<19} {', '.join(similar)}")


if __name__ == "__main__":
    main()
