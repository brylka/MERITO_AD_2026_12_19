"""Trening Word2Vec (Gensim) na 18 utworach z Wolnych Lektur i zapis modelu."""

import re
import time
from pathlib import Path

from gensim.models import Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "word2vec_books.model"
WORDS = ["król", "kobieta", "dobry", "koń", "wokulski", "zbyszko"]


def load_book_sentences() -> list[list[str]]:
    """Dzieli utwory na zdania (po . ! ? … ; : i końcu linii) i zdania na słowa małymi literami."""
    sentences = []
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        for fragment in re.split(r"[.!?…;:\n]+", path.read_text(encoding="utf-8")):
            tokens = re.findall(r"[^\W\d_]+", fragment.lower())
            if len(tokens) >= 3:  # pomijamy tytuły rozdziałów i bardzo krótkie fragmenty
                sentences.append(tokens)
    return sentences


def main() -> None:
    sentences = load_book_sentences()
    print(f"Zdania: {len(sentences):,}, słowa: {sum(len(s) for s in sentences):,}")
    print(f"Przykład: {sentences[1000]}")

    start = time.perf_counter()
    model = Word2Vec(
        sentences,
        vector_size=100,  # długość wektora słowa
        window=5,         # kontekst: 5 słów w lewo i 5 w prawo
        min_count=5,      # pomijamy słowa występujące rzadziej niż 5 razy
        sg=0,             # 0 = CBOW, 1 = Skip-gram
        epochs=10,        # ile razy przechodzimy przez cały korpus
        workers=4,        # liczba wątków procesora
        seed=42,
    )
    print(f"Trening: {time.perf_counter() - start:.0f} s, słów w słowniku: {len(model.wv):,}")

    vector = model.wv["król"]
    print(f"\nWektor słowa „król”: {len(vector)} liczb, pierwsze 6: {vector[:6].round(2)}")

    print("\nNajbardziej podobne słowa (podobieństwo cosinusowe):")
    for word in WORDS:
        similar = model.wv.most_similar(word, topn=6)
        print(f"  {word:>9}: " + ", ".join(f"{w} {s:.2f}" for w, s in similar))

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"\nModel zapisany: {MODEL_PATH}")


if __name__ == "__main__":
    main()
