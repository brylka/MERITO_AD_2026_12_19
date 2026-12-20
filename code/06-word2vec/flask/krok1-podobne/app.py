"""Eksplorator słów, krok 1: najbardziej podobne słowa w dwóch modelach.

Wymaga pliku models/word2vec_books.model – utwórz go skryptem 06-word2vec/step2_train_word2vec.py.
"""

from pathlib import Path

import spacy
from flask import Flask, render_template, request
from gensim.models import KeyedVectors, Word2Vec

PROJECT_DIR = Path(__file__).resolve().parents[3]
BOOKS_MODEL_PATH = PROJECT_DIR / "models" / "word2vec_books.model"


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory z pl_core_news_md (20 000 słów z własnym wektorem, tylko słowa z liter)."""
    nlp = spacy.load("pl_core_news_md")
    vectors = nlp.vocab.vectors
    words, rows = [], []
    for key, row in list(vectors.key2row.items())[:vectors.shape[0]]:
        word = nlp.vocab.strings[key]
        if word.isalpha():
            words.append(word)
            rows.append(row)
    keyed_vectors = KeyedVectors(vector_size=vectors.shape[1])
    keyed_vectors.add_vectors(words, vectors.data[rows])
    return keyed_vectors


app = Flask(__name__)
MODELS = {  # oba modele wczytujemy raz, przy starcie aplikacji
    "lektury": Word2Vec.load(str(BOOKS_MODEL_PATH)).wv,
    "spacy": load_pretrained_vectors(),
}
MODEL_NAMES = {"lektury": "Word2Vec z lektur", "spacy": "spaCy (pretrenowany)"}


def similar_words(vectors: KeyedVectors, word: str, top_n: int = 12) -> list[tuple[str, float]] | None:
    """Zwraca listę (słowo, podobieństwo) albo None, gdy słowa nie ma w słowniku."""
    if word not in vectors:
        return None
    return vectors.most_similar(word, topn=top_n)


@app.route("/")
def index():
    word = request.args.get("word", "król").strip()
    results = {name: similar_words(vectors, word) for name, vectors in MODELS.items()} if word else {}
    return render_template("index.html", word=word, results=results, model_names=MODEL_NAMES)


if __name__ == "__main__":
    app.run(debug=True)
