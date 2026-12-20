"""Eksplorator słów, krok 2: analogie (a : b = c : ?) i „które słowo nie pasuje”.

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
MODELS = {
    "spacy": load_pretrained_vectors(),
    "lektury": Word2Vec.load(str(BOOKS_MODEL_PATH)).wv,
}
MODEL_NAMES = {"spacy": "spaCy (pretrenowany)", "lektury": "Word2Vec z lektur"}


def missing_words(vectors: KeyedVectors, words: list[str]) -> list[str]:
    return [word for word in words if word not in vectors]


def analogy(vectors: KeyedVectors, a: str, b: str, c: str) -> dict:
    """a : b = c : ?  →  słowa najbliższe wektorowi b - a + c."""
    missing = missing_words(vectors, [a, b, c])
    if missing:
        return {"missing": missing}
    return {"answers": vectors.most_similar(positive=[b, c], negative=[a], topn=5)}


def odd_one_out(vectors: KeyedVectors, words: list[str]) -> dict:
    missing = missing_words(vectors, words)
    if missing:
        return {"missing": missing}
    if len(words) < 3:
        return {"error": "Podaj co najmniej 3 słowa."}
    return {"answer": vectors.doesnt_match(words)}


@app.route("/")
def index():
    model = request.args.get("model", "spacy")
    if model not in MODELS:
        model = "spacy"
    vectors = MODELS[model]
    a, b, c = (request.args.get(name, default).strip() for name, default in
               [("a", "mężczyzna"), ("b", "kobieta"), ("c", "król")])
    words_text = request.args.get("words", "kot pies koń stół")
    words = words_text.split()
    return render_template(
        "index.html",
        model=model, model_names=MODEL_NAMES,
        a=a, b=b, c=c, analogy_result=analogy(vectors, a, b, c),
        words_text=words_text, odd_result=odd_one_out(vectors, words),
    )


if __name__ == "__main__":
    app.run(debug=True)
