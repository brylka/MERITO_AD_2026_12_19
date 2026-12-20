"""Podobieństwo, „niepasujące słowo” i analogie: model z lektur a wektory pretrenowane ze spaCy."""

from pathlib import Path

import spacy
from gensim.models import KeyedVectors, Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "word2vec_books.model"

PAIRS = [("kot", "pies"), ("kot", "stół"), ("dobry", "zły"), ("król", "królowa"), ("ojciec", "matka")]
ODD_ONE_OUT = [["kot", "pies", "koń", "stół"], ["oko", "ucho", "ręka", "miasto"], ["ojciec", "matka", "syn", "zamek"]]
# analogia a : b = c : ?  liczona jako  b - a + c
ANALOGIES = [
    ("mężczyzna", "kobieta", "król"),
    ("ojciec", "matka", "syn"),
    ("pan", "pani", "on"),
    ("dobry", "lepszy", "zły"),
    ("Polska", "Warszawa", "Francja"),
]


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory dołączone do modelu spaCy pl_core_news_md, zamienione na obiekt KeyedVectors z Gensim.

    spaCy przechowuje 20 000 różnych wektorów; pozostałe słowa (do 500 000) dzielą wektor
    z podobnym częstym słowem. Bierzemy tylko 20 000 słów, które mają własny wektor, i tylko słowa z liter.
    """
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


def show(name: str, vectors: KeyedVectors) -> None:
    print(f"\n=== {name}: {len(vectors):,} słów, wektory o długości {vectors.vector_size} ===")

    print("Podobieństwo par słów:")
    for first, second in PAIRS:
        if first in vectors and second in vectors:
            print(f"  {first:>9} – {second:<9} {vectors.similarity(first, second):.2f}")

    print("Które słowo nie pasuje?")
    for words in ODD_ONE_OUT:
        print(f"  {', '.join(words)} → {vectors.doesnt_match(words)}")

    print("Analogie (a : b = c : ?):")
    for a, b, c in ANALOGIES:
        if all(word in vectors for word in (a, b, c)):
            answers = vectors.most_similar(positive=[b, c], negative=[a], topn=3)
            print(f"  {a} : {b} = {c} : {', '.join(w for w, _ in answers)}")
        else:
            missing = [word for word in (a, b, c) if word not in vectors]
            print(f"  {a} : {b} = {c} : (brak w słowniku: {', '.join(missing)})")


def main() -> None:
    books = Word2Vec.load(str(MODEL_PATH)).wv  # z modelu bierzemy same wektory słów
    show("Word2Vec z lektur (step2)", books)
    show("Wektory pretrenowane spaCy", load_pretrained_vectors())


if __name__ == "__main__":
    main()
