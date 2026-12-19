"""Podobieństwo cosinusowe: ręcznie, w scikit-learn i do wyszukiwania podobnych opinii."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = sorted(STOP_WORDS - KEEP_FOR_SENTIMENT)

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
QUERY = "Pokój był brudny, a obsługa niemiła. Nie polecam tego hotelu."
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(a, b) = (a · b) / (|a| · |b|)"""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def most_similar(vectorizer: CountVectorizer, reviews: pd.DataFrame, query: str, top_n: int = 3) -> None:
    matrix = vectorizer.fit_transform(reviews["sentence"])
    similarities = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    for index in similarities.argsort()[::-1][:top_n]:
        label = LABEL_NAMES[reviews.iloc[index]["target"]]
        print(f"  {similarities[index]:.3f} [{label}] {reviews.iloc[index]['sentence'][:110]}...")


def main() -> None:
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(DOCUMENTS).toarray()
    d1, d2, d3, d4 = matrix
    print("Ręcznie:")
    print(f"  D1 · D2 = {d1 @ d2},  |D1| = {np.linalg.norm(d1):.3f},  |D2| = {np.linalg.norm(d2):.3f}")
    print(f"  cos(D1, D2) = {cosine(d1, d2):.3f}")
    print(f"  cos(D1, D3) = {cosine(d1, d3):.3f}")
    print(f"  cos(D3, D4) = {cosine(d3, d4):.3f}")

    names = ["D1", "D2", "D3", "D4"]
    similarity = pd.DataFrame(cosine_similarity(matrix), index=names, columns=names)
    print("\nscikit-learn, cosine_similarity (wszystkie pary):")
    print(similarity.round(3).to_string())

    reviews = pd.read_csv(TRAIN_PATH)
    print(f"\nZapytanie: {QUERY}")

    print("\nNajbardziej podobne opinie, wszystkie słowa:")
    most_similar(CountVectorizer(token_pattern=TOKEN_PATTERN), reviews, QUERY)

    print("\nNajbardziej podobne opinie, bez stop words:")
    most_similar(CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words=CUSTOM_STOP_WORDS), reviews, QUERY)


if __name__ == "__main__":
    main()
