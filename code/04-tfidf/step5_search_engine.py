"""Mini-wyszukiwarka opinii: TF-IDF + podobieństwo cosinusowe zapytania do każdej opinii."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

QUERIES = [
    "brudny pokój",
    "brudne pokoje",
    "długo czekałam na wizytę",
    "lekarz z powołaniem",
    "basen i sauna",
]
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def load_reviews() -> pd.DataFrame:
    """Wczytuje wszystkie opinie (train, valid, test) do jednej tabeli."""
    parts = [pd.read_csv(POLEMO_DIR / f"{split}.csv") for split in ["train", "valid", "test"]]
    reviews = pd.concat(parts, ignore_index=True)
    reviews["label"] = reviews["target"].map(LABEL_NAMES)
    return reviews


def search(query: str, vectorizer: TfidfVectorizer, matrix, top_n: int = 3) -> list[tuple[int, float]]:
    query_vector = vectorizer.transform([query])
    # wektory TF-IDF mają długość 1 (normalizacja L2), więc iloczyn skalarny = podobieństwo cosinusowe
    scores = (matrix @ query_vector.T).toarray().ravel()
    best = scores.argsort()[::-1][:top_n]
    return [(int(i), float(scores[i])) for i in best if scores[i] > 0]


def main() -> None:
    reviews = load_reviews()
    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(reviews["sentence"])
    print(f"Indeks: {matrix.shape[0]:,} opinii, {matrix.shape[1]:,} słów i bigramów")

    for query in QUERIES:
        known = [t for t in vectorizer.build_analyzer()(query) if t in vectorizer.vocabulary_]
        print(f"\nZapytanie: „{query}”   (terminy w słowniku: {known})")
        results = search(query, vectorizer, matrix)
        if not results:
            print("  brak wyników")
        for index, score in results:
            row = reviews.iloc[index]
            print(f"  {score:.3f} [{row['label']}] {row['sentence'][:100]}...")


if __name__ == "__main__":
    main()
