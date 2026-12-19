"""Bag of Words dla wszystkich opinii: macierz rzadka i ograniczanie słownika."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"  # słowa z liter, także 1-literowe (jak w modułach 01 i 02)


def describe(name: str, vectorizer: CountVectorizer, texts: list[str]) -> dict:
    matrix = vectorizer.fit_transform(texts)
    rows, columns = matrix.shape
    return {
        "settings": name,
        "columns": columns,
        "non_zero": matrix.nnz,
        "density_%": matrix.nnz / (rows * columns) * 100,
        "dense_MB": rows * columns * 8 / 1024 ** 2,  # 8 bajtów na liczbę int64
        "sparse_MB": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 1024 ** 2,
    }


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    vectorizer = CountVectorizer(token_pattern=TOKEN_PATTERN)
    matrix = vectorizer.fit_transform(texts)
    print(f"Macierz: {matrix.shape[0]} opinii × {matrix.shape[1]:,} słów")
    print(f"Niezerowych komórek: {matrix.nnz:,}")

    first = matrix[0]  # wiersz pierwszej opinii, nadal w formacie rzadkim
    words = vectorizer.get_feature_names_out()
    print(f"\nPierwsza opinia: {texts[0][:90]}...")
    print(f"Niezerowe pozycje w wektorze: {first.nnz} z {matrix.shape[1]:,}")
    pairs = sorted(zip(first.indices, first.data), key=lambda pair: -pair[1])[:8]
    print("Najczęstsze słowa w tej opinii: " + ", ".join(f"{words[i]} ({count})" for i, count in pairs))

    settings = [
        ("bez ograniczeń", CountVectorizer(token_pattern=TOKEN_PATTERN)),
        ("min_df=2", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)),
        ("min_df=5", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=5)),
        ("min_df=5, max_df=0.5", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=5, max_df=0.5)),
        ("max_features=5000", CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000)),
        ("ngram_range=(1, 2)", CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2))),
        ("ngram_range=(1, 2), min_df=5", CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=5)),
    ]
    table = pd.DataFrame([describe(name, v, texts) for name, v in settings])
    print("\nWpływ ustawień na rozmiar macierzy:")
    print(table.round(3).to_string(index=False))

    # częstość dokumentowa (document frequency): w ilu opiniach wystąpiło słowo
    document_frequency = (matrix > 0).sum(axis=0).A1 / matrix.shape[0]
    removed = [(words[i], document_frequency[i]) for i in document_frequency.argsort()[::-1] if document_frequency[i] > 0.5]
    print("\nSłowa usunięte przez max_df=0.5 (występują w ponad połowie opinii):")
    print("  " + ", ".join(f"{word} ({share:.0%})" for word, share in removed))


if __name__ == "__main__":
    main()
