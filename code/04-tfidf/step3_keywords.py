"""Słowa kluczowe utworów: najczęstsze słowa (BoW) a słowa o największej wadze TF-IDF."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
TOP_N = 10


def top_words_per_document(matrix, words, n: int) -> list[list[str]]:
    result = []
    for row in matrix:
        order = row.toarray()[0].argsort()[::-1][:n]
        result.append([words[i] for i in order])
    return result


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    titles = [title.split(", czyli")[0] for title in sources["title"]]

    counts = CountVectorizer(token_pattern=TOKEN_PATTERN)
    count_top = top_words_per_document(counts.fit_transform(texts), counts.get_feature_names_out(), TOP_N)

    # bez listy stop words: TF-IDF sam obniża wagę słów obecnych we wszystkich utworach
    tfidf = TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True)
    tfidf_top = top_words_per_document(tfidf.fit_transform(texts), tfidf.get_feature_names_out(), TOP_N)

    for title, by_count, by_tfidf in zip(titles, count_top, tfidf_top):
        print(f"\n{title}")
        print(f"  najczęstsze: {', '.join(by_count)}")
        print(f"  TF-IDF:      {', '.join(by_tfidf)}")


if __name__ == "__main__":
    main()
