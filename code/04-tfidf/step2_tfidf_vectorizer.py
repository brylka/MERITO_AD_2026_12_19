"""TfidfVectorizer na opiniach PolEmo: wagi IDF, słowa kluczowe opinii i parametr sublinear_tf."""

import math
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
REVIEW_INDEX = 1  # numer opinii do analizy (wiersz w train.csv, liczony od 0)


def top_words(row, words, n: int = 10) -> str:
    """Zwraca n słów o największych wartościach w wierszu macierzy rzadkiej."""
    pairs = sorted(zip(row.indices, row.data), key=lambda pair: -pair[1])[:n]
    return ", ".join(f"{words[i]} ({value:.3g})" for i, value in pairs)


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)
    matrix = vectorizer.fit_transform(texts)
    words = vectorizer.get_feature_names_out()
    idf = pd.Series(vectorizer.idf_, index=words).sort_values()
    print(f"Macierz TF-IDF: {matrix.shape[0]} opinii × {matrix.shape[1]:,} słów (min_df=2)")
    print(f"\nNajniższe IDF (słowa w prawie każdej opinii):\n  " +
          ", ".join(f"{w} ({v:.2f})" for w, v in idf.head(12).items()))
    print("\nŚrednie IDF (słowa w części opinii):\n  " +
          ", ".join(f"{w} ({idf[w]:.2f})" for w in ["polecam", "hotel", "lekarz", "brudny", "odradzam", "przystanek"]))
    rarest = sorted(idf[idf == idf.max()].index)
    print(f"\nNajwyższe IDF: {idf.max():.2f} – ma je {len(rarest):,} słów obecnych w 2 opiniach, np. {rarest[:6]}")

    counts = CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)
    count_matrix = counts.fit_transform(texts)
    print(f"\nOpinia nr {REVIEW_INDEX}: {texts[REVIEW_INDEX][:200]}...")
    print(f"  Bag of Words (liczności): {top_words(count_matrix[REVIEW_INDEX], counts.get_feature_names_out())}")
    print(f"  TF-IDF:                   {top_words(matrix[REVIEW_INDEX], words)}")

    print("\nsublinear_tf=True zamienia liczbę wystąpień tf na 1 + ln(tf):")
    for tf in [1, 2, 5, 10, 50]:
        print(f"  tf = {tf:>2}  →  {1 + math.log(tf):.2f}")

    sublinear = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=2, sublinear_tf=True)
    sublinear_matrix = sublinear.fit_transform(texts)
    print(f"\nOpinia nr {REVIEW_INDEX}, TF-IDF z sublinear_tf=True:")
    print(f"  {top_words(sublinear_matrix[REVIEW_INDEX], sublinear.get_feature_names_out())}")


if __name__ == "__main__":
    main()
