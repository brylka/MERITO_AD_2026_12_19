"""Lematyzuje wszystkie opinie PolEmo raz i zapisuje wynik do pliku, a potem szuka po lematach."""

import time
from pathlib import Path

import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
LEMMAS_PATH = POLEMO_DIR / "reviews_lemmas.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

QUERIES = ["brudny pokój", "brudne pokoje", "długo czekałam na wizytę"]


def lemmatize(nlp, texts: list[str]) -> list[str]:
    """Zamienia każdy tekst na ciąg lematów (małymi literami, bez interpunkcji i liczb)."""
    result = []
    for doc in nlp.pipe(texts, disable=["parser", "ner"], batch_size=64):
        result.append(" ".join(token.lemma_.lower() for token in doc if token.is_alpha))
    return result


def main() -> None:
    nlp = spacy.load("pl_core_news_md")

    if LEMMAS_PATH.exists():
        reviews = pd.read_csv(LEMMAS_PATH)
        print(f"Wczytano gotowe lematy z {LEMMAS_PATH.name}")
    else:
        parts = [pd.read_csv(POLEMO_DIR / f"{split}.csv").assign(split=split) for split in ["train", "valid", "test"]]
        reviews = pd.concat(parts, ignore_index=True)
        print(f"Lematyzuję {len(reviews):,} opinii (to potrwa 1–2 minuty, tylko za pierwszym razem)...")
        start = time.perf_counter()
        reviews["lemmas"] = lemmatize(nlp, reviews["sentence"].tolist())
        print(f"  gotowe w {time.perf_counter() - start:.0f} s")
        reviews.to_csv(LEMMAS_PATH, index=False)
        print(f"  zapisano: {LEMMAS_PATH}")

    print(f"\nPrzykład:\n  oryginał: {reviews['sentence'][1][:110]}...\n  lematy:   {reviews['lemmas'][1][:110]}...")

    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(reviews["lemmas"])
    print(f"\nIndeks lematów: {matrix.shape[1]:,} słów i bigramów (formy słów: ok. 108 tys.)")

    for query in QUERIES:
        query_lemmas = lemmatize(nlp, [query])[0]  # zapytanie przetwarzamy tak samo jak opinie
        scores = (matrix @ vectorizer.transform([query_lemmas]).T).toarray().ravel()
        print(f"\nZapytanie: „{query}” → lematy: „{query_lemmas}”")
        for index in scores.argsort()[::-1][:3]:
            print(f"  {scores[index]:.3f} {reviews['sentence'][index][:100]}...")


if __name__ == "__main__":
    main()
