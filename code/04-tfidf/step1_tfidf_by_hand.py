"""TF-IDF policzony ręcznie krok po kroku i porównany z TfidfVectorizer."""

import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
NAMES = ["D1", "D2", "D3", "D4"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    tokenized = [tokenize(d) for d in DOCUMENTS]
    vocabulary = sorted({token for tokens in tokenized for token in tokens})
    n = len(DOCUMENTS)

    # TF (term frequency): ile razy słowo wystąpiło w dokumencie
    tf = pd.DataFrame([[tokens.count(word) for word in vocabulary] for tokens in tokenized],
                      index=NAMES, columns=vocabulary)
    print("1. TF – liczba wystąpień słowa w dokumencie:")
    print(tf.to_string())

    # DF (document frequency): w ilu dokumentach wystąpiło słowo
    df = (tf > 0).sum(axis=0)
    # IDF (inverse document frequency) w wersji scikit-learn: ln((1 + n) / (1 + df)) + 1
    idf = df.apply(lambda d: math.log((1 + n) / (1 + d)) + 1)
    print("\n2. DF i IDF:")
    print(pd.DataFrame({"df": df.astype(str), "idf": idf.round(4).astype(str)}).T.to_string())

    tfidf = tf * idf
    print("\n3. TF × IDF:")
    print(tfidf.round(3).to_string())

    # normalizacja L2: każdy wiersz dzielimy przez jego długość, żeby długość wektora wynosiła 1
    lengths = np.sqrt((tfidf ** 2).sum(axis=1))
    normalized = tfidf.div(lengths, axis=0)
    print("\n4. Po normalizacji L2 (wynik ręczny):")
    print(normalized.round(3).to_string())

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]+\b")
    sklearn_result = pd.DataFrame(vectorizer.fit_transform(DOCUMENTS).toarray(),
                                  index=NAMES, columns=vectorizer.get_feature_names_out())
    print("\n5. TfidfVectorizer:")
    print(sklearn_result.round(3).to_string())
    print(f"\nWyniki identyczne: {np.allclose(normalized.values, sklearn_result.values)}")

    print("\nNajważniejsze słowo w każdym dokumencie (największa waga TF-IDF):")
    for name in NAMES:
        row = sklearn_result.loc[name]
        print(f"  {name}: {row.idxmax():<7} ({row.max():.3f})   {DOCUMENTS[NAMES.index(name)]}")


if __name__ == "__main__":
    main()
