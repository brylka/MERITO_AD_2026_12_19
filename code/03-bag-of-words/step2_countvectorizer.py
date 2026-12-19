"""Bag of Words w scikit-learn: CountVectorizer, wzorzec tokenów, nowe dokumenty i n-gramy."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
NAMES = ["D1", "D2", "D3", "D4"]


def show_matrix(vectorizer: CountVectorizer, matrix) -> None:
    frame = pd.DataFrame(matrix.toarray(), index=NAMES[:matrix.shape[0]],
                         columns=vectorizer.get_feature_names_out())
    print(frame.to_string())


def main() -> None:
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(DOCUMENTS)  # fit: buduje słownik, transform: tworzy wektory
    print(f"Typ wyniku: {type(matrix).__name__}, kształt: {matrix.shape}")
    print(f"Słownik (słowo → numer kolumny): {vectorizer.vocabulary_}\n")
    show_matrix(vectorizer, matrix)

    sentence = ["Lekarz z przychodni w Lesznie był miły i pomocny."]
    print(f"\nDomyślny wzorzec tokenów: {vectorizer.token_pattern}")
    print(f"Tokeny dla „{sentence[0]}”:")
    print(f"  domyślny wzorzec: {CountVectorizer().fit(sentence).get_feature_names_out()}")
    one_letter = CountVectorizer(token_pattern=r"(?u)\b\w+\b")  # \w+ zamiast \w\w+: także słowa 1-literowe
    print(f"  wzorzec \\b\\w+\\b:  {one_letter.fit(sentence).get_feature_names_out()}")

    new_document = ["Pani doktor nie była miła, wręcz niegrzeczna."]
    print(f"\nNowy dokument: {new_document[0]}")
    print("transform (słownik bez zmian, nowe słowa są pomijane):")
    print(f"  {vectorizer.transform(new_document).toarray()[0]}")

    bigrams = CountVectorizer(ngram_range=(1, 2))
    matrix = bigrams.fit_transform(DOCUMENTS[:2])
    print(f"\nUnigramy i bigramy, ngram_range=(1, 2), dokumenty D1 i D2 ({matrix.shape[1]} kolumn):")
    show_matrix(bigrams, matrix)

    custom_stop = CountVectorizer(stop_words=["był", "była", "pani"])
    matrix = custom_stop.fit_transform(DOCUMENTS)
    print("\nZ własną listą stop words (był, była, pani):")
    show_matrix(custom_stop, matrix)


if __name__ == "__main__":
    main()
