"""Bag of Words od zera: słownik, wektory liczności i wektory binarne w czystym Pythonie."""

import re

import pandas as pd

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def build_vocabulary(documents: list[str]) -> list[str]:
    """Słownik: wszystkie różne słowa z korpusu, posortowane alfabetycznie."""
    words = set()
    for document in documents:
        words.update(tokenize(document))
    return sorted(words)


def vectorize(document: str, vocabulary: list[str], binary: bool = False) -> list[int]:
    """Wektor Bag of Words: dla każdego słowa ze słownika liczba jego wystąpień w dokumencie."""
    tokens = tokenize(document)
    vector = [tokens.count(word) for word in vocabulary]
    if binary:
        vector = [1 if count > 0 else 0 for count in vector]
    return vector


def main() -> None:
    vocabulary = build_vocabulary(DOCUMENTS)
    print(f"Słownik ({len(vocabulary)} słów): {vocabulary}\n")

    names = [f"D{i}" for i in range(1, len(DOCUMENTS) + 1)]
    for name, document in zip(names, DOCUMENTS):
        print(f"{name}: {document}")

    counts = pd.DataFrame([vectorize(d, vocabulary) for d in DOCUMENTS], index=names, columns=vocabulary)
    print("\nMacierz dokument–słowo (liczba wystąpień):")
    print(counts.to_string())

    binary = pd.DataFrame([vectorize(d, vocabulary, binary=True) for d in DOCUMENTS], index=names, columns=vocabulary)
    print("\nWersja binarna (czy słowo wystąpiło):")
    print(binary.to_string())

    new_document = "Pani doktor nie była miła, wręcz niegrzeczna."
    print(f"\nNowy dokument: {new_document}")
    print(f"Wektor: {vectorize(new_document, vocabulary)}")
    unknown = [t for t in tokenize(new_document) if t not in vocabulary]
    print(f"Słowa spoza słownika (pominięte): {unknown}")

    first, second = "Nie było drogo, było smacznie.", "Było drogo, nie było smacznie."
    print("\nBag of Words gubi kolejność słów:")
    print(f"  „{first}” → {sorted(tokenize(first))}")
    print(f"  „{second}” → {sorted(tokenize(second))}")
    print(f"  Te same wektory: {sorted(tokenize(first)) == sorted(tokenize(second))}")


if __name__ == "__main__":
    main()
