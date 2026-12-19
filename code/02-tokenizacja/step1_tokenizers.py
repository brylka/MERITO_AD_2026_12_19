"""Porównanie tokenizatorów: split, wyrażenia regularne, NLTK i spaCy."""

import re

import spacy
from nltk.tokenize import sent_tokenize, word_tokenize

TEXT = ("Dr. Kowalski przyjął mnie o godz. 10:30 w Warszawie, ale... nie polecam!!! "
        "Wizyta kosztowała 250 zł. Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.")


def show(name: str, tokens: list[str]) -> None:
    print(f"\n{name}\n   liczba tokenów: {len(tokens)}")
    print(" | ".join(tokens))


def main() -> None:
    print(f"Tekst:\n{TEXT}")

    print("\n=== Podział na słowa ===")
    show("1. str.split() – podział po spacjach", TEXT.split())
    show(r"2. re.findall(r'\w+') – ciągi liter i cyfr", re.findall(r"\w+", TEXT))
    show(r"3. re.findall(r'[^\W\d_]+') – tylko litery (moduł 01)", re.findall(r"[^\W\d_]+", TEXT))
    show("4. NLTK word_tokenize", word_tokenize(TEXT, language="polish"))

    nlp = spacy.load("pl_core_news_md")
    doc = nlp(TEXT)
    show("5. spaCy", [token.text for token in doc])

    print("\n=== Podział na zdania ===")
    print("\nWyrażenie regularne (po . ! ?):")
    for sentence in re.split(r"(?<=[.!?])\s+", TEXT):
        print(f"  - {sentence}")
    print("\nNLTK sent_tokenize:")
    for sentence in sent_tokenize(TEXT, language="polish"):
        print(f"  - {sentence}")
    print("\nspaCy (doc.sents):")
    for sentence in doc.sents:
        print(f"  - {sentence.text}")


if __name__ == "__main__":
    main()
