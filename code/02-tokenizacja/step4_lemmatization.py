"""Stemming a lematyzacja, części mowy i nazwy własne w spaCy."""

import time
from pathlib import Path

import spacy

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOK_PATH = PROJECT_DIR / "data" / "wolnelektury" / "pan-tadeusz.txt"

# (zdanie, sprawdzane słowo) – lematyzator działa najlepiej na całych zdaniach, nie na pojedynczych słowach
EXAMPLES = [
    ("Wróciłem do Litwy.", "Litwy"),
    ("Mieszkam na Litwie.", "Litwie"),
    ("Tęsknię za Litwą.", "Litwą"),
    ("Myślę o ojczyźnie.", "ojczyźnie"),
    ("Bronili ojczyzny.", "ojczyzny"),
    ("Ja jestem zmęczony.", "jestem"),
    ("Oni będą jutro.", "będą"),
    ("My byliśmy tam.", "byliśmy"),
    ("To lepszy hotel.", "lepszy"),
    ("To najlepsza klinika.", "najlepsza"),
    ("Ci ludzie pomogli.", "ludzie"),
    ("Rozmawiam z ludźmi.", "ludźmi"),
]


def naive_stem(word: str, length: int = 5) -> str:
    """Najprostszy „stemmer”: obcina słowo do pierwszych liter."""
    return word.lower()[:length]


def main() -> None:
    nlp = spacy.load("pl_core_news_md")

    print("Zdanie                 Forma       Stem (5 liter)  Lemat (spaCy)")
    for sentence, word in EXAMPLES:
        token = next(t for t in nlp(sentence) if t.text == word)
        print(f"{sentence:<22} {word:<11} {naive_stem(word):<15} {token.lemma_}")

    sentence = "Wczoraj doktor Nowak z Wrocławia bardzo szybko przyjęła moją chorą córkę."
    doc = nlp(sentence)
    print(f"\nZdanie: {sentence}")
    print("Token        Lemat        Część mowy  Stop word")
    for token in doc:
        print(f"{token.text:<12} {token.lemma_:<12} {token.pos_:<11} {token.is_stop}")
    print("Nazwy własne (NER):", [(ent.text, ent.label_) for ent in doc.ents])

    print("\nGdzie lematyzator się myli:")
    for text in ["Studenci kupili książki.", "Kupiłem nowe buty.", "Pisz do mnie."]:
        print(f"  {text:<26} → {' '.join(t.lemma_ for t in nlp(text))}")

    print(f"\nLematyzacja całego utworu: {BOOK_PATH.name}")
    paragraphs = BOOK_PATH.read_text(encoding="utf-8").split("\n\n")
    start = time.perf_counter()
    forms, lemmas = set(), set()
    # parser i NER nie są potrzebne do lematów, wyłączenie ich przyspiesza przetwarzanie
    for doc in nlp.pipe(paragraphs, disable=["parser", "ner"]):
        for token in doc:
            if token.is_alpha:
                forms.add(token.text.lower())
                lemmas.add(token.lemma_.lower())
    print(f"  czas: {time.perf_counter() - start:.1f} s")
    print(f"  różne formy słów: {len(forms):,}")
    print(f"  różne lematy:     {len(lemmas):,} ({len(lemmas) / len(forms) * 100:.0f}% słownika form)")


if __name__ == "__main__":
    main()
