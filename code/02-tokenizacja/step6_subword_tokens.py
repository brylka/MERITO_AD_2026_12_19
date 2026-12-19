"""Tokenizacja podwyrazowa (BPE): jak tekst dzielą duże modele językowe."""

import re
from pathlib import Path

import pandas as pd
import tiktoken

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

PARALLEL = [
    ("Lekarz był bardzo miły i pomocny.", "The doctor was very kind and helpful."),
    ("Nie polecam tego hotelu, pokój był brudny.", "I do not recommend this hotel, the room was dirty."),
    ("Najprzystojniejszymi mieszkańcami Wrocławia są krasnale.", "The most handsome residents of Wrocław are gnomes."),
]


def show_tokens(encoding: tiktoken.Encoding, text: str) -> None:
    pieces = [encoding.decode([token_id]) for token_id in encoding.encode(text)]
    words = len(text.split())
    print(f"  {len(pieces):>2} tokenów / {words} słów: " + "|".join(pieces))


def main() -> None:
    encoding = tiktoken.get_encoding("o200k_base")  # tokenizator modeli z rodziny GPT-4o
    print(f"Tokenizator: {encoding.name}, rozmiar słownika: {encoding.n_vocab:,} tokenów\n")

    print("Identyfikatory tokenów dla słowa „lekarz”:", encoding.encode("lekarz"))

    for polish, english in PARALLEL:
        print(f"\nPL: {polish}")
        show_tokens(encoding, polish)
        print(f"EN: {english}")
        show_tokens(encoding, english)

    print("\nRzadkie słowa dzielą się na kawałki, częste zostają w całości:")
    for word in ["dom", "szpital", "niepodległościowymi", "pielęgniarka", "przychodnia", "konstantynopolitańczykiem"]:
        pieces = [encoding.decode([t]) for t in encoding.encode(word)]
        print(f"  {word:<26} → {'|'.join(pieces)}")

    sample = pd.read_csv(TRAIN_PATH)["sentence"].head(500)
    words = sum(len(re.findall(r"\w+", text)) for text in sample)
    tokens = sum(len(encoding.encode(text)) for text in sample)
    print(f"\n500 opinii PolEmo: {words:,} słów → {tokens:,} tokenów BPE "
          f"({tokens / words:.2f} tokenu na słowo)")


if __name__ == "__main__":
    main()
