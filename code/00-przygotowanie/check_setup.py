"""Sprawdza, czy środowisko jest gotowe do zajęć z NLP."""

import importlib
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REQUIRED_PACKAGES = [
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("gensim", "gensim"),
    ("spacy", "spacy"),
    ("nltk", "nltk"),
    ("flask", "flask"),
    ("joblib", "joblib"),
    ("requests", "requests"),
    ("tiktoken", "tiktoken"),
]

problems = []


def report(ok: bool, message: str) -> None:
    print(f"  [{'OK' if ok else 'BŁĄD'}] {message}")
    if not ok:
        problems.append(message)


def check_python() -> None:
    print("Python")
    py = sys.version_info
    report(py[:2] == (3, 12), f"wersja {py.major}.{py.minor}.{py.micro} (wymagany 3.12)")
    in_venv = sys.prefix != sys.base_prefix
    report(in_venv, f"środowisko wirtualne: {sys.prefix}")


def check_packages() -> None:
    print("\nPakiety")
    for module_name, package_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(module_name)
            report(True, f"{package_name} {version(package_name)}")
        except ImportError:
            report(False, f"{package_name} – brak, uruchom: pip install -r requirements.txt")


def check_spacy_model() -> None:
    print("\nModel spaCy dla języka polskiego")
    try:
        import spacy

        nlp = spacy.load("pl_core_news_md")
        doc = nlp("Lekarze przyjmowali pacjentów.")
        lemmas = " ".join(token.lemma_ for token in doc)
        report(True, f"pl_core_news_md: „{doc.text}” → „{lemmas}”")
    except (ImportError, OSError):
        report(False, "pl_core_news_md – brak modelu, uruchom: pip install -r requirements.txt")


def check_nltk_data() -> None:
    print("\nDane NLTK")
    try:
        from nltk.tokenize import word_tokenize

        tokens = word_tokenize("Ala ma kota.", language="polish")
        report(True, f"punkt_tab: {tokens}")
    except LookupError:
        report(False, "punkt_tab – brak, uruchom download_data.py")


def check_tiktoken() -> None:
    print("\nTokenizator tiktoken")
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        report(True, f"o200k_base: „lekarz” → {encoding.encode('lekarz')}")
    except Exception as error:  # brak pakietu albo brak sieci przy pierwszym pobraniu słownika
        report(False, f"o200k_base – {error}")


def check_data() -> None:
    print("\nDane")
    books = list((DATA_DIR / "wolnelektury").glob("*.txt"))
    size_mb = sum(book.stat().st_size for book in books) / 1024 / 1024
    report(len(books) >= 18, f"Wolne Lektury: {len(books)} plików, {size_mb:.1f} MB")

    for split in ["train", "valid", "test"]:
        path = DATA_DIR / "polemo2" / f"{split}.csv"
        if path.exists():
            rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
            report(True, f"PolEmo 2.0 {split}: {rows} opinii")
        else:
            report(False, f"PolEmo 2.0 {split} – brak pliku, uruchom download_data.py")


def main() -> None:
    check_python()
    check_packages()
    check_spacy_model()
    check_nltk_data()
    check_tiktoken()
    check_data()

    if problems:
        print(f"\nDo poprawienia: {len(problems)}. Zajrzyj do sekcji „Typowe problemy”.")
    else:
        print("\nWszystko gotowe!")


if __name__ == "__main__":
    main()
