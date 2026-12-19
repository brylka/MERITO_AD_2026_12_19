"""Pobiera dane potrzebne na zajęciach do folderu data/ w katalogu projektu.

1. Korpus polskiej literatury z Wolnych Lektur (domena publiczna).
2. Zbiór opinii PolEmo 2.0-IN z etykietami sentymentu (licencja CC BY-SA 4.0).
3. Dane tokenizera NLTK (punkt_tab).
4. Słownik tokenizatora tiktoken (o200k_base), używany w module 02.

Skrypt można uruchamiać wielokrotnie: pliki już pobrane są pomijane.
"""

import csv
from pathlib import Path

import nltk
import requests
import tiktoken

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
BOOKS_DIR = DATA_DIR / "wolnelektury"
POLEMO_DIR = DATA_DIR / "polemo2"

BOOK_SLUGS = [
    "pan-tadeusz",
    "dziady-dziady-poema-dziady-czesc-iii",
    "lalka-tom-pierwszy",
    "lalka-tom-drugi",
    "quo-vadis",
    "ogniem-i-mieczem-tom-pierwszy",
    "ogniem-i-mieczem-tom-drugi",
    "potop-tom-pierwszy",
    "potop-tom-drugi",
    "potop-tom-trzeci",
    "krzyzacy-tom-pierwszy",
    "krzyzacy-tom-drugi",
    "w-pustyni-i-w-puszczy",
    "ziemia-obiecana-tom-pierwszy",
    "ziemia-obiecana-tom-drugi",
    "przedwiosnie",
    "nad-niemnem-tom-pierwszy",
    "nad-niemnem-tom-drugi",
]

BOOK_API_URL = "https://wolnelektury.pl/api/books/{slug}/"
BOOK_TXT_URL = "https://wolnelektury.pl/media/book/txt/{slug}.txt"
POLEMO_URL = "https://huggingface.co/datasets/allegro/klej-polemo2-in/resolve/main/{split}.csv"
FOOTER_MARK = "\n-----\n"  # od tej linii zaczyna się stopka Wolnych Lektur
TIMEOUT = 60


def download_text(url: str) -> str:
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text.replace("\r\n", "\n")  # jednolite końce linii


def split_footer(text: str) -> tuple[str, str]:
    """Oddziela treść utworu od stopki z informacją o licencji."""
    body, _, footer = text.partition(FOOTER_MARK)
    return body.strip() + "\n", footer


def download_books() -> None:
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    sources = []
    for slug in BOOK_SLUGS:
        info = requests.get(BOOK_API_URL.format(slug=slug), timeout=TIMEOUT).json()
        author = ", ".join(a["name"] for a in info["authors"])
        target = BOOKS_DIR / f"{slug}.txt"

        if target.exists():
            print(f"  [jest]    {target.name}")
            license_info = "domena publiczna"
        else:
            body, footer = split_footer(download_text(BOOK_TXT_URL.format(slug=slug)))
            if "domenie publicznej" in footer:
                license_info = "domena publiczna"
            else:
                license_info = "SPRAWDŹ LICENCJĘ"
                print(f"  UWAGA: {slug} – w stopce brak informacji o domenie publicznej")
            target.write_text(body, encoding="utf-8", newline="\n")
            print(f"  [pobrano] {target.name} ({len(body) // 1024} KB)")

        sources.append({
            "file": target.name,
            "author": author,
            "title": info["title"],
            "url": info["url"],
            "license": license_info,
        })

    with open(BOOKS_DIR / "sources.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sources[0]))
        writer.writeheader()
        writer.writerows(sources)


def download_polemo() -> None:
    POLEMO_DIR.mkdir(parents=True, exist_ok=True)
    for split in ["train", "valid", "test"]:
        target = POLEMO_DIR / f"{split}.csv"
        if target.exists():
            print(f"  [jest]    {target.name}")
            continue
        target.write_text(download_text(POLEMO_URL.format(split=split)), encoding="utf-8", newline="\n")
        print(f"  [pobrano] {target.name}")


def main() -> None:
    print(f"Folder danych: {DATA_DIR}")

    print("\n1. Korpus Wolnych Lektur")
    download_books()

    print("\n2. Opinie PolEmo 2.0-IN")
    download_polemo()

    print("\n3. Tokenizer NLTK (punkt_tab)")
    nltk.download("punkt_tab", quiet=True)
    print("  gotowe")

    print("\n4. Słownik tokenizatora tiktoken (o200k_base)")
    tiktoken.get_encoding("o200k_base")  # przy pierwszym użyciu pobiera plik i zapisuje go w pamięci podręcznej
    print("  gotowe")

    print("\nDane pobrane.")


if __name__ == "__main__":
    main()
