"""Konkordancja: każde wystąpienie słowa razem z jego otoczeniem (tzw. KWIC, keyword in context)."""

import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"

QUERY = "ojczyzn"  # początek słowa: znajdzie ojczyzna, ojczyzny, ojczyznę...
CONTEXT = 40       # ile znaków pokazać z każdej strony
MAX_LINES = 12


def find_occurrences(text: str, prefix: str) -> list[re.Match]:
    pattern = re.compile(rf"\b{prefix}\w*", re.IGNORECASE)
    return list(pattern.finditer(text))


def show_in_context(text: str, match: re.Match) -> str:
    left = text[max(0, match.start() - CONTEXT):match.start()]
    right = text[match.end():match.end() + CONTEXT]
    left = " ".join(left.split())  # zamiana znaków nowej linii i wielu spacji na jedną spację
    right = " ".join(right.split())
    return f"{left:>{CONTEXT}} [{match.group()}] {right:<{CONTEXT}}"


def main() -> None:
    forms = Counter()
    per_book = Counter()
    lines = []

    for path in sorted(BOOKS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for match in find_occurrences(text, QUERY):
            forms[match.group().lower()] += 1
            per_book[path.stem] += 1
            if len(lines) < MAX_LINES:
                lines.append(f"{path.stem[:18]:<18} {show_in_context(text, match)}")

    print(f"Szukam słów zaczynających się od „{QUERY}”\n")
    print("\n".join(lines))

    print(f"\nZnalezione formy ({sum(forms.values())} wystąpień):")
    for form, count in forms.most_common():
        print(f"  {form:<14} {count:>4}")

    print("\nW których utworach:")
    for book, count in per_book.most_common():
        print(f"  {book:<38} {count:>4}")


if __name__ == "__main__":
    main()
