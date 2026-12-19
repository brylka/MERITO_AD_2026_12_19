"""Analizator tekstu, krok 1: tokeny, statystyki i najczęstsze słowa."""

import re
from collections import Counter

from flask import Flask, render_template, request

app = Flask(__name__)

EXAMPLE_TEXT = ("Pani doktor była bardzo miła i cierpliwa. Wizyta trwała pół godziny, "
                "a pani doktor wszystko dokładnie wyjaśniła. Polecam!")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def analyze(text: str) -> dict:
    tokens = tokenize(text)
    types = set(tokens)
    return {
        "characters": len(text),
        "tokens": tokens,
        "token_count": len(tokens),
        "type_count": len(types),
        "ttr": len(types) / len(tokens) if tokens else 0,
        "top_words": Counter(tokens).most_common(10),
    }


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = analyze(text) if text.strip() else None
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
