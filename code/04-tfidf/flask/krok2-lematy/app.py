"""Wyszukiwarka opinii, krok 2: wyszukiwanie po lematach i filtr sentymentu.

Wymaga pliku data/polemo2/reviews_lemmas.csv – utwórz go skryptem 04-tfidf/step6_lemmatize_reviews.py.
"""

from pathlib import Path

import pandas as pd
import spacy
from flask import Flask, render_template, request
from markupsafe import Markup, escape
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parents[3]
LEMMAS_PATH = PROJECT_DIR / "data" / "polemo2" / "reviews_lemmas.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}

app = Flask(__name__)
nlp = spacy.load("pl_core_news_md")

reviews = pd.read_csv(LEMMAS_PATH)
reviews["label"] = reviews["target"].map(LABEL_NAMES)
vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
matrix = vectorizer.fit_transform(reviews["lemmas"])


def lemmatize(text: str) -> str:
    return " ".join(token.lemma_.lower() for token in nlp(text) if token.is_alpha)


def highlight(text: str, query_lemmas: set[str]) -> Markup:
    """Podświetla słowa, których lemat występuje w zapytaniu (np. „pokoje” dla zapytania „pokój”)."""
    parts = []
    for token in nlp(text):
        piece = str(escape(token.text))
        if token.is_alpha and token.lemma_.lower() in query_lemmas:
            piece = f"<mark>{piece}</mark>"
        parts.append(piece + token.whitespace_)
    return Markup("".join(parts))


def search(query: str, label: str, top_n: int = 10) -> tuple[str, list[dict]]:
    query_lemmas = lemmatize(query)
    scores = (matrix @ vectorizer.transform([query_lemmas]).T).toarray().ravel()
    results = []
    for index in scores.argsort()[::-1]:
        if scores[index] == 0 or len(results) == top_n:
            break
        row = reviews.iloc[index]
        if label and row["label"] != label:
            continue
        results.append({
            "score": scores[index],
            "label": row["label"],
            "text": highlight(row["sentence"], set(query_lemmas.split())),
        })
    return query_lemmas, results


@app.route("/")
def index():
    query = request.args.get("q", "")
    label = request.args.get("label", "")
    query_lemmas, results = search(query, label) if query.strip() else ("", [])
    return render_template("index.html", query=query, label=label, labels=LABEL_NAMES.values(),
                           query_lemmas=query_lemmas, results=results, total=len(reviews))


if __name__ == "__main__":
    app.run(debug=True)
