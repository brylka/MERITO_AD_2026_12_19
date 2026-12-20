"""Wyszukiwarka opinii, krok 1: TF-IDF na formach słów, wyniki z podświetleniem."""

import re
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from markupsafe import Markup, escape
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parents[3]  # app.py → krok1 → flask → 04-tfidf → projekt
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}

app = Flask(__name__)

# indeks budujemy raz, przy starcie aplikacji
reviews = pd.concat([pd.read_csv(POLEMO_DIR / f"{s}.csv") for s in ["train", "valid", "test"]], ignore_index=True)
reviews["label"] = reviews["target"].map(LABEL_NAMES)
vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
matrix = vectorizer.fit_transform(reviews["sentence"])


def highlight(text: str, words: set[str]) -> Markup:
    """Otacza znacznikiem <mark> słowa z zapytania. Tekst najpierw zabezpieczamy funkcją escape."""
    safe_text = str(escape(text))
    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    return Markup(pattern.sub(r"<mark>\1</mark>", safe_text)) if words else Markup(safe_text)


def search(query: str, top_n: int = 10) -> list[dict]:
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    query_words = {w for w in re.findall(TOKEN_PATTERN, query.lower())}
    results = []
    for index in scores.argsort()[::-1][:top_n]:
        if scores[index] == 0:
            break
        row = reviews.iloc[index]
        results.append({
            "score": scores[index],
            "label": row["label"],
            "text": highlight(row["sentence"], query_words),
        })
    return results


@app.route("/")
def index():
    query = request.args.get("q", "")
    results = search(query) if query.strip() else []
    return render_template("index.html", query=query, results=results, total=len(reviews))


if __name__ == "__main__":
    app.run(debug=True)
