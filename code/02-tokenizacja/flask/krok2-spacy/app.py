"""Analizator tekstu, krok 2: lematy, części mowy, stop words i nazwy własne ze spaCy."""

from collections import Counter

import spacy
from flask import Flask, render_template, request
from spacy.lang.pl.stop_words import STOP_WORDS

app = Flask(__name__)
nlp = spacy.load("pl_core_news_md")  # wczytujemy model raz, przy starcie aplikacji

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = STOP_WORDS - KEEP_FOR_SENTIMENT

EXAMPLE_TEXT = ("Pani doktor Nowak z Wrocławia była bardzo miła i cierpliwa. Wizyta trwała pół godziny, "
                "a lekarka wszystko dokładnie wyjaśniła. Byłam już u wielu lekarzy, ale takiej "
                "lekarki nie spotkałam. Polecam!")


def analyze(text: str, use_lemmas: bool, remove_stop_words: bool) -> dict:
    doc = nlp(text)
    rows = []
    words = []
    for token in doc:
        is_stop = token.text.lower() in CUSTOM_STOP_WORDS
        rows.append({
            "text": token.text,
            "lemma": token.lemma_,
            "pos": token.pos_,
            "is_stop": is_stop,
            "entity": token.ent_type_,
        })
        if not token.is_alpha or (remove_stop_words and is_stop):
            continue
        words.append(token.lemma_.lower() if use_lemmas else token.text.lower())

    return {
        "rows": rows,
        "word_count": len(words),
        "type_count": len(set(words)),
        "top_words": Counter(words).most_common(10),
        "entities": [(ent.text, ent.label_) for ent in doc.ents],
        "sentences": [sentence.text for sentence in doc.sents],
    }


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    use_lemmas = request.args.get("lemmas") == "on"
    remove_stop_words = request.args.get("stop") == "on"
    result = analyze(text, use_lemmas, remove_stop_words) if text.strip() else None
    return render_template("index.html", text=text, result=result,
                           use_lemmas=use_lemmas, remove_stop_words=remove_stop_words)


if __name__ == "__main__":
    app.run(debug=True)
