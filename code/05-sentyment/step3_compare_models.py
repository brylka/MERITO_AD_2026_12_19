"""Porównanie wariantów: reprezentacja tekstu, n-gramy, stop words, lematy i dwa klasyfikatory."""

import time
from pathlib import Path

import pandas as pd
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
LEMMAS_PATH = POLEMO_DIR / "reviews_lemmas.csv"  # plik z modułu 04, krok 6
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = sorted(STOP_WORDS - KEEP_FOR_SENTIMENT)
TEST_SENTENCE = "Nie polecam, lekarz był niemiły i spóźnił się godzinę."


def make_pipeline(vectorizer, classifier) -> Pipeline:
    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])


def variants() -> list[tuple[str, str, Pipeline]]:
    """(nazwa, kolumna z tekstem, model)"""
    lr = lambda: LogisticRegression(max_iter=1000)
    return [
        ("1. BoW, słowa", "sentence", make_pipeline(CountVectorizer(token_pattern=TOKEN_PATTERN), lr())),
        ("2. TF-IDF, słowa", "sentence", make_pipeline(TfidfVectorizer(token_pattern=TOKEN_PATTERN), lr())),
        ("3. TF-IDF, słowa + bigramy", "sentence",
         make_pipeline(TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2), lr())),
        ("4. jak 3 + stop words spaCy", "sentence",
         make_pipeline(TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2,
                                       stop_words=sorted(STOP_WORDS)), lr())),
        ("5. jak 3 + stop words bez „nie”", "sentence",
         make_pipeline(TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2,
                                       stop_words=CUSTOM_STOP_WORDS), lr())),
        ("6. jak 3, ale na lematach", "lemmas",
         make_pipeline(TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2), lr())),
        ("7. Naive Bayes, BoW + bigramy", "sentence",
         make_pipeline(CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2), MultinomialNB())),
    ]


def main() -> None:
    reviews = pd.read_csv(LEMMAS_PATH)  # zawiera oryginalne zdania, lematy i podział (split)
    reviews = reviews[reviews["target"].isin(BINARY_LABELS)].copy()
    reviews["label"] = reviews["target"].map(BINARY_LABELS)
    train, valid = reviews[reviews["split"] == "train"], reviews[reviews["split"] == "valid"]

    nlp = spacy.load("pl_core_news_md")
    test_inputs = {  # zdanie testowe w obu postaciach: jako tekst i jako lematy (jak w module 04)
        "sentence": TEST_SENTENCE,
        "lemmas": " ".join(t.lemma_.lower() for t in nlp(TEST_SENTENCE) if t.is_alpha),
    }

    rows = []
    for name, column, model in variants():
        start = time.perf_counter()
        model.fit(train[column], train["label"])
        predictions = model.predict(valid[column])
        negative_index = list(model.classes_).index("negatywna")
        negative_proba = model.predict_proba([test_inputs[column]])[0][negative_index]
        rows.append({
            "model": name,
            "features": len(model.named_steps["vectorizer"].vocabulary_),
            "accuracy": accuracy_score(valid["label"], predictions),
            "f1_macro": f1_score(valid["label"], predictions, average="macro"),
            "P(neg) dla „Nie polecam...”": negative_proba,
            "time_s": time.perf_counter() - start,
        })

    pd.set_option("display.width", 200)
    print(f"Liczba opinii: treningowe {len(train)}, walidacyjne {len(valid)}\n")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
