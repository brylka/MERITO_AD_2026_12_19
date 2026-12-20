"""Porównanie czterech podejść na tym samym zbiorze testowym: BoW, TF-IDF, Word2Vec i transformer."""

import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from transformers import pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
OUTPUT_DIR = PROJECT_DIR / "output"
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"  # moduł 05, krok 4
TRANSFORMER_CACHE = OUTPUT_DIR / "transformer_predictions.csv"
TRANSFORMER_NAME = "Voicelab/herbert-base-cased-sentiment"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}
TRANSFORMER_LABELS = {"positive": "pozytywna", "negative": "negatywna", "neutral": "neutralna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def load(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data["label"] = data["target"].map(LABEL_NAMES)
    return data


def document_vectors(vectors, texts) -> np.ndarray:
    result = []
    for text in texts:
        known = [word for word in tokenize(text) if word in vectors]
        result.append(np.mean(vectors[known], axis=0) if known else np.zeros(vectors.vector_size))
    return np.array(result)


def transformer_predictions(texts: pd.Series) -> list[str]:
    """Przewidywania transformera; zapisujemy je do pliku, bo na CPU liczą się 1–3 minuty."""
    if TRANSFORMER_CACHE.exists():
        cached = pd.read_csv(TRANSFORMER_CACHE)
        if cached["sentence"].tolist() == texts.tolist():
            print("  (wczytano zapisane przewidywania transformera)")
            return cached["predicted"].tolist()
    classifier = pipeline("text-classification", model=TRANSFORMER_NAME, device=-1)
    start = time.perf_counter()
    # truncation: transformer przyjmuje najwyżej 512 tokenów, dłuższe opinie są przycinane
    outputs = classifier(texts.tolist(), batch_size=16, truncation=True, max_length=512)
    seconds = time.perf_counter() - start
    predicted = [TRANSFORMER_LABELS[o["label"]] for o in outputs]
    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"sentence": texts, "predicted": predicted}).to_csv(TRANSFORMER_CACHE, index=False)
    print(f"  transformer: liczba opinii {len(texts)}, czas {seconds:.0f} s")
    return predicted


def main() -> None:
    train, test = load("train"), load("test")
    binary_train = train[train["label"].isin(["pozytywna", "negatywna"])]
    binary_test = test[test["label"].isin(["pozytywna", "negatywna"])]
    print(f"Zbiór testowy: {len(binary_test)} opinii pozytywnych i negatywnych\n")

    print("Uczenie i przewidywanie...")
    results = {}

    bow = Pipeline([("vectorizer", CountVectorizer(token_pattern=TOKEN_PATTERN)),
                    ("classifier", LogisticRegression(max_iter=1000))])
    bow.fit(binary_train["sentence"], binary_train["label"])
    results["1. Bag of Words + LR"] = (bow.predict(binary_test["sentence"]),
                                       f"{len(bow.named_steps['vectorizer'].vocabulary_):,} wag")

    tfidf = joblib.load(TFIDF_MODEL_PATH)
    results["2. TF-IDF + bigramy + LR (moduł 05)"] = (tfidf.predict(binary_test["sentence"]),
                                                      f"{len(tfidf.named_steps['vectorizer'].vocabulary_):,} wag")

    word2vec = Word2Vec([tokenize(t) for t in train["sentence"]],
                        vector_size=100, window=5, min_count=3, sg=1, epochs=20, workers=4, seed=42)
    w2v_classifier = LogisticRegression(max_iter=1000)
    w2v_classifier.fit(document_vectors(word2vec.wv, binary_train["sentence"]), binary_train["label"])
    results["3. średni wektor Word2Vec + LR"] = (
        w2v_classifier.predict(document_vectors(word2vec.wv, binary_test["sentence"])),
        f"{len(word2vec.wv) * 100:,} + 100 wag")

    predicted = transformer_predictions(test["sentence"])
    test = test.assign(transformer=predicted)
    transformer_binary = test.loc[binary_test.index, "transformer"]
    results["4. transformer HerBERT (gotowy)"] = (transformer_binary.values, f"{124_445_187:,} wag")

    rows = []
    for name, (predictions, size) in results.items():
        rows.append({
            "model": name,
            "accuracy": accuracy_score(binary_test["label"], predictions),
            "rozmiar modelu": size,
        })
    print()
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    decided = transformer_binary != "neutralna"
    print(f"\nTransformer odpowiedział „neutralna” dla {(~decided).sum()} z nich (tej odpowiedzi inne modele nie znają).")
    print(f"Trafność transformera tylko na pozostałych {decided.sum()} opiniach: "
          f"{accuracy_score(binary_test.loc[decided, 'label'], transformer_binary[decided]):.3f}")
    print("\nCo transformer mówi o wszystkich opiniach testowych (wiersze: etykieta PolEmo, kolumny: odpowiedź modelu):")
    print(pd.crosstab(test["label"], test["transformer"]))


if __name__ == "__main__":
    main()
