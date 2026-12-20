"""Word2Vec na opiniach PolEmo: sąsiedzi słów i klasyfikacja sentymentu na uśrednionych wektorach."""

import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import spacy
from gensim.models import KeyedVectors, Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"  # model z modułu 05
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
WORDS = ["polecam", "brudny", "miła", "lekarz", "czekać"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def load_binary(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory z pl_core_news_md (20 000 słów z własnym wektorem, tylko słowa z liter) – jak w step4."""
    nlp = spacy.load("pl_core_news_md")
    vectors = nlp.vocab.vectors
    words, rows = [], []
    for key, row in list(vectors.key2row.items())[:vectors.shape[0]]:
        word = nlp.vocab.strings[key]
        if word.isalpha():
            words.append(word)
            rows.append(row)
    keyed_vectors = KeyedVectors(vector_size=vectors.shape[1])
    keyed_vectors.add_vectors(words, vectors.data[rows])
    return keyed_vectors


def document_vectors(vectors: KeyedVectors, texts) -> np.ndarray:
    """Wektor opinii = średnia wektorów jej słów (słowa spoza słownika pomijamy)."""
    result = []
    for text in texts:
        known = [word for word in tokenize(text) if word in vectors]
        result.append(np.mean(vectors[known], axis=0) if known else np.zeros(vectors.vector_size))
    return np.array(result)


def main() -> None:
    all_train = pd.read_csv(POLEMO_DIR / "train.csv")  # do Word2Vec etykiety nie są potrzebne: bierzemy wszystkie opinie
    start = time.perf_counter()
    model = Word2Vec([tokenize(t) for t in all_train["sentence"]],
                     vector_size=100, window=5, min_count=3, sg=1, epochs=20, workers=4, seed=42)
    print(f"Word2Vec na {len(all_train)} opiniach: {time.perf_counter() - start:.0f} s, słów: {len(model.wv):,}")

    print("\nNajbliższe słowa:")
    for word in WORDS:
        print(f"  {word:>8}: {', '.join(w for w, _ in model.wv.most_similar(word, topn=7))}")
    print(f"\nPodobieństwo „polecam” – „odradzam”: {model.wv.similarity('polecam', 'odradzam'):.2f}")

    train, test = load_binary("train"), load_binary("test")
    results = {}
    for name, vectors in [("średni wektor Word2Vec (PolEmo)", model.wv),
                          ("średni wektor spaCy (pretrenowany)", load_pretrained_vectors())]:
        classifier = LogisticRegression(max_iter=1000)
        classifier.fit(document_vectors(vectors, train["sentence"]), train["label"])
        predictions = classifier.predict(document_vectors(vectors, test["sentence"]))
        results[name] = accuracy_score(test["label"], predictions)

    if TFIDF_MODEL_PATH.exists():
        tfidf_model = joblib.load(TFIDF_MODEL_PATH)
        results["TF-IDF + bigramy (moduł 05)"] = accuracy_score(test["label"], tfidf_model.predict(test["sentence"]))

    print(f"\nKlasyfikacja sentymentu, zbiór testowy ({len(test)} opinii), regresja logistyczna:")
    for name, accuracy in results.items():
        print(f"  {name:<36} trafność {accuracy:.3f}")


if __name__ == "__main__":
    main()
