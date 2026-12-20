"""Punkt odniesienia: model „zawsze ta sama klasa” i prosta analiza sentymentu oparta na słowniku."""

import re
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}

# mały słownik wydźwięku ułożony ręcznie (początki słów, żeby objąć różne formy)
POSITIVE = ["polec", "super", "świetn", "wspaniał", "miła", "miły", "mili", "profesjonaln", "dokładn",
            "cierpliw", "kompetent", "zadowol", "dobr", "czyst", "pyszn", "smaczn", "pomocn", "fachow"]
NEGATIVE = ["odradza", "brud", "fataln", "okropn", "tragiczn", "masakr", "niemił", "nieprzyjem",
            "niekompetent", "brak", "smród", "zimn", "drogo", "chamsk", "gorzej", "najgorsz", "niestety"]
NEGATIONS = {"nie", "ani", "bez"}


def load_binary(split: str) -> pd.DataFrame:
    """Wczytuje opinie z danego podziału, tylko pozytywne i negatywne."""
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def lexicon_score(text: str, handle_negation: bool) -> int:
    """Suma: +1 za słowo pozytywne, -1 za negatywne; po „nie” znak się odwraca."""
    tokens = re.findall(r"[^\W\d_]+", text.lower())
    score = 0
    for i, token in enumerate(tokens):
        value = 0
        if any(token.startswith(p) for p in POSITIVE):
            value = 1
        elif any(token.startswith(n) for n in NEGATIVE):
            value = -1
        if handle_negation and i > 0 and tokens[i - 1] in NEGATIONS:
            value = -value
        score += value
    return score


def main() -> None:
    train, test = load_binary("train"), load_binary("test")
    print(f"Opinie pozytywne i negatywne: train {len(train)}, test {len(test)}")
    print(f"Rozkład klas w zbiorze testowym: {test['label'].value_counts().to_dict()}")

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train[["sentence"]], train["label"])
    predictions = dummy.predict(test[["sentence"]])
    print(f"\n1. Model „zawsze najczęstsza klasa” ({dummy.classes_[dummy.class_prior_.argmax()]}): "
          f"trafność {accuracy_score(test['label'], predictions):.3f}")

    for handle_negation in [False, True]:
        scores = test["sentence"].apply(lambda t: lexicon_score(t, handle_negation))
        predictions = scores.apply(lambda s: "pozytywna" if s > 0 else "negatywna")
        name = "ze zmianą znaku po „nie”" if handle_negation else "bez obsługi negacji"
        print(f"2. Słownik {name}: trafność {accuracy_score(test['label'], predictions):.3f}")

    print("\nPrzykłady:")
    for text in ["Lekarz bardzo miły i dokładny, polecam.",
                 "Nie polecam, lekarz niemiły i niekompetentny.",
                 "Nie było brudno, obsługa nie była niemiła.",
                 "No pięknie, trzecia godzina w kolejce. Super organizacja!"]:
        print(f"  {lexicon_score(text, False):>3} / {lexicon_score(text, True):>3}  {text}")


if __name__ == "__main__":
    main()
