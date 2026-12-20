# 05. Analiza sentymentu

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** zbudować, ocenić i zinterpretować klasyfikator sentymentu polskich opinii, a potem udostępnić go w aplikacji Flask.
**Czas:** ~130 min. **Wymagania:** [moduł 03](03-bag-of-words.md), [moduł 04](04-tfidf.md) (plik `reviews_lemmas.csv` z kroku 6).

**Efekty uczenia się.** Po ukończeniu modułu:
- wyjaśniasz różnicę między analizą sentymentu opartą na słowniku a uczeniem maszynowym,
- budujesz klasyfikator tekstu jako `Pipeline` (wektoryzator + klasyfikator) w scikit-learn,
- oceniasz model miarami accuracy, precision, recall, F1 i macierzą pomyłek, z poprawnym podziałem na zbiory train / valid / test,
- porównujesz warianty reprezentacji tekstu (BoW, TF-IDF, n-gramy, stop words, lematy) i uzasadniasz wybór,
- interpretujesz wagi regresji logistycznej i wyjaśniasz, które słowa zdecydowały o wyniku dla konkretnej opinii,
- zapisujesz model do pliku i używasz go w aplikacji Flask.

**Analiza sentymentu** (sentiment analysis) to rozpoznawanie wydźwięku tekstu: czy opinia jest pozytywna, negatywna, neutralna. Używa się jej do monitorowania opinii klientów, recenzji produktów, komentarzy w mediach społecznościowych.

Pracujemy na zbiorze PolEmo 2.0 (opinie o lekarzach i hotelach). Przez większość modułu bierzemy tylko opinie **pozytywne i negatywne** (zadanie dwuklasowe), na końcu wszystkie cztery klasy.

Kod modułu jest w folderze [`code/05-sentyment/`](code/05-sentyment/).

---

# Część A. Od słownika do klasyfikatora

## Krok 1. Ustal punkt odniesienia i wypróbuj słownik

Zanim zbudujemy model, ustalamy **punkt odniesienia** (baseline): jaki wynik da najprostsze możliwe rozwiązanie? `DummyClassifier(strategy="most_frequent")` zawsze odpowiada najczęstszą klasą. Każdy prawdziwy model musi być od niego wyraźnie lepszy.

Druga metoda to **podejście słownikowe**: lista słów pozytywnych i negatywnych, a wynik to suma (+1 za słowo pozytywne, -1 za negatywne). Nie wymaga danych treningowych, ale słownik trzeba ułożyć ręcznie. Dla polskiego używamy początków słów (`polec`, `brud`), żeby objąć różne formy. Sprawdzamy też prostą obsługę negacji: po „nie” znak słowa się odwraca.

**Trafność** (accuracy) to odsetek poprawnych odpowiedzi.

`05-sentyment/step1_lexicon_baseline.py`
```python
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
```

Wynik:

```text
Opinie pozytywne i negatywne: train 3762, test 497
Rozkład klas w zbiorze testowym: {'negatywna': 300, 'pozytywna': 197}

1. Model „zawsze najczęstsza klasa” (negatywna): trafność 0.604
2. Słownik bez obsługi negacji: trafność 0.753
2. Słownik ze zmianą znaku po „nie”: trafność 0.839

Przykłady:
    3 /   3  Lekarz bardzo miły i dokładny, polecam.
   -1 /  -3  Nie polecam, lekarz niemiły i niekompetentny.
   -2 /  -2  Nie było brudno, obsługa nie była niemiła.
    1 /   1  No pięknie, trzecia godzina w kolejce. Super organizacja!
```

Wnioski:

- Model „zawsze negatywna” ma trafność 0,604, bo 60% opinii testowych jest negatywnych. Trafność 0,6 nie jest więc żadnym osiągnięciem.
- Słownik z kilkudziesięciu słów daje 0,753, a z obsługą „nie” aż 0,839. Negacja ma w sentymencie ogromne znaczenie.
- Przykłady pokazują słabości: „Nie było brudno, obsługa nie była niemiła” ma wynik -2 (negacja stoi dwa słowa przed „brudno”, a „niemiła” to osobne słowo z „nie” w środku). Ironia („No pięknie... Super organizacja!”) jest dla słownika nie do wykrycia.

## Krok 2. Wytrenuj pierwszy klasyfikator

Zamiast układać słownik, pozwalamy modelowi nauczyć się wag słów z oznaczonych opinii.

**Podział danych.** PolEmo jest podzielony na trzy części:

| Zbiór | Do czego służy |
|---|---|
| **train** (treningowy) | model uczy się na nim wag |
| **valid** (walidacyjny) | porównujemy na nim warianty modelu i wybieramy najlepszy |
| **test** (testowy) | jednorazowa, końcowa ocena wybranego modelu |

Zbioru testowego nie używamy przy wyborze modelu. Gdybyśmy wybierali wariant według wyniku na teście, wynik końcowy byłby zawyżony (dopasowalibyśmy się do testu).

**Pipeline** łączy wektoryzator i klasyfikator w jeden obiekt: `fit` uczy oba, `predict` przyjmuje surowy tekst. **Regresja logistyczna** (`LogisticRegression`) każdemu słowu przypisuje wagę (współczynnik), sumuje wagi słów z opinii i zamienia sumę na prawdopodobieństwo klasy. Mimo nazwy to model klasyfikacji, nie regresji.

`05-sentyment/step2_first_classifier.py`
```python
"""Pierwszy klasyfikator sentymentu: Bag of Words + regresja logistyczna w Pipeline."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
OUTPUT_DIR = PROJECT_DIR / "output"
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def load_binary(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def main() -> None:
    train, valid = load_binary("train"), load_binary("valid")
    print(f"Liczba opinii: treningowe {len(train)}, walidacyjne {len(valid)}")

    model = Pipeline([
        ("vectorizer", CountVectorizer(token_pattern=TOKEN_PATTERN)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(train["sentence"], train["label"])  # uczy wektoryzator (słownik) i klasyfikator

    predictions = model.predict(valid["sentence"])
    print(f"\nTrafność (accuracy) na zbiorze walidacyjnym: {accuracy_score(valid['label'], predictions):.3f}")
    print("\nRaport klasyfikacji:")
    print(classification_report(valid["label"], predictions, digits=3))

    print("Nowe opinie:")
    examples = ["Pani doktor bardzo miła i dokładna, polecam!",
                "Nie polecam, lekarz był niemiły i spóźnił się godzinę.",
                "Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza."]
    for text, label, proba in zip(examples, model.predict(examples), model.predict_proba(examples)):
        probabilities = ", ".join(f"{c}: {p:.2f}" for c, p in zip(model.classes_, proba))
        print(f"  [{label}] ({probabilities})  {text}")

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(valid["label"], predictions, ax=ax, cmap="Blues", colorbar=False)
    ax.set_xlabel("Przewidziana klasa")
    ax.set_ylabel("Prawdziwa klasa")
    ax.set_title("Macierz pomyłek (zbiór walidacyjny)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "confusion_binary.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'confusion_binary.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Liczba opinii: treningowe 3762, walidacyjne 480

Trafność (accuracy) na zbiorze walidacyjnym: 0.925

Raport klasyfikacji:
              precision    recall  f1-score   support

   negatywna      0.909     0.963     0.935       271
   pozytywna      0.948     0.876     0.910       209

    accuracy                          0.925       480
   macro avg      0.929     0.919     0.923       480
weighted avg      0.926     0.925     0.925       480

Nowe opinie:
  [pozytywna] (negatywna: 0.09, pozytywna: 0.91)  Pani doktor bardzo miła i dokładna, polecam!
  [pozytywna] (negatywna: 0.44, pozytywna: 0.56)  Nie polecam, lekarz był niemiły i spóźnił się godzinę.
  [pozytywna] (negatywna: 0.24, pozytywna: 0.76)  Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.

Wykres zapisany: C:\Users\...\nlp-zajecia\output\confusion_binary.png
```

![Macierz pomyłek modelu dwuklasowego](img/05-sentyment/01-confusion-binary.png)

Jak czytać raport klasyfikacji (dla klasy „pozytywna”):

- **precision** (precyzja) 0,948: z opinii, które model nazwał pozytywnymi, 94,8% naprawdę jest pozytywnych,
- **recall** (czułość) 0,876: model znalazł 87,6% wszystkich opinii pozytywnych, resztę uznał za negatywne,
- **F1**: średnia (harmoniczna) precyzji i czułości, jedna liczba do porównań,
- **macro avg**: średnia z klas bez względu na ich liczebność. Przy niezrównoważonych klasach jest uczciwsza niż accuracy.

**Macierz pomyłek** pokazuje to samo na liczbach: wiersze to prawdziwe klasy, kolumny to odpowiedzi modelu. Liczby poza przekątną to błędy.

Model ma trafność 0,925, dużo lepiej niż słownik. Ale zdanie „Nie polecam, lekarz był niemiły...” ocenił jako **pozytywne** (0,56). Słowo „polecam” ma dużą wagę dodatnią, a model nie wie, że „nie polecam” to coś innego. Naprawimy to w kroku 3.

## Krok 3. Porównaj warianty modelu

Sprawdzamy na zbiorze walidacyjnym siedem wariantów: BoW lub TF-IDF, same słowa lub słowa z bigramami, z listą stop words lub bez, na formach lub na lematach (plik z modułu 04), regresja logistyczna lub **Naive Bayes** (`MultinomialNB`, prosty model probabilistyczny, często używany do tekstu).

Dla każdego wariantu podajemy też prawdopodobieństwo klasy „negatywna” dla zdania testowego „Nie polecam, lekarz był niemiły i spóźnił się godzinę.” Model na lematach dostaje to zdanie zlematyzowane, tak jak w module 04.

`05-sentyment/step3_compare_models.py`
```python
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
```

Wynik:

```text
Liczba opinii: treningowe 3762, walidacyjne 480

                          model  features  accuracy  f1_macro  P(neg) dla „Nie polecam...”  time_s
                  1. BoW, słowa     47230     0.925     0.923                        0.437   0.668
               2. TF-IDF, słowa     47230     0.917     0.913                        0.551   0.341
     3. TF-IDF, słowa + bigramy     59740     0.919     0.916                        0.684   0.728
    4. jak 3 + stop words spaCy     34880     0.910     0.907                        0.544   0.544
5. jak 3 + stop words bez „nie”     38174     0.931     0.929                        0.847   0.535
      6. jak 3, ale na lematach     53651     0.921     0.918                        0.754   0.697
  7. Naive Bayes, BoW + bigramy     59740     0.935     0.934                        1.000   0.687
```

Wnioski:

- Różnice w trafności są niewielkie (0,91–0,94), ale zdanie testowe pokazuje różnicę jakościową: **bigram „nie polecam”** zmienia ocenę z 0,55 na 0,68.
- **Lista stop words spaCy pogarsza wynik** (wariant 4): usuwa „nie”, „bardzo”, „bez”. Ta sama lista bez słów ważnych dla sentymentu (wariant 5) daje jeden z najlepszych wyników i poprawnie rozpoznaje zdanie testowe (0,85). Dokładnie to przewidywaliśmy w module 02.
- **Lematy** nie poprawiły trafności na tym zbiorze. Lematyzacja łączy formy, ale traci też informację i myli się na tekstach bez polskich znaków.
- **Naive Bayes** ma najwyższą trafność i bardzo pewną odpowiedź dla zdania testowego. Jego prawdopodobieństwa są jednak zwykle przesadnie skrajne (bliskie 0 lub 1), więc gorzej nadają się do pokazywania „pewności” modelu.

Do dalszej pracy wybieramy **wariant 5**: TF-IDF, słowa i bigramy, stop words bez słów ważnych dla sentymentu, regresja logistyczna. Ma prawie najlepszą trafność, sensowne prawdopodobieństwa i łatwe do interpretacji wagi.

## Krok 4. Oceń model końcowy i zapisz go do pliku

Wybrany wariant oceniamy **raz** na zbiorze testowym i zapisujemy do pliku biblioteką `joblib`. Zapisany `Pipeline` zawiera wszystko: słownik wektoryzatora, wagi IDF i współczynniki klasyfikatora. Aplikacja Flask wczyta go bez ponownego treningu.

`05-sentyment/step4_final_model.py`
```python
"""Model końcowy: trening, jednorazowa ocena na zbiorze testowym i zapis do pliku."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
BINARY_LABELS = {"__label__meta_plus_m": "pozytywna", "__label__meta_minus_m": "negatywna"}
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = sorted(STOP_WORDS - KEEP_FOR_SENTIMENT)


def load_binary(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data = data[data["target"].isin(BINARY_LABELS)].copy()
    data["label"] = data["target"].map(BINARY_LABELS)
    return data


def main() -> None:
    train, test = load_binary("train"), load_binary("test")

    model = Pipeline([
        ("vectorizer", TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2,
                                       stop_words=CUSTOM_STOP_WORDS)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(train["sentence"], train["label"])

    predictions = model.predict(test["sentence"])
    print(f"Zbiór testowy: {len(test)} opinii (model nie widział ich ani przy treningu, ani przy wyborze wariantu)")
    print(f"Trafność: {accuracy_score(test['label'], predictions):.3f}\n")
    print(classification_report(test["label"], predictions, digits=3))

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model zapisany: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")

    loaded = joblib.load(MODEL_PATH)
    text = "Bardzo miły personel, czysto i cicho. Na pewno wrócimy!"
    print(f"\nTest wczytanego modelu: „{text}” → {loaded.predict([text])[0]} "
          f"(P = {loaded.predict_proba([text]).max():.2f})")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Zbiór testowy: 497 opinii (model nie widział ich ani przy treningu, ani przy wyborze wariantu)
Trafność: 0.928

              precision    recall  f1-score   support

   negatywna      0.910     0.977     0.942       300
   pozytywna      0.960     0.853     0.903       197

    accuracy                          0.928       497
   macro avg      0.935     0.915     0.923       497
weighted avg      0.930     0.928     0.927       497

Model zapisany: C:\Users\...\nlp-zajecia\models\sentiment_model.joblib (1245 KB)

Test wczytanego modelu: „Bardzo miły personel, czysto i cicho. Na pewno wrócimy!” → pozytywna (P = 0.87)
```

Wynik na zbiorze testowym (0,928) jest zbliżony do wyniku na walidacyjnym (0,931), więc model nie był dopasowany „pod” zbiór walidacyjny. Czułość dla opinii pozytywnych (0,853) jest niższa niż dla negatywnych: część pozytywnych opinii model uznaje za negatywne. Zobaczymy dlaczego w kroku 6.

---

# Część B. Interpretacja i błędy

## Krok 5. Zinterpretuj wagi słów

Regresja logistyczna jest modelem **interpretowalnym**: każda cecha (słowo lub bigram) ma jeden współczynnik w `coef_`. Dodatni współczynnik przesuwa ocenę w stronę klasy `classes_[1]` („pozytywna”), ujemny w stronę „negatywna”.

Dla konkretnej opinii liczymy **wkład** słowa: waga TF-IDF słowa w tej opinii razy współczynnik słowa. Suma wkładów plus wyraz wolny (`intercept_`) to wynik modelu przed zamianą na prawdopodobieństwo: dodatni oznacza opinię pozytywną.

`05-sentyment/step5_interpret.py`
```python
"""Interpretacja modelu: wagi słów w regresji logistycznej i wkład słów w decyzję dla jednej opinii."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "output"
TOP_N = 15

EXAMPLES = [
    "Nie polecam, lekarz był niemiły i spóźnił się godzinę.",
    "Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.",
]


def explain(model, text: str, top_n: int = 6) -> None:
    """Wkład słowa = waga TF-IDF słowa w tej opinii × współczynnik słowa w modelu."""
    vectorizer, classifier = model.named_steps["vectorizer"], model.named_steps["classifier"]
    vector = vectorizer.transform([text])
    words = vectorizer.get_feature_names_out()
    contributions = {words[i]: value * classifier.coef_[0][i] for i, value in zip(vector.indices, vector.data)}
    total = sum(contributions.values()) + classifier.intercept_[0]

    probability = model.predict_proba([text])[0]
    print(f"\n„{text}”")
    print(f"  wynik: {model.predict([text])[0]}  (P(pozytywna) = {probability[1]:.2f})")
    print(f"  suma wkładów + wyraz wolny = {total:.2f}  (> 0 → pozytywna, < 0 → negatywna)")
    for word, value in sorted(contributions.items(), key=lambda item: -abs(item[1]))[:top_n]:
        print(f"    {value:+.2f}  {word}")


def main() -> None:
    model = joblib.load(MODEL_PATH)
    vectorizer, classifier = model.named_steps["vectorizer"], model.named_steps["classifier"]
    words = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]  # dodatnie → klasa „pozytywna” (classes_[1]), ujemne → „negatywna”
    print(f"Klasy modelu: {list(classifier.classes_)}; cech (słów i bigramów): {len(words):,}")

    order = np.argsort(coefficients)
    negative = [(words[i], coefficients[i]) for i in order[:TOP_N]]
    positive = [(words[i], coefficients[i]) for i in order[::-1][:TOP_N]]
    print(f"\n{TOP_N} cech najmocniej wskazujących opinię pozytywną:")
    print("  " + ", ".join(f"{w} ({c:+.2f})" for w, c in positive))
    print(f"\n{TOP_N} cech najmocniej wskazujących opinię negatywną:")
    print("  " + ", ".join(f"{w} ({c:+.2f})" for w, c in negative))

    for text in EXAMPLES:
        explain(model, text)

    fig, ax = plt.subplots(figsize=(8, 8))
    items = negative[::-1] + positive[::-1]
    ax.barh([w for w, _ in items], [c for _, c in items],
            color=["tab:red" if c < 0 else "tab:green" for _, c in items])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Współczynnik w regresji logistycznej")
    ax.set_title("Słowa i bigramy o największym wpływie na sentyment")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "sentiment_coefficients.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'sentiment_coefficients.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Klasy modelu: ['negatywna', 'pozytywna']; cech (słów i bigramów): 38,174

15 cech najmocniej wskazujących opinię pozytywną:
  bardzo (+5.19), polecam (+2.98), dzięki (+2.36), czyste (+2.15), doktora (+2.08), smaczne (+1.84), czysty (+1.79), miła (+1.75), dziękuję (+1.73), super (+1.72), zadowolona (+1.67), centrum (+1.66), blisko (+1.64), lekarzy (+1.64), naprawdę (+1.60)

15 cech najmocniej wskazujących opinię negatywną:
  nie (-9.57), nie polecam (-5.06), niestety (-4.12), brak (-3.42), odradzam (-3.18), pokoju (-1.92), brudne (-1.83), zł (-1.66), nic (-1.61), innego (-1.55), chyba (-1.43), zero (-1.41), stare (-1.32), hotelu (-1.30), stwierdził (-1.29)

„Nie polecam, lekarz był niemiły i spóźnił się godzinę.”
  wynik: negatywna  (P(pozytywna) = 0.15)
  suma wkładów + wyraz wolny = -1.71  (> 0 → pozytywna, < 0 → negatywna)
    -1.18  nie polecam
    -0.93  nie
    +0.51  polecam
    -0.18  niemiły
    +0.14  lekarz
    -0.06  spóźnił

„Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.”
  wynik: pozytywna  (P(pozytywna) = 0.76)
  suma wkładów + wyraz wolny = 1.15  (> 0 → pozytywna, < 0 → negatywna)
    +0.49  czysty
    +0.47  smaczne
    -0.20  pokój
    +0.17  pokój czysty
    +0.13  obsługa
    +0.08  śniadania

Wykres zapisany: C:\Users\...\nlp-zajecia\output\sentiment_coefficients.png
```

![Współczynniki regresji logistycznej](img/05-sentyment/02-sentiment-coefficients.png)

Co mówią wagi:

- Najsilniejsze cechy negatywne to `nie`, `nie polecam`, `niestety`, `brak`, `odradzam`. Najsilniejsze pozytywne to `bardzo`, `polecam`, `dzięki`, `czyste`, `smaczne`. To słowa, których spodziewalibyśmy się w słowniku z kroku 1, ale model znalazł je sam.
- Część wag to **skróty myślowe** (ang. *spurious correlations*) wynikające z danych: `pokoju`, `hotelu` i `zł` są negatywne (o hotelach i cenach w tym zbiorze częściej piszą niezadowoleni), `doktora`, `lekarzy`, `centrum`, `blisko` są pozytywne. Model nauczył się, że opinia o hotelu jest „podejrzana”. Na innych danych te wagi mogłyby być mylące.
- W zdaniu „Nie polecam...” słowo `polecam` nadal ma wkład dodatni (+0,51), ale bigram `nie polecam` (-1,18) i `nie` (-0,93) go przeważają.

## Krok 6. Przeanalizuj błędy i spróbuj czterech klas

Najwięcej o modelu mówią jego **błędy**, zwłaszcza te, przy których model był bardzo pewny. Sprawdzamy też, co model dwuklasowy robi z opiniami neutralnymi i niejednoznacznymi, a na końcu uczymy model na wszystkich czterech klasach. Funkcja `clone` tworzy kopię `Pipeline` z tymi samymi ustawieniami, ale nienauczoną.

`05-sentyment/step6_errors_and_four_classes.py`
```python
"""Analiza błędów modelu dwuklasowego i trudniejsze zadanie: cztery klasy sentymentu."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
OUTPUT_DIR = PROJECT_DIR / "output"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def load(split: str) -> pd.DataFrame:
    data = pd.read_csv(POLEMO_DIR / f"{split}.csv")
    data["label"] = data["target"].map(LABEL_NAMES)
    return data


def main() -> None:
    train, test = load("train"), load("test")
    model = joblib.load(MODEL_PATH)

    binary_test = test[test["label"].isin(["pozytywna", "negatywna"])].copy()
    binary_test["predicted"] = model.predict(binary_test["sentence"])
    binary_test["confidence"] = model.predict_proba(binary_test["sentence"]).max(axis=1)
    errors = binary_test[binary_test["predicted"] != binary_test["label"]]
    print(f"Model dwuklasowy: {len(errors)} błędów na {len(binary_test)} opiniach testowych")
    print("\nNajbardziej „pewne siebie” pomyłki:")
    for _, row in errors.sort_values("confidence", ascending=False).head(4).iterrows():
        print(f"\n  prawda: {row['label']}, model: {row['predicted']} (P = {row['confidence']:.2f})")
        print(f"  {row['sentence'][:260]}...")

    others = test[test["label"].isin(["neutralna", "niejednoznaczna"])]
    predicted_others = pd.Series(model.predict(others["sentence"])).value_counts().to_dict()
    print(f"\nCo model dwuklasowy mówi o {len(others)} opiniach neutralnych i niejednoznacznych: {predicted_others}")

    four_classes = clone(model)  # ten sam przepis (wektoryzator + klasyfikator), ale nienauczony
    four_classes.fit(train["sentence"], train["label"])
    predictions = four_classes.predict(test["sentence"])
    print(f"\nModel czteroklasowy, zbiór testowy (liczba opinii: {len(test)}): trafność {accuracy_score(test['label'], predictions):.3f}")
    print(classification_report(test["label"], predictions, digits=3))

    order = ["pozytywna", "negatywna", "neutralna", "niejednoznaczna"]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(test["label"], predictions, labels=order, ax=ax,
                                            cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_xlabel("Przewidziana klasa")
    ax.set_ylabel("Prawdziwa klasa")
    ax.set_title("Macierz pomyłek: 4 klasy (zbiór testowy)")
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "confusion_four_classes.png", dpi=120)
    print(f"Wykres zapisany: {OUTPUT_DIR / 'confusion_four_classes.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Model dwuklasowy: 36 błędów na 497 opiniach testowych

Najbardziej „pewne siebie” pomyłki:

  prawda: pozytywna, model: negatywna (P = 0.87)
  problem w tym , że ludzie naprawdę chorzy , starsi , nie obsługują komputerow , i nie mogą napisać swojej opinii i pobycie w szpitalu i opiece , jaką otacza ich pani doktor nowak Bo pani doktor nimi sie zajmuje , a nie tymi , ktorzy mają pretensje , że ten moż...

  prawda: pozytywna, model: negatywna (P = 0.82)
  Gdyby nie ten lekarz dopadła by mnie już chyba jakaś depresja , bo można się załamać tym , co niektórzy dentyści wyprawiają z człowiekiem . Jesteś dla nich tylko uzębieniem , albo miejscem , gdzie takowe można wszczepić i zarobić na tym ciężkie pieniądze . Oni...

  prawda: pozytywna, model: negatywna (P = 0.78)
  Do Markuszewskiego trafiła m po dwóch poronieniach . Markuszewski jako jedyny wytłumaczył mi , przedstawiając dowody , dlaczego doszło do poronień . Nie naprzepisywał mi masy leków , nie poczuła m się jak " kolejna pacjentka " . Chciała m wiedzieć , co jest ze...

  prawda: pozytywna, model: negatywna (P = 0.78)
  Po wszystkich opiniach , które czytała m i słyszała m - że nie miła , nie wrażliwa itp . - bała m się wizyty . Pani doktor jednak zrobiła na mnie wrażenie profesjonalisty i osoby bardzo konkretnej . Może dlatego , że wiem że z moim dizeckiem nie jest w porządk...

Co model dwuklasowy mówi o 225 opiniach neutralnych i niejednoznacznych: {'negatywna': 135, 'pozytywna': 90}

Model czteroklasowy, zbiór testowy (liczba opinii: 722): trafność 0.812
                 precision    recall  f1-score   support

      negatywna      0.776     0.937     0.849       300
      neutralna      0.972     0.880     0.924       117
niejednoznaczna      0.672     0.361     0.470       108
      pozytywna      0.832     0.827     0.830       197

       accuracy                          0.812       722
      macro avg      0.813     0.751     0.768       722
   weighted avg      0.807     0.812     0.799       722

Wykres zapisany: C:\Users\...\nlp-zajecia\output\confusion_four_classes.png
```

![Macierz pomyłek modelu czteroklasowego](img/05-sentyment/03-confusion-four-classes.png)

Wnioski:

- Najbardziej „pewne” pomyłki to pozytywne opinie, które **opisują coś złego**: złych dentystów, poronienia, negatywne opinie innych pacjentów. Pacjent chwali lekarza, ale słów negatywnych jest dużo. Model liczy słowa, nie rozumie, *kogo* lub *co* dotyczą.
- Model dwuklasowy na każdą opinię musi odpowiedzieć „pozytywna” albo „negatywna”, nawet na neutralną. W praktyce przed wdrożeniem trzeba wiedzieć, jakie teksty model dostanie.
- Model czteroklasowy ma trafność 0,812. Klasa **neutralna** jest łatwa (F1 0,92): to zwykle opisy bez ocen. Klasa **niejednoznaczna** jest najtrudniejsza (czułość 0,36): to opinie z pochwałami i zarzutami jednocześnie, a 47 z nich model uznał za negatywne. Nawet ludzie oznaczający dane często się w takich przypadkach różnią.

---

# Część C. Aplikacja Flask: ocena opinii

Struktura folderów:

```text
05-sentyment/flask/
├── krok1-ocena/
│   ├── app.py
│   └── templates/index.html
└── krok2-wyjasnienie/
    ├── app.py
    └── templates/index.html
```

Obie aplikacje wczytują model zapisany w kroku 4 (`models/sentiment_model.joblib`), więc najpierw uruchom `step4_final_model.py`.

## Krok 7. Oceń opinię w przeglądarce

Aplikacja wczytuje model raz, przy starcie, i dla wpisanego tekstu pokazuje klasę oraz prawdopodobieństwa jako paski. Szerokość paska ustawiamy w szablonie stylem `width: ...%`. Filtr Jinja2 `max` zapewnia minimalną szerokość 15%, żeby napis zmieścił się w krótkim pasku.

`05-sentyment/flask/krok1-ocena/app.py`
```python
"""Ocena sentymentu opinii, krok 1: wczytanie zapisanego modelu i przewidywanie.

Wymaga pliku models/sentiment_model.joblib – utwórz go skryptem 05-sentyment/step4_final_model.py.
"""

from pathlib import Path

import joblib
from flask import Flask, render_template, request

PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)  # model wczytujemy raz, przy starcie aplikacji

EXAMPLE_TEXT = "Pani doktor bardzo miła i dokładna, wszystko wyjaśniła. Polecam!"


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = None
    if text.strip():
        probabilities = model.predict_proba([text])[0]
        result = {
            "label": model.predict([text])[0],
            "probabilities": {label: p * 100 for label, p in zip(model.classes_, probabilities)},
        }
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
```

`05-sentyment/flask/krok1-ocena/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Ocena sentymentu opinii</title>
    <style>
        body { font-family: sans-serif; max-width: 800px; margin: 20px auto; }
        textarea { width: 100%; height: 100px; font-size: 16px; }
        .verdict { font-size: 28px; font-weight: bold; }
        .pozytywna { color: green; }
        .negatywna { color: #c00; }
        .bar { height: 22px; color: white; padding-left: 6px; margin: 4px 0; }
        .bar.pozytywna { background: green; color: white; }
        .bar.negatywna { background: #c00; color: white; }
    </style>
</head>
<body>
    <h1>Ocena sentymentu opinii</h1>

    <form method="get">
        <textarea name="text">{{ text }}</textarea>
        <p><button type="submit">Oceń</button></p>
    </form>

    {% if result %}
        <p class="verdict {{ result.label }}">Opinia {{ result.label }}</p>
        {% for label, percent in result.probabilities.items() %}
            <div class="bar {{ label }}" style="width: {{ [percent, 15] | max }}%">
                {{ label }}: {{ "%.0f" | format(percent) }}%
            </div>
        {% endfor %}
    {% endif %}
</body>
</html>
```

Uruchom `app.py` i otwórz <http://127.0.0.1:5000>:

![Ocena sentymentu opinii, krok 1](img/05-sentyment/04-flask-krok1.png)

Wpisz zdanie z kroku 1, z podwójną negacją: „Nie było brudno, obsługa nie była niemiła.”

![Ocena zdania z podwójną negacją](img/05-sentyment/05-flask-krok1-negacja.png)

Model jest pewny (96%), że to opinia negatywna. Ludzie tak piszą rzadko, ale to pokazuje granice modelu, który liczy słowa: `nie`, `brudno`, `niemiła` mają wagi ujemne niezależnie od kontekstu.

> **Sprawdź:** wpisz kilka własnych opinii, także z ironią. Kiedy model się myli?

## Krok 8. Pokaż, które słowa zdecydowały

Druga wersja koloruje słowa według wkładu (krok 5): zielone przesuwają ocenę w stronę pozytywnej, czerwone w stronę negatywnej, a im mocniejszy kolor, tym większy wkład. Pod tekstem jest tabela najsilniejszych cech, w tym bigramów, i lista słów nieznanych modelowi (usunięte stop words i słowa spoza słownika).

Funkcja `segments` dzieli tekst tym samym wyrażeniem regularnym co wektoryzator i zostawia między słowami oryginalne odstępy i interpunkcję. Każdy kawałek jest osobno wstawiany do szablonu, więc Jinja2 sama zabezpiecza tekst przed wstrzyknięciem HTML. Kolory podajemy w stylu `rgba(...)`, gdzie czwarta liczba to przezroczystość: słaby wkład daje blady kolor.

`05-sentyment/flask/krok2-wyjasnienie/app.py`
```python
"""Ocena sentymentu opinii, krok 2: kolorowanie słów według ich wpływu na decyzję modelu.

Wymaga pliku models/sentiment_model.joblib – utwórz go skryptem 05-sentyment/step4_final_model.py.
"""

import re
from pathlib import Path

import joblib
from flask import Flask, render_template, request

PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"  # ten sam wzorzec co w wektoryzatorze modelu

app = Flask(__name__)
model = joblib.load(MODEL_PATH)
vectorizer = model.named_steps["vectorizer"]
classifier = model.named_steps["classifier"]
feature_names = vectorizer.get_feature_names_out()

EXAMPLE_TEXT = ("Pokój czysty, śniadania smaczne, ale obsługa w recepcji niemiła. "
                "Niestety nie polecam tego hotelu.")


def contributions(text: str) -> dict[str, float]:
    """Wkład każdej cechy (słowa lub bigramu) = waga TF-IDF w tekście × współczynnik modelu."""
    vector = vectorizer.transform([text])
    return {feature_names[i]: value * classifier.coef_[0][i] for i, value in zip(vector.indices, vector.data)}


def color(value: float, strongest: float) -> str:
    """Zielony dla wkładu dodatniego, czerwony dla ujemnego; im silniejszy wkład, tym mocniejszy kolor."""
    alpha = min(abs(value) / strongest, 1) * 0.8 if strongest else 0
    return f"rgba(0, 160, 0, {alpha:.2f})" if value > 0 else f"rgba(220, 0, 0, {alpha:.2f})"


def segments(text: str, word_contributions: dict[str, float]) -> list[dict]:
    """Dzieli tekst na kawałki: słowa (z kolorem) i to, co między nimi (spacje, interpunkcja)."""
    strongest = max((abs(v) for v in word_contributions.values()), default=0)
    parts, position = [], 0
    for match in re.finditer(TOKEN_PATTERN, text):
        parts.append({"text": text[position:match.start()], "color": None})
        value = word_contributions.get(match.group().lower())
        parts.append({"text": match.group(), "color": color(value, strongest) if value else None})
        position = match.end()
    parts.append({"text": text[position:], "color": None})
    return parts


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = None
    if text.strip():
        features = contributions(text)
        unigrams = {f: v for f, v in features.items() if " " not in f}
        probabilities = model.predict_proba([text])[0]
        result = {
            "label": model.predict([text])[0],
            "probabilities": {label: p * 100 for label, p in zip(model.classes_, probabilities)},
            "segments": segments(text, unigrams),
            "top_features": sorted(features.items(), key=lambda item: -abs(item[1]))[:10],
            "unknown": [w for w in re.findall(TOKEN_PATTERN, text.lower()) if w not in vectorizer.vocabulary_],
        }
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
```

`05-sentyment/flask/krok2-wyjasnienie/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Ocena sentymentu opinii z wyjaśnieniem</title>
    <style>
        body { font-family: sans-serif; max-width: 800px; margin: 20px auto; }
        textarea { width: 100%; height: 100px; font-size: 16px; }
        .verdict { font-size: 28px; font-weight: bold; }
        .pozytywna { color: green; }
        .negatywna { color: #c00; }
        .bar { height: 22px; padding-left: 6px; margin: 4px 0; color: white; }
        .bar.pozytywna { background: green; }
        .bar.negatywna { background: #c00; }
        .explained { font-size: 20px; line-height: 1.8; border: 1px solid #ccc; padding: 10px; }
        .explained span { border-radius: 3px; padding: 1px 2px; }
        table { border-collapse: collapse; }
        td, th { border: 1px solid #ccc; padding: 3px 10px; text-align: left; }
        .plus { color: green; }
        .minus { color: #c00; }
    </style>
</head>
<body>
    <h1>Ocena sentymentu opinii z wyjaśnieniem</h1>

    <form method="get">
        <textarea name="text">{{ text }}</textarea>
        <p><button type="submit">Oceń</button></p>
    </form>

    {% if result %}
        <p class="verdict {{ result.label }}">Opinia {{ result.label }}</p>
        {% for label, percent in result.probabilities.items() %}
            <div class="bar {{ label }}" style="width: {{ [percent, 15] | max }}%">
                {{ label }}: {{ "%.0f" | format(percent) }}%
            </div>
        {% endfor %}

        <h2>Które słowa zdecydowały?</h2>
        <p class="explained">
            {%- for part in result.segments -%}
                {%- if part.color -%}<span style="background: {{ part.color }}">{{ part.text }}</span>
                {%- else -%}{{ part.text }}{%- endif -%}
            {%- endfor -%}
        </p>
        <p>Zielone słowa przesuwają ocenę w stronę opinii pozytywnej, czerwone w stronę negatywnej.</p>

        <h2>Najsilniejsze cechy (słowa i bigramy)</h2>
        <table>
            <tr><th>Cecha</th><th>Wkład</th></tr>
            {% for feature, value in result.top_features %}
                <tr>
                    <td>{{ feature }}</td>
                    <td class="{% if value > 0 %}plus{% else %}minus{% endif %}">{{ "%+.2f" | format(value) }}</td>
                </tr>
            {% endfor %}
        </table>

        {% if result.unknown %}
            <p>Słowa nieznane modelowi (pominięte): {{ result.unknown | join(", ") }}</p>
        {% endif %}
    {% endif %}
</body>
</html>
```

Uruchom `app.py` z folderu `krok2-wyjasnienie` (zatrzymaj wcześniej krok 1):

![Ocena opinii z kolorowaniem słów](img/05-sentyment/06-flask-krok2.png)

Opinia zaczyna się od pochwał (`czysty`, `smaczne` na zielono), ale `Niestety`, `nie` i bigram `nie polecam` przeważają. Słowo `polecam` jest zielone, bo sam unigram ma wagę dodatnią: kolorujemy tylko pojedyncze słowa, a bigramy widać w tabeli. Na czerwono są też `Pokój`, `recepcji`, `hotelu`, czyli skróty myślowe z kroku 5.

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `FileNotFoundError: ...reviews_lemmas.csv` w kroku 3 | nie uruchomiono kroku 6 z modułu 04 | uruchom `04-tfidf/step6_lemmatize_reviews.py` |
| `FileNotFoundError: ...sentiment_model.joblib` w kroku 5, 6 lub w aplikacji Flask | model nie został zapisany | uruchom `step4_final_model.py` |
| `ConvergenceWarning: lbfgs failed to converge` | regresja logistyczna nie skończyła obliczeń w domyślnych 100 iteracjach | zwiększ `max_iter` (w kursie 1000) |
| Inny wynik niż w materiałach (różnica na 3. miejscu po przecinku) | inne wersje bibliotek | sprawdź wersje z `requirements.txt` |
| Model zapisany w nowszej wersji scikit-learn nie wczytuje się | `joblib` zapisuje obiekty Pythona, wymaga tej samej wersji biblioteki | wytrenuj model ponownie w swoim środowisku |
| Port 5000 zajęty | działa poprzednia aplikacja Flask | zatrzymaj ją w PyCharmie (**Stop**) |

## Zadania

1. **Lepszy słownik.** Rozbuduj słownik z kroku 1, korzystając z wag z kroku 5 (np. 30 najsilniejszych słów w każdą stronę, bez skrótów myślowych typu `hotelu`). Jaką trafność osiąga słownik? Czy da się dojść do 0,9?
2. **Parametr C.** Regresja logistyczna ma parametr `C` (siła regularyzacji: mniejsze `C` to mniejsze wagi). Sprawdź na zbiorze walidacyjnym wartości 0,1; 1; 10; 100 dla wariantu 5. Która jest najlepsza? Jak zmieniają się największe współczynniki?
3. **Hotele i lekarze.** Wytrenuj model tylko na opiniach o lekarzach (opinie zawierające słowo „lekarz”, „doktor” lub „pani doktor”), a oceń go na opiniach o hotelach (słowo „hotel”). Jak bardzo spada trafność? Dlaczego?
4. **Próg decyzji.** Zmień aplikację z kroku 7 tak, żeby opinia z prawdopodobieństwem między 40% a 60% była oznaczona jako „trudno powiedzieć” (szary napis).

## Pytania kontrolne

1. Po co ustalamy punkt odniesienia (`DummyClassifier`)? Jaką trafność ma on na naszym zbiorze testowym i dlaczego?
2. Czym różni się zbiór walidacyjny od testowego? Dlaczego nie wybieramy wariantu modelu według wyniku na zbiorze testowym?
3. Model ma precyzję 0,96 i czułość 0,85 dla klasy „pozytywna”. Co to znaczy własnymi słowami?
4. Dlaczego usunięcie stop words z listy spaCy pogorszyło model sentymentu?
5. Podaj przykład skrótu myślowego (spurious correlation), którego nauczył się model. Dlaczego to problem?

## Zadania dodatkowe

1. **Historia ocen.** Dodaj do aplikacji z kroku 8 listę ostatnich 10 ocenionych opinii (z wynikiem), trzymaną w zmiennej Pythona na serwerze. Kliknięcie opinii z listy ładuje ją ponownie do formularza.
2. **Najpewniejsze i najmniej pewne.** Wypisz 5 opinii testowych, przy których model jest najbardziej niepewny (prawdopodobieństwo najbliższe 0,5). Co je łączy? Porównaj z opiniami niejednoznacznymi z kroku 6.
3. **Kolorowanie bigramów.** W aplikacji z kroku 8 słowo „polecam” jest zielone nawet po „nie”. Zmień funkcję `segments` tak, żeby do wkładu słowa dodawać połowę wkładu każdego bigramu, w którym to słowo występuje.
