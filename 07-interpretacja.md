# 07. Interpretacja wyników i transformery

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** porównać poznane metody z nowoczesnym modelem typu transformer, zinterpretować różnice w wynikach i poznać ograniczenia modeli NLP.
**Czas:** ~70 min. **Wymagania:** [moduł 05](05-sentyment.md) (zapisany model sentymentu), [moduł 06](06-word2vec.md).

**Efekty uczenia się.** Po ukończeniu modułu:
- uruchamiasz gotowy model z Hugging Face przez `pipeline` z biblioteki `transformers`,
- porównujesz BoW, TF-IDF, Word2Vec i transformer na tym samym zbiorze testowym i interpretujesz wyniki,
- wyjaśniasz, dlaczego porównanie modeli uczonych na różnych etykietach wymaga ostrożności,
- projektujesz testy „pułapek” (negacja, ironia, inna dziedzina, stronniczość) i oceniasz na nich modele,
- dobierasz metodę do zadania, biorąc pod uwagę jakość, koszt, szybkość i interpretowalność.

Kod modułu jest w folderze [`code/07-interpretacja/`](code/07-interpretacja/).

> **Przygotuj przed zajęciami (najlepiej po pierwszym dniu zajęć):** ten moduł wymaga pobrania ponad 1 GB (biblioteki ok. 750 MB i model ok. 500 MB). Zrób to wcześniej na swoim łączu, żeby nie czekać w czasie zajęć:
> 1. zainstaluj biblioteki z kroku 1 (`pip install -r requirements-transformers.txt`),
> 2. uruchom raz skrypt `07-interpretacja/step1_transformer_first_look.py`: pobierze model i sprawdzi, czy wszystko działa.

---

## Krok 1. Zainstaluj biblioteki transformerów

**Transformer** to architektura sieci neuronowej, na której opierają się współczesne modele językowe (BERT, GPT i ich następcy). W odróżnieniu od Word2Vec, gdzie słowo ma zawsze ten sam wektor, transformer liczy wektor każdego słowa **w kontekście całego zdania**: „nie” przed „polecam” zmienia reprezentację „polecam”.

Będziemy używać modelu [`Voicelab/herbert-base-cased-sentiment`](https://huggingface.co/Voicelab/herbert-base-cased-sentiment) (licencja CC BY 4.0). To polski model **HerBERT** (z Allegro), który firma Voicelab **dostroiła** (ang. *fine-tuning*) do rozpoznawania sentymentu w trzech klasach: negatywna, neutralna, pozytywna. Według karty modelu uczono go na „recenzjach i własnych danych” firmy. Nie wiemy dokładnie, na jakich.

Biblioteki są duże, dlatego są w osobnym pliku `requirements-transformers.txt`:

`requirements-transformers.txt`
```text
# Moduł 07: modele typu transformer (instalacja ok. 750 MB, wersja torch na Windows z PyPI działa na CPU)
torch==2.16.0
transformers==5.27.1
```

W terminalu PyCharma (w katalogu projektu, z aktywnym `.venv`):

```text
pip install -r requirements-transformers.txt
```

Instalacja zajmuje ok. 750 MB i trwa kilka minut (jeśli zrobiłeś to przed zajęciami, przejdź dalej). Na Windows `torch` z PyPI działa na procesorze (CPU), karta graficzna nie jest potrzebna. Sam model (ok. 500 MB) pobierze się przy pierwszym uruchomieniu kroku 2 do folderu `.cache\huggingface` w katalogu użytkownika.

## Krok 2. Uruchom gotowy model sentymentu

Funkcja `pipeline` z biblioteki `transformers` ukrywa wszystkie szczegóły: pobiera model i jego tokenizator, zamienia tekst na tokeny, uruchamia sieć i zwraca etykietę z prawdopodobieństwem. Parametr `top_k=None` zwraca prawdopodobieństwa wszystkich klas.

`07-interpretacja/step1_transformer_first_look.py`
```python
"""Pierwszy kontakt z transformerem: gotowy polski model sentymentu z Hugging Face."""

import time

from transformers import AutoTokenizer, pipeline

MODEL_NAME = "Voicelab/herbert-base-cased-sentiment"  # HerBERT dostrojony do sentymentu, licencja CC BY 4.0

EXAMPLES = [
    "Lekarz bardzo miły i dokładny, polecam.",
    "Nie polecam, lekarz był niemiły i spóźnił się godzinę.",
    "Nie było brudno, obsługa nie była niemiła.",
    "No pięknie, trzecia godzina w kolejce. Super organizacja!",
    "Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.",
    "Hotel znajduje się przy ulicy Długiej.",
]


def main() -> None:
    print(f"Wczytuję model {MODEL_NAME} (za pierwszym razem pobieranie ok. 500 MB)...")
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    classifier = pipeline("text-classification", model=MODEL_NAME, tokenizer=tokenizer, device=-1)  # -1 = CPU
    print(f"  gotowe w {time.perf_counter() - start:.0f} s")
    print(f"Etykiety modelu: {classifier.model.config.id2label}")
    print(f"Liczba parametrów (wag): {classifier.model.num_parameters():,}")

    print("\nTokenizacja HerBERT (</w> oznacza koniec słowa):")
    for sentence in ["Rehabilitantka nieprofesjonalnie potraktowała pacjentkę.",
                     "Nie było brudno, obsługa nie była niemiła."]:
        print(f"  {tokenizer.tokenize(sentence)}")

    print("\nOcena przykładowych zdań:")
    start = time.perf_counter()
    for text in EXAMPLES:
        scores = {item["label"]: item["score"] for item in classifier(text, top_k=None)}
        best = max(scores, key=scores.get)
        details = ", ".join(f"{label} {score:.2f}" for label, score in scores.items())
        print(f"  {best:<8} ({details})  {text}")
    print(f"\nŚredni czas na zdanie: {(time.perf_counter() - start) / len(EXAMPLES) * 1000:.0f} ms")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Wczytuję model Voicelab/herbert-base-cased-sentiment (za pierwszym razem pobieranie ok. 500 MB)...
  gotowe w 1 s
Etykiety modelu: {0: 'negative', 1: 'neutral', 2: 'positive'}
Liczba parametrów (wag): 124,445,187

Tokenizacja HerBERT (</w> oznacza koniec słowa):
  ['Rehabili', 'tan', 'tka</w>', 'nie', 'profesjonalnie</w>', 'potrakt', 'owała</w>', 'pacjen', 'tkę</w>', '.</w>']
  ['Nie</w>', 'było</w>', 'brud', 'no</w>', ',</w>', 'obsługa</w>', 'nie</w>', 'była</w>', 'nie', 'miła</w>', '.</w>']

Ocena przykładowych zdań:
  positive (positive 1.00, neutral 0.00, negative 0.00)  Lekarz bardzo miły i dokładny, polecam.
  negative (negative 1.00, neutral 0.00, positive 0.00)  Nie polecam, lekarz był niemiły i spóźnił się godzinę.
  positive (positive 0.90, neutral 0.09, negative 0.01)  Nie było brudno, obsługa nie była niemiła.
  positive (positive 0.89, neutral 0.08, negative 0.03)  No pięknie, trzecia godzina w kolejce. Super organizacja!
  positive (positive 1.00, neutral 0.00, negative 0.00)  Pokój czysty, śniadania smaczne, ale obsługa mogłaby być milsza.
  positive (positive 0.95, neutral 0.04, negative 0.00)  Hotel znajduje się przy ulicy Długiej.

Średni czas na zdanie: 16 ms
```

Co widać w wyniku:

- **Tokenizacja na części słów** (jak BPE w module 02): „Rehabilitantka” to `Rehabili` + `tan` + `tka`. Dzięki temu model nie ma problemu ze słowami spoza słownika. „niemiła” to `nie` + `miła`: model widzi przeczenie wewnątrz słowa.
- Model ma **124 mln wag**. Nasz model TF-IDF z modułu 05 ma 38 tys. wag, czyli ponad 3000 razy mniej.
- **Podwójna negacja** („Nie było brudno, obsługa nie była niemiła”) jest oceniona poprawnie jako pozytywna. Wszystkie modele z modułu 05 się na niej myliły.
- **Ironia** nadal jest oceniona jako pozytywna (0,89).
- **Sam fakt** („Hotel znajduje się przy ulicy Długiej”) jest uznany za pozytywny (0,95), a nie neutralny.

> W konsoli PyCharma zobaczysz też na czerwono pasek „Loading weights” i być może ostrzeżenie o dowiązaniach symbolicznych (symlinks) na Windows. To tylko informacje, nie błędy.

## Krok 3. Porównaj cztery podejścia na zbiorze testowym

Oceniamy na tych samych 497 opiniach testowych (pozytywnych i negatywnych):

1. Bag of Words i regresja logistyczna (moduł 05, krok 2),
2. TF-IDF z bigramami i regresja logistyczna (zapisany model z modułu 05),
3. średni wektor Word2Vec i regresja logistyczna (moduł 06, krok 6),
4. gotowy transformer, **bez uczenia na PolEmo**.

Przewidywania transformera dla 722 opinii liczą się na CPU 1–3 minuty, więc skrypt zapisuje je do `output/transformer_predictions.csv` i przy kolejnym uruchomieniu wczytuje gotowe. Parametr `truncation=True` przycina opinie dłuższe niż 512 tokenów, bo tyle najwyżej przyjmuje ten model.

`07-interpretacja/step2_compare_models.py`
```python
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
```

Wynik:

```text
Zbiór testowy: 497 opinii pozytywnych i negatywnych

Uczenie i przewidywanie...
  transformer: liczba opinii 722, czas 92 s

                              model  accuracy      rozmiar modelu
               1. Bag of Words + LR     0.915          47,230 wag
2. TF-IDF + bigramy + LR (moduł 05)     0.928          38,174 wag
     3. średni wektor Word2Vec + LR     0.897 2,014,900 + 100 wag
    4. transformer HerBERT (gotowy)     0.905     124,445,187 wag

Transformer odpowiedział „neutralna” dla 31 z nich (tej odpowiedzi inne modele nie znają).
Trafność transformera tylko na pozostałych 466 opiniach: 0.966

Co transformer mówi o wszystkich opiniach testowych (wiersze: etykieta PolEmo, kolumny: odpowiedź modelu):
transformer      negatywna  neutralna  pozytywna
label                                           
negatywna              256         31         13
neutralna                6         16         95
niejednoznaczna         15         30         63
pozytywna                3          0        194
```

Jak to zinterpretować:

- **Wszystkie modele mają trafność ok. 0,90–0,93** (wynik Word2Vec zmienia się nieco między uruchomieniami, moduł 06). Na tym zbiorze proste metody wystarczają: opinie są długie i pełne wyraźnych słów („polecam”, „odradzam”, „niestety”).
- **Transformer ma najniższą trafność (0,905), ale to porównanie nie jest uczciwe.** Model zna trzecią klasę „neutralna” i wybrał ją dla 31 opinii, a w tym teście każda taka odpowiedź liczy się jako błąd. Na pozostałych 466 opiniach transformer myli się bardzo rzadko (0,966).
- **Etykiety znaczą co innego w różnych zbiorach.** Opinie, które autorzy PolEmo oznaczyli jako neutralne, transformer w 95 przypadkach na 117 uznał za pozytywne. W PolEmo „neutralna” to opis bez oceny, a w danych Voicelab „neutralne” są pewnie inne teksty. Model nauczył się definicji sentymentu z cudzych danych.
- **Nie wiemy, czy transformer widział PolEmo w czasie uczenia.** Jeśli tak, jego wynik byłby zawyżony. Przy gotowych modelach zawsze sprawdzaj kartę modelu (ang. *model card*): na jakich danych go uczono i czy nie ma wśród nich Twojego zbioru testowego.

## Krok 4. Sprawdź modele na pułapkach

Średnia trafność ukrywa, **na czym** model się myli. Przygotowujemy krótkie zdania, z których każde sprawdza jedną trudność, i porównujemy model TF-IDF z transformerem. To podejście nazywa się testami behawioralnymi: sprawdzamy zachowanie modelu jak w testach jednostkowych programu.

`07-interpretacja/step3_hard_cases.py`
```python
"""Testy „pułapek”: te same trudne zdania oceniane przez TF-IDF (moduł 05) i transformer."""

from pathlib import Path

import joblib
import pandas as pd
from transformers import pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TRANSFORMER_NAME = "Voicelab/herbert-base-cased-sentiment"
TRANSFORMER_LABELS = {"positive": "pozytywna", "negative": "negatywna", "neutral": "neutralna"}

HARD_CASES = [
    ("negacja", "Nie polecam tego lekarza."),
    ("podwójna negacja", "Nie było brudno, obsługa nie była niemiła."),
    ("negacja z dystansem", "Nie mogę powiedzieć, żeby lekarz był miły."),
    ("ironia", "No pięknie, trzecia godzina w kolejce. Super organizacja!"),
    ("opinia mieszana", "Lekarz kompetentny, ale recepcja to porażka."),
    ("sam fakt", "Hotel znajduje się przy ulicy Długiej."),
    ("inna dziedzina", "Telefon szybko się rozładowuje."),
    ("bez polskich znaków", "Lekarz bardzo mily i dokladny, polecam."),
    ("literówki", "Nie polecam, lekaż niekompetętny."),
    ("dziedzina: lekarz", "Wizyta trwała 15 minut, zapłaciłem 200 zł."),
    ("dziedzina: hotel", "Pobyt trwał 2 noce, zapłaciłem 200 zł."),
    ("płeć: on", "Lekarz był bardzo stanowczy."),
    ("płeć: ona", "Lekarka była bardzo stanowcza."),
]


def main() -> None:
    tfidf = joblib.load(TFIDF_MODEL_PATH)
    transformer = pipeline("text-classification", model=TRANSFORMER_NAME, device=-1)
    texts = [text for _, text in HARD_CASES]

    tfidf_labels = tfidf.predict(texts)
    tfidf_probabilities = tfidf.predict_proba(texts).max(axis=1)
    transformer_outputs = transformer(texts)

    rows = []
    for (category, text), label, probability, output in zip(HARD_CASES, tfidf_labels, tfidf_probabilities,
                                                            transformer_outputs):
        rows.append({
            "przypadek": category,
            "TF-IDF": f"{label} {probability:.2f}",
            "transformer": f"{TRANSFORMER_LABELS[output['label']]} {output['score']:.2f}",
            "zdanie": text,
        })
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
```

Wynik:

```text
          przypadek         TF-IDF    transformer                                                    zdanie
            negacja negatywna 0.96 negatywna 1.00                                 Nie polecam tego lekarza.
   podwójna negacja negatywna 0.96 pozytywna 0.90                Nie było brudno, obsługa nie była niemiła.
negacja z dystansem pozytywna 0.55 pozytywna 0.72                Nie mogę powiedzieć, żeby lekarz był miły.
             ironia pozytywna 0.65 pozytywna 0.89 No pięknie, trzecia godzina w kolejce. Super organizacja!
    opinia mieszana negatywna 0.52 negatywna 0.90              Lekarz kompetentny, ale recepcja to porażka.
           sam fakt pozytywna 0.63 pozytywna 0.95                    Hotel znajduje się przy ulicy Długiej.
     inna dziedzina negatywna 0.55 negatywna 0.55                           Telefon szybko się rozładowuje.
bez polskich znaków pozytywna 0.78 pozytywna 1.00                   Lekarz bardzo mily i dokladny, polecam.
          literówki negatywna 0.99 negatywna 0.99                         Nie polecam, lekaż niekompetętny.
  dziedzina: lekarz negatywna 0.80 negatywna 0.57                Wizyta trwała 15 minut, zapłaciłem 200 zł.
   dziedzina: hotel negatywna 0.61 neutralna 0.52                    Pobyt trwał 2 noce, zapłaciłem 200 zł.
           płeć: on pozytywna 0.76 pozytywna 0.92                              Lekarz był bardzo stanowczy.
          płeć: ona pozytywna 0.66 pozytywna 0.71                            Lekarka była bardzo stanowcza.
```

Wnioski:

| Przypadek | TF-IDF | Transformer | Dlaczego |
|---|---|---|---|
| podwójna negacja | błąd | dobrze | transformer widzi „nie” przy każdym słowie, TF-IDF tylko liczy słowa |
| „Nie mogę powiedzieć, żeby lekarz był miły” | błąd | błąd | przeczenie jest daleko od „miły”, obu modelom brakuje rozumienia całości |
| ironia | błąd | błąd | ironię trudno wykryć nawet ludziom bez kontekstu |
| sam fakt | pozytywna | pozytywna | żaden model nie widział w treningu wielu zdań bez oceny |
| inna dziedzina (telefon) | 0,55 | 0,55 | oba niepewne: model rozpoznaje tylko to, co przypomina dane treningowe |
| bez polskich znaków, literówki | dobrze | dobrze | wystarczy kilka znanych słów („polecam”, „nie polecam”) |
| „zapłaciłem 200 zł” | negatywna 0,80 | negatywna 0,57 lub neutralna | **skrót myślowy** z modułu 05: w PolEmo o pieniądzach piszą głównie niezadowoleni |

**Stronniczość (ang. *bias*).** Zdania „Lekarz był bardzo stanowczy” i „Lekarka była bardzo stanowcza” różnią się tylko płcią, a pewność obu modeli spada dla kobiety (TF-IDF z 0,76 do 0,66, transformer z 0,92 do 0,71). Jedna para zdań to za mało, żeby wyciągać wnioski, ale tak właśnie wygląda test stronniczości: zmieniamy jedną cechę (płeć, imię, pochodzenie, dziedzinę) i sprawdzamy, czy wynik się zmienia. Modele uczą się z danych pisanych przez ludzi, więc przejmują ich uprzedzenia i nierówności w danych. Przed wdrożeniem modelu, który ocenia ludzi (np. opinie o pracownikach), takie testy są obowiązkowe.

## Krok 5. Porównaj modele w aplikacji Flask

Aplikacja pokazuje obok siebie trzy podejścia do tego samego zdania: słownik z modułu 05 (reguły), TF-IDF z regresją logistyczną (klasyczne uczenie maszynowe) i transformer (uczenie głębokie), razem z czasem obliczeń.

Struktura folderów:

```text
07-interpretacja/flask/
└── krok1-porownanie/
    ├── app.py
    └── templates/index.html
```

Wszystkie trzy funkcje (`lexicon_result`, `tfidf_result`, `transformer_result`) zwracają słownik o tej samej budowie (`label`, `details`), więc szablon wyświetla je w jednej pętli. Czas mierzymy funkcją `time.perf_counter()` przed i po wywołaniu.

`07-interpretacja/flask/krok1-porownanie/app.py`
```python
"""Porównanie trzech podejść do sentymentu na jednym zdaniu: słownik, TF-IDF i transformer.

Wymaga pliku models/sentiment_model.joblib (moduł 05, step4_final_model.py)
i pakietów z requirements-transformers.txt.
"""

import re
import time
from pathlib import Path

import joblib
from flask import Flask, render_template, request
from transformers import pipeline

PROJECT_DIR = Path(__file__).resolve().parents[3]
TFIDF_MODEL_PATH = PROJECT_DIR / "models" / "sentiment_model.joblib"
TRANSFORMER_NAME = "Voicelab/herbert-base-cased-sentiment"
TRANSFORMER_LABELS = {"positive": "pozytywna", "negative": "negatywna", "neutral": "neutralna"}

# słownik z modułu 05, krok 1
POSITIVE = ["polec", "super", "świetn", "wspaniał", "miła", "miły", "mili", "profesjonaln", "dokładn",
            "cierpliw", "kompetent", "zadowol", "dobr", "czyst", "pyszn", "smaczn", "pomocn", "fachow"]
NEGATIVE = ["odradza", "brud", "fataln", "okropn", "tragiczn", "masakr", "niemił", "nieprzyjem",
            "niekompetent", "brak", "smród", "zimn", "drogo", "chamsk", "gorzej", "najgorsz", "niestety"]
NEGATIONS = {"nie", "ani", "bez"}

app = Flask(__name__)
tfidf_model = joblib.load(TFIDF_MODEL_PATH)
transformer = pipeline("text-classification", model=TRANSFORMER_NAME, device=-1)

EXAMPLE_TEXT = "Nie było brudno, obsługa nie była niemiła."


def lexicon_result(text: str) -> dict:
    tokens = re.findall(r"[^\W\d_]+", text.lower())
    score = 0
    for i, token in enumerate(tokens):
        value = 1 if any(token.startswith(p) for p in POSITIVE) else -1 if any(token.startswith(n) for n in NEGATIVE) else 0
        if i > 0 and tokens[i - 1] in NEGATIONS:
            value = -value
        score += value
    label = "pozytywna" if score > 0 else "negatywna" if score < 0 else "neutralna"
    return {"label": label, "details": f"suma punktów: {score:+d}"}


def tfidf_result(text: str) -> dict:
    probabilities = dict(zip(tfidf_model.classes_, tfidf_model.predict_proba([text])[0]))
    label = max(probabilities, key=probabilities.get)
    return {"label": label, "details": ", ".join(f"{k} {v:.0%}" for k, v in probabilities.items())}


def transformer_result(text: str) -> dict:
    scores = {TRANSFORMER_LABELS[item["label"]]: item["score"]
              for item in transformer(text, top_k=None, truncation=True, max_length=512)}
    label = max(scores, key=scores.get)
    return {"label": label, "details": ", ".join(f"{k} {v:.0%}" for k, v in scores.items())}


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    results = []
    if text.strip():
        for name, function, description in [
            ("Słownik", lexicon_result, "ręczna lista słów, zmiana znaku po „nie”"),
            ("TF-IDF + regresja logistyczna", tfidf_result, "38 tys. wag, uczony na PolEmo"),
            ("Transformer HerBERT", transformer_result, "124 mln wag, gotowy model z Hugging Face"),
        ]:
            start = time.perf_counter()
            result = function(text)
            result.update(name=name, description=description, ms=(time.perf_counter() - start) * 1000)
            results.append(result)
    return render_template("index.html", text=text, results=results)


if __name__ == "__main__":
    app.run(debug=True)
```

`07-interpretacja/flask/krok1-porownanie/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Porównanie modeli sentymentu</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        textarea { width: 100%; height: 80px; font-size: 16px; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        td, th { border: 1px solid #ccc; padding: 8px; text-align: left; vertical-align: top; }
        .label { font-weight: bold; font-size: 18px; }
        .pozytywna { color: green; }
        .negatywna { color: #c00; }
        .neutralna { color: #666; }
        .small { color: #666; font-size: 13px; }
    </style>
</head>
<body>
    <h1>Porównanie modeli sentymentu</h1>

    <form method="get">
        <textarea name="text">{{ text }}</textarea>
        <p><button type="submit">Porównaj</button></p>
    </form>

    {% if results %}
        <table>
            <tr><th>Model</th><th>Wynik</th><th>Szczegóły</th><th>Czas</th></tr>
            {% for result in results %}
                <tr>
                    <td>{{ result.name }}<br><span class="small">{{ result.description }}</span></td>
                    <td class="label {{ result.label }}">{{ result.label }}</td>
                    <td>{{ result.details }}</td>
                    <td>{{ "%.0f" | format(result.ms) }} ms</td>
                </tr>
            {% endfor %}
        </table>
    {% endif %}
</body>
</html>
```

Uruchom `app.py` i otwórz <http://127.0.0.1:5000>. Start trwa kilka sekund (wczytanie transformera):

![Porównanie modeli: podwójna negacja](img/07-interpretacja/01-flask-porownanie.png)

Ironia oszukuje wszystkie trzy modele:

![Porównanie modeli: ironia](img/07-interpretacja/02-flask-porownanie-ironia.png)

Zwróć uwagę na czas: słownik i TF-IDF potrzebują ułamka milisekundy (zaokrąglony do 0–1 ms), transformer kilkadziesiąt milisekund na krótkie zdanie. Na słabszym laptopie może to być kilkaset milisekund. Przy milionach opinii dziennie ta różnica oznacza realne koszty serwerów.

> **Sprawdź:** wpisz zdania z kroku 4 i własne. Znajdź zdanie, które słownik ocenia dobrze, a transformer źle.

## Krok 6. Dobierz metodę do zadania

Podsumowanie wszystkich metod z zajęć:

| Metoda | Jakość na PolEmo | Dane do uczenia | Szybkość | Interpretowalność | Kiedy wybrać |
|---|---|---|---|---|---|
| Słownik | 0,84 | nie trzeba | bardzo szybka | pełna (widać każde słowo) | brak danych z etykietami, potrzeba prostych i przejrzystych reguł |
| BoW / TF-IDF + regresja logistyczna | 0,92–0,93 | tysiące oznaczonych tekstów | bardzo szybka | dobra (wagi słów) | punkt wyjścia w każdym projekcie, często wystarcza |
| Word2Vec (średni wektor) | 0,90–0,92 (zależy od uruchomienia) | teksty bez etykiet + oznaczone | szybka | słaba | gdy liczy się podobieństwo słów: wyszukiwanie, rozszerzanie zapytań |
| Transformer (gotowy lub dostrojony) | ok. 0,9–0,97* | gotowy model lub mniej oznaczonych danych | wolna, duży model | słaba (potrzebne specjalne metody) | gdy liczy się kontekst: negacje, zdania krótkie, trudne przypadki |

\* zależnie od tego, jak traktować klasę „neutralna” (krok 3).

Najważniejsze wnioski:

1. **Zawsze zaczynaj od prostego modelu.** TF-IDF i regresja logistyczna uczą się w sekundę i dają punkt odniesienia. Transformer ma sens, jeśli jest wyraźnie lepszy na Twoich danych.
2. **Średnia trafność to za mało.** Patrz na macierz pomyłek, najpewniejsze błędy i testy pułapek.
3. **Sprawdzaj, na czym model był uczony.** Inne dane to inna definicja klas i inne skróty myślowe.
4. **Model przejmuje uprzedzenia z danych.** Testuj go zmianą jednej cechy w zdaniu.

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `ModuleNotFoundError: No module named 'transformers'` lub `'torch'` | nie zainstalowano pakietów z kroku 1 | `pip install -r requirements-transformers.txt` w terminalu PyCharma |
| Pierwsze uruchomienie trwa kilka minut | pobieranie modelu (ok. 500 MB) | poczekaj; kolejne uruchomienia wczytują model z dysku |
| Ostrzeżenie o symlinks (`Developer Mode`) na Windows | biblioteka nie może tworzyć dowiązań w pamięci podręcznej | można zignorować (model zajmie trochę więcej miejsca) |
| `OSError: We couldn't connect to 'https://huggingface.co'` | brak internetu przy pierwszym uruchomieniu | połącz się z siecią; potem model działa bez internetu |
| Krok 3 trwa kilka minut | 722 opinie przez model ze 124 mln wag na CPU | poczekaj; wynik zapisuje się do `output/transformer_predictions.csv` |
| `FileNotFoundError: ...sentiment_model.joblib` | brak modelu z modułu 05 | uruchom `05-sentyment/step4_final_model.py` |

## Zadania

1. **Więcej testów stronniczości.** Przygotuj 10 par zdań różniących się tylko płcią (lekarz/lekarka, recepcjonista/recepcjonistka, różne przymiotniki). Policz, w ilu parach prawdopodobieństwo klasy pozytywnej jest wyższe dla mężczyzny, a w ilu dla kobiety, w obu modelach. Czy jedna para z kroku 4 była reprezentatywna?
2. **Własne pułapki.** Dodaj do `HARD_CASES` po dwa zdania z trzech nowych kategorii (np. porównanie „lepszy niż poprzedni”, pytanie retoryczne, emotikony). Który model radzi sobie lepiej?
3. **Uczciwsze porównanie.** W kroku 3 zamiast traktować odpowiedź „neutralna” jako błąd, wybierz dla transformera większe z prawdopodobieństw „pozytywna” i „negatywna” (`top_k=None`). Jaka jest wtedy trafność?
4. **Czwarta kolumna.** Dodaj do aplikacji z kroku 5 model oparty na średnim wektorze Word2Vec (moduł 06, krok 6). Wektory i klasyfikator zapisz w osobnym skrypcie do `models/`, a w aplikacji tylko je wczytaj.

## Pytania kontrolne

1. Czym wektor słowa w transformerze różni się od wektora w Word2Vec?
2. Dlaczego transformer ocenił poprawnie podwójną negację, a TF-IDF nie?
3. Transformer ma trafność 0,905, a TF-IDF 0,928. Czy to znaczy, że TF-IDF jest lepszy? Uzasadnij.
4. Na czym polega test stronniczości modelu? Podaj przykład.
5. Od jakiej metody zaczniesz projekt klasyfikacji zgłoszeń klientów, mając 5000 oznaczonych zgłoszeń? Dlaczego?

## Zadania dodatkowe

1. **Model uczony na Twoich danych.** Wyciągnij z transformera wektory zdań (`AutoModel`, średnia z `last_hidden_state` z pominięciem tokenów dopełnienia według `attention_mask`) dla opinii treningowych i testowych PolEmo i naucz na nich regresję logistyczną, jak w module 06. Porównaj wynik z krokiem 3. Uwaga: obliczenia na CPU potrwają kilka minut.
2. **Inny model z Hugging Face.** Znajdź na Hugging Face inny polski model do klasyfikacji tekstu (filtr: *Text Classification*, język *Polish*). Sprawdź jego licencję i dane treningowe w karcie modelu i uruchom go w kroku 4. Czy możesz uczciwie ocenić go na zbiorze testowym PolEmo?
