# 03. Bag of Words

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** zamienić teksty na wektory liczb modelem Bag of Words, najpierw własnym kodem, potem w scikit-learn, i porównywać dokumenty podobieństwem cosinusowym.
**Czas:** ~90 min. **Wymagania:** [moduł 02](02-tokenizacja.md).

**Efekty uczenia się.** Po ukończeniu modułu:
- implementujesz model Bag of Words od zera w czystym Pythonie,
- budujesz macierz dokument–słowo w scikit-learn (`CountVectorizer`) i rozróżniasz `fit`, `transform` i `fit_transform`,
- wyjaśniasz, czym jest macierz rzadka i dlaczego oszczędza pamięć,
- ograniczasz słownik parametrami `min_df`, `max_df`, `max_features`, `stop_words` i `ngram_range`,
- liczysz podobieństwo cosinusowe ręcznie i w scikit-learn,
- wyszukujesz podobne dokumenty i interpretujesz mapę podobieństwa korpusu,
- wskazujesz ograniczenia Bag of Words.

Kod modułu jest w folderze [`code/03-bag-of-words/`](code/03-bag-of-words/).

---

## Idea: worek słów

Model uczenia maszynowego potrzebuje liczb, a nie tekstu. **Bag of Words** (BoW, „worek słów”) to najprostszy sposób zamiany tekstu na liczby:

1. Budujemy **słownik**: listę wszystkich słów, które występują w korpusie.
2. Każdy dokument zamieniamy na **wektor** o długości słownika. Na pozycji odpowiadającej danemu słowu wpisujemy, ile razy to słowo wystąpiło w dokumencie.

Wszystkie wektory razem tworzą **macierz dokument–słowo**: wiersz to dokument, kolumna to słowo. Nazwa „worek” mówi, co tracimy: wrzucamy słowa do worka, więc zostaje informacja, *jakie* słowa wystąpiły i *ile razy*, ale ginie ich *kolejność*.

## Krok 1. Zaimplementuj Bag of Words od zera

Zanim użyjemy gotowej biblioteki, zbudujemy model sami, żeby było jasne, co dzieje się w środku. Korpus to cztery krótkie opinie. Funkcja `build_vocabulary` zbiera słowa ze wszystkich dokumentów do zbioru (`set`) i sortuje je, a `vectorize` liczy wystąpienia każdego słowa ze słownika (`list.count`). W wersji **binarnej** zapisujemy tylko, czy słowo wystąpiło (1), czy nie (0).

`03-bag-of-words/step1_bow_from_scratch.py`
```python
"""Bag of Words od zera: słownik, wektory liczności i wektory binarne w czystym Pythonie."""

import re

import pandas as pd

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def build_vocabulary(documents: list[str]) -> list[str]:
    """Słownik: wszystkie różne słowa z korpusu, posortowane alfabetycznie."""
    words = set()
    for document in documents:
        words.update(tokenize(document))
    return sorted(words)


def vectorize(document: str, vocabulary: list[str], binary: bool = False) -> list[int]:
    """Wektor Bag of Words: dla każdego słowa ze słownika liczba jego wystąpień w dokumencie."""
    tokens = tokenize(document)
    vector = [tokens.count(word) for word in vocabulary]
    if binary:
        vector = [1 if count > 0 else 0 for count in vector]
    return vector


def main() -> None:
    vocabulary = build_vocabulary(DOCUMENTS)
    print(f"Słownik ({len(vocabulary)} słów): {vocabulary}\n")

    names = [f"D{i}" for i in range(1, len(DOCUMENTS) + 1)]
    for name, document in zip(names, DOCUMENTS):
        print(f"{name}: {document}")

    counts = pd.DataFrame([vectorize(d, vocabulary) for d in DOCUMENTS], index=names, columns=vocabulary)
    print("\nMacierz dokument–słowo (liczba wystąpień):")
    print(counts.to_string())

    binary = pd.DataFrame([vectorize(d, vocabulary, binary=True) for d in DOCUMENTS], index=names, columns=vocabulary)
    print("\nWersja binarna (czy słowo wystąpiło):")
    print(binary.to_string())

    new_document = "Pani doktor nie była miła, wręcz niegrzeczna."
    print(f"\nNowy dokument: {new_document}")
    print(f"Wektor: {vectorize(new_document, vocabulary)}")
    unknown = [t for t in tokenize(new_document) if t not in vocabulary]
    print(f"Słowa spoza słownika (pominięte): {unknown}")

    first, second = "Nie było drogo, było smacznie.", "Było drogo, nie było smacznie."
    print("\nBag of Words gubi kolejność słów:")
    print(f"  „{first}” → {sorted(tokenize(first))}")
    print(f"  „{second}” → {sorted(tokenize(second))}")
    print(f"  Te same wektory: {sorted(tokenize(first)) == sorted(tokenize(second))}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Słownik (9 słów): ['bardzo', 'był', 'była', 'doktor', 'lekarz', 'miła', 'miły', 'nie', 'pani']

D1: Lekarz był bardzo miły.
D2: Lekarz nie był miły.
D3: Bardzo miła pani doktor.
D4: Pani doktor była miła, bardzo miła!

Macierz dokument–słowo (liczba wystąpień):
    bardzo  był  była  doktor  lekarz  miła  miły  nie  pani
D1       1    1     0       0       1     0     1    0     0
D2       0    1     0       0       1     0     1    1     0
D3       1    0     0       1       0     1     0    0     1
D4       1    0     1       1       0     2     0    0     1

Wersja binarna (czy słowo wystąpiło):
    bardzo  był  była  doktor  lekarz  miła  miły  nie  pani
D1       1    1     0       0       1     0     1    0     0
D2       0    1     0       0       1     0     1    1     0
D3       1    0     0       1       0     1     0    0     1
D4       1    0     1       1       0     1     0    0     1

Nowy dokument: Pani doktor nie była miła, wręcz niegrzeczna.
Wektor: [0, 0, 1, 1, 0, 1, 0, 1, 1]
Słowa spoza słownika (pominięte): ['wręcz', 'niegrzeczna']

Bag of Words gubi kolejność słów:
  „Nie było drogo, było smacznie.” → ['było', 'było', 'drogo', 'nie', 'smacznie']
  „Było drogo, nie było smacznie.” → ['było', 'było', 'drogo', 'nie', 'smacznie']
  Te same wektory: True
```

Zwróć uwagę na trzy rzeczy:

- W D4 słowo `miła` wystąpiło dwa razy, więc w wersji z licznościami ma wartość 2, a w binarnej 1.
- Nowy dokument zamieniamy na wektor **według starego słownika**. Słowa, których model nie widział (`wręcz`, `niegrzeczna`), po prostu znikają. To ważna cecha: model działa tylko na słowach, które poznał podczas budowy słownika.
- Dwa zdania o przeciwnym sensie mają identyczny wektor. Bag of Words nie widzi, do którego słowa odnosi się „nie”.

## Krok 2. Użyj `CountVectorizer` z scikit-learn

W scikit-learn Bag of Words to klasa `CountVectorizer`. Ma ten sam interfejs co inne elementy biblioteki:

| Metoda | Co robi | Kiedy używać |
|---|---|---|
| `fit(teksty)` | buduje słownik | na danych treningowych |
| `transform(teksty)` | zamienia teksty na wektory według istniejącego słownika | na nowych danych (testowych, od użytkownika) |
| `fit_transform(teksty)` | `fit` i `transform` naraz | na danych treningowych |

Po `fit` słownik jest w atrybucie `vocabulary_` (słowo → numer kolumny), a `get_feature_names_out()` zwraca słowa w kolejności kolumn.

`03-bag-of-words/step2_countvectorizer.py`
```python
"""Bag of Words w scikit-learn: CountVectorizer, wzorzec tokenów, nowe dokumenty i n-gramy."""

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
NAMES = ["D1", "D2", "D3", "D4"]


def show_matrix(vectorizer: CountVectorizer, matrix) -> None:
    frame = pd.DataFrame(matrix.toarray(), index=NAMES[:matrix.shape[0]],
                         columns=vectorizer.get_feature_names_out())
    print(frame.to_string())


def main() -> None:
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(DOCUMENTS)  # fit: buduje słownik, transform: tworzy wektory
    print(f"Typ wyniku: {type(matrix).__name__}, kształt: {matrix.shape}")
    print(f"Słownik (słowo → numer kolumny): {vectorizer.vocabulary_}\n")
    show_matrix(vectorizer, matrix)

    sentence = ["Lekarz z przychodni w Lesznie był miły i pomocny."]
    print(f"\nDomyślny wzorzec tokenów: {vectorizer.token_pattern}")
    print(f"Tokeny dla „{sentence[0]}”:")
    print(f"  domyślny wzorzec: {CountVectorizer().fit(sentence).get_feature_names_out()}")
    one_letter = CountVectorizer(token_pattern=r"(?u)\b\w+\b")  # \w+ zamiast \w\w+: także słowa 1-literowe
    print(f"  wzorzec \\b\\w+\\b:  {one_letter.fit(sentence).get_feature_names_out()}")

    new_document = ["Pani doktor nie była miła, wręcz niegrzeczna."]
    print(f"\nNowy dokument: {new_document[0]}")
    print("transform (słownik bez zmian, nowe słowa są pomijane):")
    print(f"  {vectorizer.transform(new_document).toarray()[0]}")

    bigrams = CountVectorizer(ngram_range=(1, 2))
    matrix = bigrams.fit_transform(DOCUMENTS[:2])
    print(f"\nUnigramy i bigramy, ngram_range=(1, 2), dokumenty D1 i D2 ({matrix.shape[1]} kolumn):")
    show_matrix(bigrams, matrix)

    custom_stop = CountVectorizer(stop_words=["był", "była", "pani"])
    matrix = custom_stop.fit_transform(DOCUMENTS)
    print("\nZ własną listą stop words (był, była, pani):")
    show_matrix(custom_stop, matrix)


if __name__ == "__main__":
    main()
```

Wynik:

```text
Typ wyniku: csr_matrix, kształt: (4, 9)
Słownik (słowo → numer kolumny): {'lekarz': 4, 'był': 1, 'bardzo': 0, 'miły': 6, 'nie': 7, 'miła': 5, 'pani': 8, 'doktor': 3, 'była': 2}

    bardzo  był  była  doktor  lekarz  miła  miły  nie  pani
D1       1    1     0       0       1     0     1    0     0
D2       0    1     0       0       1     0     1    1     0
D3       1    0     0       1       0     1     0    0     1
D4       1    0     1       1       0     2     0    0     1

Domyślny wzorzec tokenów: (?u)\b\w\w+\b
Tokeny dla „Lekarz z przychodni w Lesznie był miły i pomocny.”:
  domyślny wzorzec: ['był' 'lekarz' 'lesznie' 'miły' 'pomocny' 'przychodni']
  wzorzec \b\w+\b:  ['był' 'i' 'lekarz' 'lesznie' 'miły' 'pomocny' 'przychodni' 'w' 'z']

Nowy dokument: Pani doktor nie była miła, wręcz niegrzeczna.
transform (słownik bez zmian, nowe słowa są pomijane):
  [0 0 1 1 0 1 0 1 1]

Unigramy i bigramy, ngram_range=(1, 2), dokumenty D1 i D2 (11 kolumn):
    bardzo  bardzo miły  był  był bardzo  był miły  lekarz  lekarz był  lekarz nie  miły  nie  nie był
D1       1            1    1           1         0       1           1           0     1    0        0
D2       0            0    1           0         1       1           0           1     1    1        1

Z własną listą stop words (był, była, pani):
    bardzo  doktor  lekarz  miła  miły  nie
D1       1       0       1     0     1    0
D2       0       0       1     0     1    1
D3       1       1       0     1     0    0
D4       1       1       0     2     0    0
```

Co widać w wyniku:

- Macierz z `CountVectorizer` jest identyczna z naszą z kroku 1. `CountVectorizer` domyślnie zamienia litery na małe i usuwa interpunkcję.
- Wynik ma typ `csr_matrix`. To **macierz rzadka** (więcej w kroku 3). Żeby ją wypisać jako tabelę, zamieniamy ją na zwykłą tablicę metodą `toarray()`.
- **Pułapka dla języka polskiego:** domyślny wzorzec `\b\w\w+\b` bierze tylko słowa z co najmniej dwóch znaków. Znikają więc `i`, `w`, `z`, `a`, `o`. Zwykle to nie szkodzi (to stop words), ale warto o tym wiedzieć. W dalszych krokach ustawiamy własny wzorzec przez parametr `token_pattern`.
- `ngram_range=(1, 2)` dodaje do słownika bigramy. Już dla dwóch krótkich zdań kolumn jest 11 zamiast 6, ale pojawia się `lekarz nie` i `nie był`, które odróżniają D2 od D1.
- `stop_words` przyjmuje listę słów do pominięcia.

## Krok 3. Zbuduj macierz dla wszystkich opinii

Teraz 5783 opinie PolEmo. Słownik ma kilkadziesiąt tysięcy słów, a jedna opinia zawiera ich średnio ok. 100. Prawie wszystkie komórki macierzy to zera.

**Macierz rzadka** (sparse matrix) zapisuje tylko komórki niezerowe: ich wartości i pozycje. Format CSR (Compressed Sparse Row) używa trzech tablic: `data` (wartości), `indices` (numery kolumn) i `indptr` (gdzie zaczyna się każdy wiersz). Skrypt porównuje, ile pamięci zajęłaby zwykła macierz (każda komórka to 8 bajtów), a ile zajmuje rzadka.

Słownik ograniczamy parametrami:

| Parametr | Znaczenie |
|---|---|
| `min_df=5` | pomiń słowa, które wystąpiły w mniej niż 5 dokumentach (rzadkie, często literówki) |
| `max_df=0.5` | pomiń słowa, które wystąpiły w ponad 50% dokumentów (zbyt częste, by odróżniać dokumenty) |
| `max_features=5000` | zostaw 5000 słów o największej łącznej liczbie wystąpień |

`min_df` i `max_df` dotyczą **częstości dokumentowej** (document frequency), czyli liczby dokumentów, w których słowo wystąpiło, a nie łącznej liczby wystąpień. Liczba całkowita oznacza liczbę dokumentów, a ułamek część wszystkich dokumentów.

`03-bag-of-words/step3_sparse_matrix.py`
```python
"""Bag of Words dla wszystkich opinii: macierz rzadka i ograniczanie słownika."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"  # słowa z liter, także 1-literowe (jak w modułach 01 i 02)


def describe(name: str, vectorizer: CountVectorizer, texts: list[str]) -> dict:
    matrix = vectorizer.fit_transform(texts)
    rows, columns = matrix.shape
    return {
        "settings": name,
        "columns": columns,
        "non_zero": matrix.nnz,
        "density_%": matrix.nnz / (rows * columns) * 100,
        "dense_MB": rows * columns * 8 / 1024 ** 2,  # 8 bajtów na liczbę int64
        "sparse_MB": (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 1024 ** 2,
    }


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    vectorizer = CountVectorizer(token_pattern=TOKEN_PATTERN)
    matrix = vectorizer.fit_transform(texts)
    print(f"Macierz: {matrix.shape[0]} opinii × {matrix.shape[1]:,} słów")
    print(f"Niezerowych komórek: {matrix.nnz:,}")

    first = matrix[0]  # wiersz pierwszej opinii, nadal w formacie rzadkim
    words = vectorizer.get_feature_names_out()
    print(f"\nPierwsza opinia: {texts[0][:90]}...")
    print(f"Niezerowe pozycje w wektorze: {first.nnz} z {matrix.shape[1]:,}")
    pairs = sorted(zip(first.indices, first.data), key=lambda pair: -pair[1])[:8]
    print("Najczęstsze słowa w tej opinii: " + ", ".join(f"{words[i]} ({count})" for i, count in pairs))

    settings = [
        ("bez ograniczeń", CountVectorizer(token_pattern=TOKEN_PATTERN)),
        ("min_df=2", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)),
        ("min_df=5", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=5)),
        ("min_df=5, max_df=0.5", CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=5, max_df=0.5)),
        ("max_features=5000", CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000)),
        ("ngram_range=(1, 2)", CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2))),
        ("ngram_range=(1, 2), min_df=5", CountVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=5)),
    ]
    table = pd.DataFrame([describe(name, v, texts) for name, v in settings])
    print("\nWpływ ustawień na rozmiar macierzy:")
    print(table.round(3).to_string(index=False))

    # częstość dokumentowa (document frequency): w ilu opiniach wystąpiło słowo
    document_frequency = (matrix > 0).sum(axis=0).A1 / matrix.shape[0]
    removed = [(words[i], document_frequency[i]) for i in document_frequency.argsort()[::-1] if document_frequency[i] > 0.5]
    print("\nSłowa usunięte przez max_df=0.5 (występują w ponad połowie opinii):")
    print("  " + ", ".join(f"{word} ({share:.0%})" for word, share in removed))


if __name__ == "__main__":
    main()
```

Wynik:

```text
Macierz: 5783 opinii × 65,363 słów
Niezerowych komórek: 513,758

Pierwsza opinia: Super lekarz i człowiek przez duże C . Bardzo duże doświadczenie i trafne diagnozy . Wielk...
Niezerowe pozycje w wektorze: 81 z 65,363
Najczęstsze słowa w tej opinii: i (5), jest (4), duże (3), do (3), że (3), mamy (3), niego (3), bardzo (2)

Wpływ ustawień na rozmiar macierzy:
                    settings  columns  non_zero  density_%  dense_MB  sparse_MB
              bez ograniczeń    65363    513758      0.136  2883.867      5.902
                    min_df=2    29026    477421      0.284  1280.650      5.486
                    min_df=5    11981    433149      0.625   528.611      4.979
        min_df=5, max_df=0.5    11971    390627      0.564   528.170      4.492
           max_features=5000     5000    381669      1.320   220.604      4.390
          ngram_range=(1, 2)   438913   1149625      0.045 19365.188     13.178
ngram_range=(1, 2), min_df=5    26022    642644      0.427  1148.111      7.377

Słowa usunięte przez max_df=0.5 (występują w ponad połowie opinii):
  i (90%), w (90%), na (85%), nie (79%), z (79%), do (70%), się (69%), to (65%), jest (57%), że (51%)
```

Wnioski:

- Wypełnionych jest ok. 0,1% komórek. Zwykła macierz zajęłaby prawie 3 GB pamięci, a rzadka zajmuje 6 MB.
- `min_df=2` usuwa ponad połowę słownika: to słowa użyte w jednej opinii (pamiętasz prawo Zipfa z modułu 01?). `min_df=5` zostawia 12 tysięcy słów, czyli mniej niż 1/5 słownika, a liczba niezerowych komórek spada tylko o 16%. Usuwamy wiele kolumn, ale mało informacji.
- `max_df=0.5` usuwa tylko 10 słów, ale za to bardzo częstych: `i`, `w`, `na`, `nie`, `z`... Wśród nich jest `nie`, ważne dla sentymentu. Każdy parametr trzeba sprawdzić pod kątem zadania.
- Same bigramy bez ograniczeń dają 439 tysięcy kolumn. Z `min_df=5` zostaje 26 tysięcy, co już da się wykorzystać w modelu.

Te ustawienia przydadzą się w module 05, gdzie na macierzy BoW wytrenujemy klasyfikator sentymentu.

## Krok 4. Porównaj dokumenty podobieństwem cosinusowym

Skoro dokumenty są wektorami, możemy mierzyć, jak bardzo są do siebie podobne. Najczęściej używa się **podobieństwa cosinusowego**, czyli cosinusa kąta między wektorami:

```text
cos(A, B) = (A · B) / (|A| · |B|)
```

- `A · B` (iloczyn skalarny) to suma iloczynów odpowiadających sobie pozycji: dla każdego słowa mnożymy liczby jego wystąpień w obu dokumentach i sumujemy,
- `|A|` (długość wektora) to pierwiastek z sumy kwadratów pozycji.

Wynik dla wektorów BoW (liczby nieujemne) jest z przedziału od 0 (brak wspólnych słów) do 1 (te same proporcje słów). Podobieństwo cosinusowe nie zależy od długości dokumentu: dokument powtórzony dwa razy ma podobieństwo 1 do oryginału. Dzięki temu krótką opinię można porównać z długą.

Przykład dla D1 i D2: wspólne są 3 słowa (`lekarz`, `był`, `miły`), po jednym wystąpieniu, więc `D1 · D2 = 3`. Oba dokumenty mają po 4 słowa, więc `|D1| = |D2| = √4 = 2`. Stąd `cos(D1, D2) = 3 / (2 · 2) = 0,75`.

W drugiej części skryptu szukamy w opiniach PolEmo tych najbardziej podobnych do zapytania. Zapytanie zamieniamy na wektor metodą `transform` (słownik zbudowany na opiniach), liczymy podobieństwo do wszystkich opinii naraz, a `argsort()[::-1]` zwraca numery opinii od najbardziej podobnej.

`03-bag-of-words/step4_cosine_similarity.py`
```python
"""Podobieństwo cosinusowe: ręcznie, w scikit-learn i do wyszukiwania podobnych opinii."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = sorted(STOP_WORDS - KEEP_FOR_SENTIMENT)

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
QUERY = "Pokój był brudny, a obsługa niemiła. Nie polecam tego hotelu."
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """cos(a, b) = (a · b) / (|a| · |b|)"""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def most_similar(vectorizer: CountVectorizer, reviews: pd.DataFrame, query: str, top_n: int = 3) -> None:
    matrix = vectorizer.fit_transform(reviews["sentence"])
    similarities = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    for index in similarities.argsort()[::-1][:top_n]:
        label = LABEL_NAMES[reviews.iloc[index]["target"]]
        print(f"  {similarities[index]:.3f} [{label}] {reviews.iloc[index]['sentence'][:110]}...")


def main() -> None:
    vectorizer = CountVectorizer()
    matrix = vectorizer.fit_transform(DOCUMENTS).toarray()
    d1, d2, d3, d4 = matrix
    print("Ręcznie:")
    print(f"  D1 · D2 = {d1 @ d2},  |D1| = {np.linalg.norm(d1):.3f},  |D2| = {np.linalg.norm(d2):.3f}")
    print(f"  cos(D1, D2) = {cosine(d1, d2):.3f}")
    print(f"  cos(D1, D3) = {cosine(d1, d3):.3f}")
    print(f"  cos(D3, D4) = {cosine(d3, d4):.3f}")

    names = ["D1", "D2", "D3", "D4"]
    similarity = pd.DataFrame(cosine_similarity(matrix), index=names, columns=names)
    print("\nscikit-learn, cosine_similarity (wszystkie pary):")
    print(similarity.round(3).to_string())

    reviews = pd.read_csv(TRAIN_PATH)
    print(f"\nZapytanie: {QUERY}")

    print("\nNajbardziej podobne opinie, wszystkie słowa:")
    most_similar(CountVectorizer(token_pattern=TOKEN_PATTERN), reviews, QUERY)

    print("\nNajbardziej podobne opinie, bez stop words:")
    most_similar(CountVectorizer(token_pattern=TOKEN_PATTERN, stop_words=CUSTOM_STOP_WORDS), reviews, QUERY)


if __name__ == "__main__":
    main()
```

Wynik:

```text
Ręcznie:
  D1 · D2 = 3,  |D1| = 2.000,  |D2| = 2.000
  cos(D1, D2) = 0.750
  cos(D1, D3) = 0.250
  cos(D3, D4) = 0.884

scikit-learn, cosine_similarity (wszystkie pary):
       D1    D2     D3     D4
D1  1.000  0.75  0.250  0.177
D2  0.750  1.00  0.000  0.000
D3  0.250  0.00  1.000  0.884
D4  0.177  0.00  0.884  1.000

Zapytanie: Pokój był brudny, a obsługa niemiła. Nie polecam tego hotelu.

Najbardziej podobne opinie, wszystkie słowa:
  0.409 [negatywna] Był em w tym hotelu 14 dni z biurem podróży Itaka i nie polecam tego hotelu . Nie był em jeszcze w tak złym ho...
  0.387 [negatywna] Lokalizacja okropna . Krzyki z pokojów , grupka nastolatków pijąca piwo do 5 rano , a obsługa nic sobie z tego...
  0.385 [negatywna] Tragiczna obsługa w recepcji ! Czekałem 2 godz na zarezerwowany wcześniej pokój . Przy wymeldowaniu recepcjoni...

Najbardziej podobne opinie, bez stop words:
  0.479 [negatywna] Był em w tym hotelu 14 dni z biurem podróży Itaka i nie polecam tego hotelu . Nie był em jeszcze w tak złym ho...
  0.454 [negatywna] Tragiczna obsługa w recepcji ! Czekałem 2 godz na zarezerwowany wcześniej pokój . Przy wymeldowaniu recepcjoni...
  0.454 [negatywna] Korzystała m z usług tego hotelu raz jeden . . . . skradziono mi bagaż i laptopa . Nie polecam . Zamki w drzwi...
```

Co widać w wyniku:

- **D1 i D2 są do siebie bardzo podobne (0,75)**, choć mają przeciwny wydźwięk. **D2 i D3 mają podobieństwo 0**, choć obie mówią o uprzejmości lekarza: „miły” i „miła” to dla BoW zupełnie różne słowa, a „lekarz” i „doktor” też. BoW porównuje napisy, a nie znaczenia. Lematyzacja (moduł 02) połączyłaby „miły” i „miła”; „lekarza” i „doktora” połączy dopiero Word2Vec (moduł 06).
- Znalezione opinie pasują do zapytania: wszystkie są negatywne i dotyczą hotelu. Po usunięciu stop words wyniki są podobne, ale podobieństwa wyższe, bo liczą się słowa niosące treść.
- W wersji ze wszystkimi słowami na podobieństwo wpływają też słowa typu „w”, „z”, „tego”. W module 04 zobaczysz, jak TF-IDF automatycznie zmniejsza ich wagę zamiast usuwać je według listy.

## Krok 5. Narysuj mapę podobieństwa utworów

Na koniec porównamy wszystkie 18 utworów z korpusu Wolnych Lektur. Każdy utwór zamieniamy na wektor BoW (5000 najczęstszych słów), liczymy podobieństwo każdej pary i rysujemy **mapę ciepła** (heatmap): im jaśniejszy kolor, tym bardziej podobne utwory. Porównujemy dwa warianty: ze wszystkimi słowami i bez stop words.

`03-bag-of-words/step5_books_similarity.py`
```python
"""Podobieństwo utworów literackich w modelu Bag of Words: mapa ciepła."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def similarity_matrix(vectorizer: CountVectorizer, texts: list[str], labels: list[str]) -> pd.DataFrame:
    matrix = vectorizer.fit_transform(texts)
    return pd.DataFrame(cosine_similarity(matrix), index=labels, columns=labels)


def most_similar_pairs(similarity: pd.DataFrame, top_n: int = 5) -> list[tuple[str, str, float]]:
    pairs = []
    labels = list(similarity.index)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            pairs.append((labels[i], labels[j], similarity.iloc[i, j]))
    return sorted(pairs, key=lambda pair: -pair[2])[:top_n]


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    short_titles = [title.split(", czyli")[0] for title in sources["title"]]  # „Pan Tadeusz, czyli...” → „Pan Tadeusz”
    labels = [f"{i}. {title} ({author.split()[-1]})"
              for i, (title, author) in enumerate(zip(short_titles, sources["author"]), start=1)]

    variants = {
        "wszystkie słowa": CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000),
        "bez stop words": CountVectorizer(token_pattern=TOKEN_PATTERN, max_features=5000,
                                          stop_words=sorted(STOP_WORDS)),
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, (name, vectorizer) in zip(axes, variants.items()):
        similarity = similarity_matrix(vectorizer, texts, labels)
        off_diagonal = similarity.values[~np.eye(len(labels), dtype=bool)]  # bez par „utwór sam ze sobą”
        print(f"\n{name}: podobieństwo od {off_diagonal.min():.3f} do {off_diagonal.max():.3f}")
        print("Najbardziej podobne pary:")
        for first, second, value in most_similar_pairs(similarity):
            print(f"  {value:.3f}  {first}  ↔  {second}")

        image = ax.imshow(similarity, cmap="viridis")
        numbers = [str(i) for i in range(1, len(labels) + 1)]
        ax.set_xticks(range(len(labels)), numbers, fontsize=8)  # na osi X tylko numery utworów
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else numbers, fontsize=8)
        ax.set_title(f"Podobieństwo cosinusowe BoW: {name}")
        fig.colorbar(image, ax=ax, shrink=0.7)

    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "books_similarity.png", dpi=110)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'books_similarity.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text

wszystkie słowa: podobieństwo od 0.902 do 0.994
Najbardziej podobne pary:
  0.994  6. Ogniem i mieczem, tom pierwszy (Sienkiewicz)  ↔  7. Ogniem i mieczem, tom drugi (Sienkiewicz)
  0.993  11. Krzyżacy, tom pierwszy (Sienkiewicz)  ↔  12. Krzyżacy, tom drugi (Sienkiewicz)
  0.993  17. Nad Niemnem, tom pierwszy (Orzeszkowa)  ↔  18. Nad Niemnem, tom drugi (Orzeszkowa)
  0.993  9. Potop, tom drugi (Sienkiewicz)  ↔  10. Potop, tom trzeci (Sienkiewicz)
  0.993  14. Ziemia obiecana, tom pierwszy (Reymont)  ↔  15. Ziemia obiecana, tom drugi (Reymont)

bez stop words: podobieństwo od 0.235 do 0.914
Najbardziej podobne pary:
  0.914  11. Krzyżacy, tom pierwszy (Sienkiewicz)  ↔  12. Krzyżacy, tom drugi (Sienkiewicz)
  0.912  3. Lalka, tom pierwszy (Prus)  ↔  4. Lalka, tom drugi (Prus)
  0.889  8. Potop, tom pierwszy (Sienkiewicz)  ↔  9. Potop, tom drugi (Sienkiewicz)
  0.879  14. Ziemia obiecana, tom pierwszy (Reymont)  ↔  15. Ziemia obiecana, tom drugi (Reymont)
  0.875  17. Nad Niemnem, tom pierwszy (Orzeszkowa)  ↔  18. Nad Niemnem, tom drugi (Orzeszkowa)

Wykres zapisany: C:\Users\...\nlp-zajecia\output\books_similarity.png
```

![Mapa podobieństwa utworów w modelu Bag of Words](img/03-bag-of-words/05-books-similarity.png)

Zwróć uwagę na skale kolorów: są różne na obu wykresach.

- **Ze wszystkimi słowami** każde dwa utwory są podobne w ponad 90%. Wektory są zdominowane przez „i”, „się”, „w”, które w każdym polskim tekście występują w podobnych proporcjach. Mimo to widać już jasne kwadraty: tomy tej samej powieści i powieści historyczne Sienkiewicza (6–12).
- **Bez stop words** różnice są wyraźne: podobieństwa wynoszą od 0,24 do 0,91. Najbardziej podobne są tomy tej samej powieści (wspólni bohaterowie i miejsca). „Dziady” (2) najbardziej różnią się od reszty: to dramat, a nie powieść. „W pustyni i w puszczy” (13) różni się od pozostałych powieści Sienkiewicza, bo dzieje się w innych czasach i miejscach.

Bag of Words, mimo prostoty, uchwycił, które teksty są o tym samym. Nie wiedział nic o autorach i gatunkach.

---

## Ograniczenia Bag of Words

| Ograniczenie | Przykład z tego modułu | Co pomaga |
|---|---|---|
| Ginie kolejność słów | „Nie było drogo, było smacznie” = „Było drogo, nie było smacznie” | n-gramy (krok 2), modele sekwencyjne |
| Różne formy to różne słowa | `miły` ≠ `miła`, cos(D2, D3) = 0 | lematyzacja (moduł 02) |
| Synonimy to różne słowa | `lekarz` ≠ `doktor` | Word2Vec (moduł 06) |
| Częste słowa dominują | podobieństwo utworów > 0,9 ze wszystkimi słowami | stop words, TF-IDF (moduł 04) |
| Ogromny, rzadki wektor | 65 tysięcy kolumn, 0,1% wypełnienia | `min_df`, `max_features`, macierze rzadkie |
| Nowe słowa są ignorowane | `wręcz`, `niegrzeczna` | większy korpus treningowy, tokenizacja podwyrazowa (moduł 02) |

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `MemoryError` albo komputer bardzo zwalnia | wywołanie `toarray()` na dużej macierzy (np. 5783 × 65 363) | `toarray()` tylko dla małych macierzy lub pojedynczych wierszy; scikit-learn działa na macierzach rzadkich bezpośrednio |
| `NotFittedError: ... Vocabulary not fitted` | wywołanie `transform` przed `fit` | najpierw `fit` lub `fit_transform` na danych treningowych |
| Nowy dokument ma wektor z samych zer | żadne jego słowo nie występuje w słowniku | sprawdź, czy słownik zbudowano na podobnych tekstach; zobacz, czy `min_df` nie jest zbyt wysokie |
| Brak słów `i`, `w`, `z` w słowniku | domyślny `token_pattern` pomija słowa 1-znakowe | `token_pattern=r"(?u)\b\w+\b"` |
| `AttributeError: ... has no attribute 'stop_words_'` | przykład ze starszej dokumentacji lub internetu; atrybut usunięto w nowszych wersjach scikit-learn | policz częstość dokumentową sam, jak w kroku 3 |
| Wykres mapy ciepła jest ucięty | małe okno wykresu | powiększ okno albo otwórz plik `output/books_similarity.png` |

## Zadania

1. **Wersja binarna.** Dodaj w `step4_cosine_similarity.py` wariant `CountVectorizer(binary=True)` i policz cos(D1, D2), cos(D3, D4). Czym różnią się wyniki od wersji z licznościami? Kiedy wersja binarna może być lepsza?
2. **Lematyzacja a podobieństwo.** Zlematyzuj dokumenty D1–D4 spaCy (moduł 02, krok 4) i policz macierz podobieństwa jeszcze raz. Jak zmieniło się cos(D2, D3) i cos(D3, D4)? Które ograniczenie z tabeli powyżej rozwiązała lematyzacja, a które nadal zostało?
3. **Własne zapytania.** Zmień `QUERY` w kroku 4 na opinię pozytywną o lekarzu napisaną własnymi słowami. Czy znalezione opinie są pozytywne? Dodaj wariant z `ngram_range=(1, 2)` i `min_df=2`. Czy wyniki się poprawiły?
4. **Najbardziej charakterystyczne słowa utworu.** Dla „Pana Tadeusza” wypisz 20 słów z największą liczbą wystąpień w macierzy BoW bez stop words (`max_features=5000`). Czy opisują treść utworu? Porównasz je z wynikiem TF-IDF w module 04.

## Pytania kontrolne

1. Czym jest macierz dokument–słowo? Co oznacza wiersz, kolumna i wartość w komórce?
2. Dlaczego na danych testowych używamy `transform`, a nie `fit_transform`?
3. Co oznaczają `min_df=5` i `max_df=0.5`? Podaj po jednym przykładzie słowa, które każdy z nich usunie z opinii PolEmo.
4. Policz ręcznie podobieństwo cosinusowe wektorów `[1, 1, 0]` i `[1, 0, 1]`.
5. Wymień trzy ograniczenia Bag of Words i sposób na każde z nich.

## Zadania dodatkowe

1. **Kto to napisał?** Podziel każdy utwór na fragmenty po 2000 słów. Dla każdego fragmentu znajdź najbardziej podobny fragment z *innego* utworu (BoW bez stop words) i sprawdź, czy jest tego samego autora. W ilu procentach przypadków autor się zgadza? To najprostszy klasyfikator autorstwa (metoda najbliższego sąsiada).
2. **Rozmiar a czas.** Zmierz czas `fit_transform` i rozmiar macierzy (`nnz`) dla `ngram_range` równego (1, 1), (1, 2) i (1, 3) na opiniach PolEmo. Jak rośnie liczba kolumn? Jaka wartość `min_df` utrzyma słownik trigramów poniżej 50 tysięcy kolumn?
3. **Analizator znaków.** `CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))` dzieli tekst na n-gramy **znakowe**. Policz z jego pomocą cos(D2, D3) i cos(D3, D4). Dlaczego „miły” i „miła” są teraz częściowo podobne?
