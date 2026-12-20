# 06. Word2Vec

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** zrozumieć, jak słowa zamienia się w gęste wektory znaczeniowe, wytrenować model Word2Vec w Gensim i zbadać go w aplikacji Flask.
**Czas:** ~130 min. **Wymagania:** [moduł 03](03-bag-of-words.md), [moduł 05](05-sentyment.md) (zapisany model sentymentu, do porównania w kroku 6).

**Efekty uczenia się.** Po ukończeniu modułu:
- wyjaśniasz hipotezę dystrybucyjną i różnicę między wektorami rzadkimi (BoW, TF-IDF) a gęstymi (embeddings),
- trenujesz model Word2Vec w Gensim i dobierasz jego parametry (`vector_size`, `window`, `min_count`, `sg`, `epochs`),
- porównujesz warianty CBOW i Skip-gram oraz wpływ szerokości okna kontekstu,
- wyszukujesz słowa podobne, rozwiązujesz analogie i interpretujesz wyniki, także błędne,
- wizualizujesz wektory słów metodą PCA,
- budujesz wektor dokumentu z wektorów słów i porównujesz go z TF-IDF w klasyfikacji sentymentu.

W Bag of Words i TF-IDF każde słowo to osobna kolumna. „Lekarz” i „doktor” są dla tych modeli tak samo różne jak „lekarz” i „szabla”: wektory nie mają wspólnych niezerowych pozycji. W tym module słowa dostają **wektory znaczeniowe** (word embeddings): krótkie (100–300 liczb), gęste (prawie żadna liczba nie jest zerem), a słowa o podobnym znaczeniu mają podobne wektory.

Kod modułu jest w folderze [`code/06-word2vec/`](code/06-word2vec/).

---

# Część A. Od kontekstu do wektora

## Krok 1. Opisz słowo przez jego sąsiadów

**Hipoteza dystrybucyjna:** słowa występujące w podobnych kontekstach mają podobne znaczenie. Jeśli nie znasz słowa „fryc”, ale widzisz zdania „nowy fryc w warsztacie”, „fryc pomylił narzędzia”, „fryc dopiero uczy się rzemiosła”, domyślasz się, że chodzi o nowicjusza.

Najprostsza realizacja tej idei to **macierz współwystąpień**: dla każdego słowa liczymy, ile razy inne słowa pojawiły się w jego **oknie kontekstu** (tu 2 słowa w lewo i 2 w prawo). Wiersz macierzy to wektor słowa.

`06-word2vec/step1_cooccurrence.py`
```python
"""Hipoteza dystrybucyjna na małym przykładzie: słowo opisane przez słowa z jego otoczenia."""

from collections import Counter

import numpy as np
import pandas as pd

SENTENCES = [
    "kot pije mleko w kuchni",
    "pies pije wodę w kuchni",
    "kot je karmę z miski",
    "pies je karmę z miski",
    "kot śpi na kanapie",
    "pies śpi na kanapie",
    "samochód stoi w garażu",
    "samochód jedzie po drodze",
    "rower stoi w garażu",
    "rower jedzie po drodze",
]
WINDOW = 2  # ile słów w lewo i w prawo uznajemy za kontekst


def cooccurrence_matrix(sentences: list[str], window: int) -> pd.DataFrame:
    """Dla każdego słowa liczy, ile razy inne słowa wystąpiły w jego oknie kontekstu."""
    counts: dict[str, Counter] = {}
    for sentence in sentences:
        tokens = sentence.split()
        for i, word in enumerate(tokens):
            context = tokens[max(0, i - window):i] + tokens[i + 1:i + 1 + window]
            counts.setdefault(word, Counter()).update(context)
    return pd.DataFrame(counts).fillna(0).astype(int).T.sort_index().sort_index(axis=1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    matrix = cooccurrence_matrix(SENTENCES, WINDOW)
    print(f"Macierz współwystąpień (okno ±{WINDOW}), wybrane wiersze i kolumny:")
    columns = ["pije", "je", "śpi", "mleko", "wodę", "karmę", "na", "stoi", "jedzie", "w", "po"]
    print(matrix.loc[["kot", "pies", "samochód", "rower"], columns])

    print(f"\nKażde słowo to wektor o długości {matrix.shape[1]} (tyle, ile różnych słów w korpusie).")
    print("Podobieństwo cosinusowe wektorów kontekstu:")
    for first, second in [("kot", "pies"), ("samochód", "rower"), ("kot", "samochód"), ("mleko", "wodę")]:
        print(f"  {first:>9} – {second:<9} {cosine(matrix.loc[first].values, matrix.loc[second].values):.2f}")

    print("\n„kot” i „pies” nie występują razem w żadnym zdaniu, ale mają podobne konteksty.")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Macierz współwystąpień (okno ±2), wybrane wiersze i kolumny:
          pije  je  śpi  mleko  wodę  karmę  na  stoi  jedzie  w  po
kot          1   1    1      1     0      1   1     0       0  0   0
pies         1   1    1      0     1      1   1     0       0  0   0
samochód     0   0    0      0     0      0   0     1       1  1   1
rower        0   0    0      0     0      0   0     1       1  1   1

Każde słowo to wektor o długości 21 (tyle, ile różnych słów w korpusie).
Podobieństwo cosinusowe wektorów kontekstu:
        kot – pies      0.83
   samochód – rower     1.00
        kot – samochód  0.00
      mleko – wodę      0.75

„kot” i „pies” nie występują razem w żadnym zdaniu, ale mają podobne konteksty.
```

„kot” i „pies” nigdy nie stoją obok siebie, a mają podobieństwo 0,83, bo otaczają je te same słowa („pije”, „je”, „śpi”, „karmę”). „samochód” i „rower” mają identyczne konteksty, więc podobieństwo 1,00.

Wada: wektor ma tyle liczb, ile słów w słowniku (w prawdziwym korpusie dziesiątki tysięcy), i prawie same zera. **Word2Vec** rozwiązuje ten problem: zamiast liczyć współwystąpienia, uczy małą sieć neuronową przewidywać kontekst, a wektory słów (np. 100 liczb) są „wagami” tej sieci.

## Krok 2. Wytrenuj Word2Vec na lekturach

Word2Vec ma dwa warianty:

| Wariant | Zadanie, którego uczy się sieć | Parametr |
|---|---|---|
| **CBOW** (Continuous Bag of Words) | ze słów kontekstu przewidzieć słowo środkowe | `sg=0` |
| **Skip-gram** | ze słowa środkowego przewidzieć słowa kontekstu | `sg=1` |

Sieć sama w sobie nas nie interesuje. Po treningu bierzemy z niej wektory słów: słowa, które pojawiają się w podobnych kontekstach, dostają podobne wektory, bo sieć musi z nich przewidzieć podobne sąsiedztwo.

Trenujemy na 18 utworach z Wolnych Lektur. Word2Vec w Gensim przyjmuje **listę zdań**, a każde zdanie to lista słów. Zdania wydzielamy prostym wyrażeniem regularnym (po kropce, wykrzykniku, pytajniku, średniku, dwukropku i końcu linii), bez lematyzacji.

`06-word2vec/step2_train_word2vec.py`
```python
"""Trening Word2Vec (Gensim) na 18 utworach z Wolnych Lektur i zapis modelu."""

import re
import time
from pathlib import Path

from gensim.models import Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
MODELS_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODELS_DIR / "word2vec_books.model"
WORDS = ["król", "kobieta", "dobry", "koń", "wokulski", "zbyszko"]


def load_book_sentences() -> list[list[str]]:
    """Dzieli utwory na zdania (po . ! ? … ; : i końcu linii) i zdania na słowa małymi literami."""
    sentences = []
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        for fragment in re.split(r"[.!?…;:\n]+", path.read_text(encoding="utf-8")):
            tokens = re.findall(r"[^\W\d_]+", fragment.lower())
            if len(tokens) >= 3:  # pomijamy tytuły rozdziałów i bardzo krótkie fragmenty
                sentences.append(tokens)
    return sentences


def main() -> None:
    sentences = load_book_sentences()
    print(f"Zdania: {len(sentences):,}, słowa: {sum(len(s) for s in sentences):,}")
    print(f"Przykład: {sentences[1000]}")

    start = time.perf_counter()
    model = Word2Vec(
        sentences,
        vector_size=100,  # długość wektora słowa
        window=5,         # kontekst: 5 słów w lewo i 5 w prawo
        min_count=5,      # pomijamy słowa występujące rzadziej niż 5 razy
        sg=0,             # 0 = CBOW, 1 = Skip-gram
        epochs=10,        # ile razy przechodzimy przez cały korpus
        workers=4,        # liczba wątków procesora
        seed=42,
    )
    print(f"Trening: {time.perf_counter() - start:.0f} s, słów w słowniku: {len(model.wv):,}")

    vector = model.wv["król"]
    print(f"\nWektor słowa „król”: {len(vector)} liczb, pierwsze 6: {vector[:6].round(2)}")

    print("\nNajbardziej podobne słowa (podobieństwo cosinusowe):")
    for word in WORDS:
        similar = model.wv.most_similar(word, topn=6)
        print(f"  {word:>9}: " + ", ".join(f"{w} {s:.2f}" for w, s in similar))

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"\nModel zapisany: {MODEL_PATH}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Zdania: 144,236, słowa: 1,767,075
Przykład: ['temu', 'się', 'tylko', 'udało']
Trening: 5 s, słów w słowniku: 30,909

Wektor słowa „król”: 100 liczb, pierwsze 6: [ 0.45 -0.07 -3.55 -0.52  0.93  0.47]

Najbardziej podobne słowa (podobieństwo cosinusowe):
       król: książę 0.83, chmielnicki 0.81, mistrz 0.79, hetman 0.77, radziwiłł 0.76, bohun 0.75
    kobieta: piękna 0.87, osoba 0.84, młoda 0.83, dziewczyna 0.82, dziwna 0.81, wesoła 0.80
      dobry: zacny 0.86, twój 0.83, wasz 0.82, kawaler 0.81, nasz 0.80, bogaty 0.79
        koń: bok 0.66, powóz 0.66, herbatę 0.66, konia 0.66, wóz 0.65, ulicę 0.64
   wokulski: baron 0.78, ochocki 0.75, winicjusz 0.75, borowiecki 0.73, karol 0.73, rzecki 0.72
    zbyszko: maćko 0.85, staś 0.83, petroniusz 0.83, winicjusz 0.82, czech 0.81, kmicic 0.80

Model zapisany: C:\Users\...\nlp-zajecia\models\word2vec_books.model
```

Wnioski:

- Trening na 1,8 mln słów trwa kilka sekund na zwykłym laptopie.
- Wektor słowa to 100 liczb. Pojedyncze liczby nic nie znaczą, znaczenie ma tylko położenie wektora względem innych.
- Sąsiedzi są sensowni: „król” to „książę”, „hetman”, „mistrz”, Chmielnicki, Radziwiłł i Bohun (władcy i wodzowie z powieści Sienkiewicza). Sąsiedzi „wokulski” i „zbyszko” to inni bohaterowie powieści, bo bohaterów otaczają podobne słowa („rzekł”, „pan”, „spojrzał”).
- „koń” ma za sąsiada „konia”: bez lematyzacji formy jednego słowa mają osobne wektory.

> **Uwaga:** przy `workers` większym niż 1 trening nie jest w pełni powtarzalny (wątki przetwarzają zdania w różnej kolejności). Twoje liczby i część sąsiadów mogą się nieco różnić od podanych.

## Krok 3. Porównaj CBOW i Skip-gram

Trenujemy cztery modele: CBOW i Skip-gram z oknem 5, oraz Skip-gram z oknem 2 i 10.

`06-word2vec/step3_cbow_vs_skipgram.py`
```python
"""Porównanie CBOW i Skip-gram oraz wpływu szerokości okna kontekstu."""

import re
import time
from pathlib import Path

from gensim.models import Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
WORDS = ["dobry", "szabla", "pies", "zamek"]


def load_book_sentences() -> list[list[str]]:
    sentences = []
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        for fragment in re.split(r"[.!?…;:\n]+", path.read_text(encoding="utf-8")):
            tokens = re.findall(r"[^\W\d_]+", fragment.lower())
            if len(tokens) >= 3:
                sentences.append(tokens)
    return sentences


def main() -> None:
    sentences = load_book_sentences()
    variants = {
        "CBOW, okno 5": dict(sg=0, window=5),
        "Skip-gram, okno 5": dict(sg=1, window=5),
        "Skip-gram, okno 2": dict(sg=1, window=2),
        "Skip-gram, okno 10": dict(sg=1, window=10),
    }
    models = {}
    for name, params in variants.items():
        start = time.perf_counter()
        models[name] = Word2Vec(sentences, vector_size=100, min_count=5, epochs=10, workers=4, seed=42, **params)
        print(f"{name:<19} trening {time.perf_counter() - start:4.0f} s")

    for word in WORDS:
        print(f"\n„{word}”")
        for name, model in models.items():
            similar = [w for w, _ in model.wv.most_similar(word, topn=6)]
            print(f"  {name:<19} {', '.join(similar)}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
CBOW, okno 5        trening    5 s
Skip-gram, okno 5   trening   12 s
Skip-gram, okno 2   trening    8 s
Skip-gram, okno 10  trening   18 s

„dobry”
  CBOW, okno 5        zacny, twój, szczęśliwy, wasz, pański, nasz
  Skip-gram, okno 5   zacny, rozumny, uczciwy, poczciwy, roztropny, pracowity
  Skip-gram, okno 2   zacny, podły, jakiż, uczciwy, mądry, sprawiedliwy
  Skip-gram, okno 10  zacny, humor, doskonały, zawołany, grzeczny, przedni

„szabla”
  CBOW, okno 5        zgrabną, wił, okrywała, pokazała, antolka, przechyliła
  Skip-gram, okno 5   przecięła, żupana, głowa, szyja, kula, latarnia
  Skip-gram, okno 2   szyja, złotowłosa, żelazna, dziecinna, boleść, głowa
  Skip-gram, okno 10  przecięła, kula, żupana, katowski, szabli, wierci

„pies”
  CBOW, okno 5        kamień, tur, błędny, student, kochanek, gołąb
  Skip-gram, okno 5   tur, wściekły, szelma, wilk, ogonem, prawy
  Skip-gram, okno 2   tur, wściekły, prawy, kot, tatar, błędny
  Skip-gram, okno 10  tur, ogonem, szelma, wściekły, ukąsi, rozsądny

„zamek”
  CBOW, okno 5        obóz, pułk, staw, dwór, gościniec, tabor
  Skip-gram, okno 5   obóz, powiat, poniewież, most, majdan, wieżę
  Skip-gram, okno 2   obóz, cmentarz, cyrk, gmach, warszawę, podjazd
  Skip-gram, okno 10  powiat, obóz, wyspę, zdobyty, nimby, podjazd
```

Co widać:

- **Skip-gram trenuje się 2–3 razy dłużej** niż CBOW (dla każdego słowa przewiduje osobno każde słowo kontekstu). Zwykle daje lepsze wektory dla słów rzadszych, CBOW jest szybszy i dobry dla słów częstych.
- **Szerokość okna zmienia rodzaj podobieństwa.** Przy oknie 2 sąsiedzi pełnią podobną funkcję w zdaniu („dobry” → „podły”, „mądry”: przymiotniki opisujące ludzi, także o przeciwnym znaczeniu). Przy oknie 10 sąsiedzi są z tego samego tematu („szabla” → „przecięła”, „kula”, „żupana”, „katowski”; „zamek” → „wyspę”, „zdobyty”).
- „szabla” w CBOW ma przypadkowych sąsiadów („zgrabną”, „okrywała”, „pokazała”). Słowo występuje w tekstach głównie w innych formach („szablę”, „szablą”, „szabli”), więc forma mianownika ma mało przykładów.

## Krok 4. Zbadaj podobieństwa i analogie

Gensim udostępnia gotowe operacje na wektorach:

- `similarity(a, b)`: podobieństwo cosinusowe dwóch słów,
- `doesnt_match([...])`: słowo najdalsze od średniej pozostałych („które nie pasuje?”),
- `most_similar(positive=[b, c], negative=[a])`: **analogia** „a jest do b jak c do ?”, liczona jako wektor `b − a + c`. Klasyczny przykład: `kobieta − mężczyzna + król ≈ królowa`.

Model z lektur porównujemy z **wektorami pretrenowanymi**, które są już na Twoim komputerze: model spaCy `pl_core_news_md` (instalowany w module 00) zawiera wektory 300-wymiarowe nauczone na dużym korpusie polskich tekstów z internetu. spaCy przechowuje 20 000 różnych wektorów, a rzadsze słowa (do 500 000) dostają wektor podobnego częstego słowa. Funkcja `load_pretrained_vectors` bierze tylko 20 000 słów z własnym wektorem i zamienia je na obiekt `KeyedVectors` z Gensim, żeby obu modeli używać tak samo.

`06-word2vec/step4_similarity_analogies.py`
```python
"""Podobieństwo, „niepasujące słowo” i analogie: model z lektur a wektory pretrenowane ze spaCy."""

from pathlib import Path

import spacy
from gensim.models import KeyedVectors, Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "word2vec_books.model"

PAIRS = [("kot", "pies"), ("kot", "stół"), ("dobry", "zły"), ("król", "królowa"), ("ojciec", "matka")]
ODD_ONE_OUT = [["kot", "pies", "koń", "stół"], ["oko", "ucho", "ręka", "miasto"], ["ojciec", "matka", "syn", "zamek"]]
# analogia a : b = c : ?  liczona jako  b - a + c
ANALOGIES = [
    ("mężczyzna", "kobieta", "król"),
    ("ojciec", "matka", "syn"),
    ("pan", "pani", "on"),
    ("dobry", "lepszy", "zły"),
    ("Polska", "Warszawa", "Francja"),
]


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory dołączone do modelu spaCy pl_core_news_md, zamienione na obiekt KeyedVectors z Gensim.

    spaCy przechowuje 20 000 różnych wektorów; pozostałe słowa (do 500 000) dzielą wektor
    z podobnym częstym słowem. Bierzemy tylko 20 000 słów, które mają własny wektor, i tylko słowa z liter.
    """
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


def show(name: str, vectors: KeyedVectors) -> None:
    print(f"\n=== {name}: {len(vectors):,} słów, wektory o długości {vectors.vector_size} ===")

    print("Podobieństwo par słów:")
    for first, second in PAIRS:
        if first in vectors and second in vectors:
            print(f"  {first:>9} – {second:<9} {vectors.similarity(first, second):.2f}")

    print("Które słowo nie pasuje?")
    for words in ODD_ONE_OUT:
        print(f"  {', '.join(words)} → {vectors.doesnt_match(words)}")

    print("Analogie (a : b = c : ?):")
    for a, b, c in ANALOGIES:
        if all(word in vectors for word in (a, b, c)):
            answers = vectors.most_similar(positive=[b, c], negative=[a], topn=3)
            print(f"  {a} : {b} = {c} : {', '.join(w for w, _ in answers)}")
        else:
            missing = [word for word in (a, b, c) if word not in vectors]
            print(f"  {a} : {b} = {c} : (brak w słowniku: {', '.join(missing)})")


def main() -> None:
    books = Word2Vec.load(str(MODEL_PATH)).wv  # z modelu bierzemy same wektory słów
    show("Word2Vec z lektur (step2)", books)
    show("Wektory pretrenowane spaCy", load_pretrained_vectors())


if __name__ == "__main__":
    main()
```

Wynik:

```text

=== Word2Vec z lektur (step2): 30,909 słów, wektory o długości 100 ===
Podobieństwo par słów:
        kot – pies      0.69
        kot – stół      0.48
      dobry – zły       0.70
       król – królowa   0.09
     ojciec – matka     0.39
Które słowo nie pasuje?
  kot, pies, koń, stół → stół
  oko, ucho, ręka, miasto → miasto
  ojciec, matka, syn, zamek → zamek
Analogie (a : b = c : ?):
  mężczyzna : kobieta = król : ligia, ona, panienka
  ojciec : matka = syn : siostra, nieszczęsna, rodzina
  pan : pani = on : ona, ligia, sama
  dobry : lepszy = zły : inny, tęższy, gorszy
  Polska : Warszawa = Francja : (brak w słowniku: Polska, Warszawa, Francja)

=== Wektory pretrenowane spaCy: 19,315 słów, wektory o długości 300 ===
Podobieństwo par słów:
        kot – pies      0.84
        kot – stół      0.32
      dobry – zły       0.62
       król – królowa   0.61
     ojciec – matka     0.60
Które słowo nie pasuje?
  kot, pies, koń, stół → stół
  oko, ucho, ręka, miasto → miasto
  ojciec, matka, syn, zamek → zamek
Analogie (a : b = c : ?):
  mężczyzna : kobieta = król : królowa, króla, królowej
  ojciec : matka = syn : córka, żona, siostra
  pan : pani = on : ona, Ona, kobieta
  dobry : lepszy = zły : gorszy, niższy, słaby
  Polska : Warszawa = Francja : Paryż, Kraków, Wrocław
```

Wnioski:

- „Które nie pasuje” działa w obu modelach.
- **Analogie na lekturach nie działają**: „mężczyzna : kobieta = król : ?” daje „ligia”, „ona”, „panienka”. Model z lektur widział 1,8 mln słów, a analogie wymagają setek milionów. W lekturach „król” i „królowa” mają podobieństwo poniżej 0,1: królowa prawie się w nich nie pojawia.
- **Wektory pretrenowane rozwiązują analogie poprawnie**: „królowa”, „córka”, „ona”, „gorszy” (analogia gramatyczna: stopień wyższy), „Paryż”.
- Słownik lektur jest pisany małymi literami (tak przygotowaliśmy dane), dlatego nie ma w nim „Polska” ani „Warszawa”. W spaCy wielkość liter ma znaczenie.
- `dobry` i `zły` mają wysokie podobieństwo (ok. 0,7 w lekturach i 0,62 w spaCy). Przeciwieństwa występują w takich samych kontekstach („był bardzo ... człowiekiem”), więc Word2Vec uznaje je za podobne. Wrócimy do tego w kroku 6.

## Krok 5. Zobacz wektory na wykresie

Wektora o 300 liczbach nie da się narysować. **PCA** (analiza głównych składowych, ang. *principal component analysis*) znajduje dwa kierunki, wzdłuż których punkty najbardziej się różnią, i rzutuje na nie wektory. Część informacji ginie, ale skupiska podobnych słów zwykle są widoczne.

`06-word2vec/step5_visualize.py`
```python
"""Wizualizacja wektorów słów: 300 wymiarów → 2 wymiary metodą PCA."""

from pathlib import Path

import matplotlib.pyplot as plt
import spacy
from gensim.models import KeyedVectors
from sklearn.decomposition import PCA

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"

GROUPS = {
    "zwierzęta": ["kot", "pies", "koń", "ptak", "ryba", "mysz"],
    "miasta": ["Warszawa", "Kraków", "Wrocław", "Poznań", "Gdańsk", "Łódź"],
    "dni tygodnia": ["poniedziałek", "wtorek", "środa", "czwartek", "piątek", "sobota"],
    "zawody": ["lekarz", "nauczyciel", "inżynier", "prawnik", "kierowca", "pielęgniarka"],
    "kolory": ["czerwony", "zielony", "niebieski", "biały", "czarny", "żółty"],
    "uczucia": ["radość", "smutek", "strach", "złość", "miłość", "nadzieja"],
}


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


def main() -> None:
    vectors = load_pretrained_vectors()
    words, groups = [], []
    for group, group_words in GROUPS.items():
        for word in group_words:
            if word in vectors:
                words.append(word)
                groups.append(group)
            else:
                print(f"Pomijam „{word}” – brak w słowniku")

    pca = PCA(n_components=2)
    points = pca.fit_transform(vectors[words])  # macierz: jeden wiersz (300 liczb) na słowo
    print(f"Słów na wykresie: {len(words)}")
    print(f"Część zmienności zachowana w 2 wymiarach: {pca.explained_variance_ratio_.sum():.0%}")

    fig, ax = plt.subplots(figsize=(10, 7.5))
    for index, group in enumerate(GROUPS):
        selected = [i for i, g in enumerate(groups) if g == group]
        ax.scatter(points[selected, 0], points[selected, 1], color=f"C{index}", label=group, s=40)
        for i in selected:
            ax.annotate(words[i], points[i], xytext=(4, 3), textcoords="offset points", fontsize=10)
    ax.set_title("Wektory słów (spaCy pl_core_news_md) rzutowane na 2 wymiary (PCA)")
    ax.set_xlabel("1. składowa główna")
    ax.set_ylabel("2. składowa główna")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "word_vectors_pca.png", dpi=120)
    print(f"Wykres zapisany: {OUTPUT_DIR / 'word_vectors_pca.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Pomijam „mysz” – brak w słowniku
Pomijam „pielęgniarka” – brak w słowniku
Słów na wykresie: 34
Część zmienności zachowana w 2 wymiarach: 37%
Wykres zapisany: C:\Users\...\nlp-zajecia\output\word_vectors_pca.png
```

![Wektory słów po rzutowaniu PCA na dwa wymiary](img/06-word2vec/01-word-vectors-pca.png)

Grupy tworzą wyraźne skupiska, choć model nie dostał żadnych informacji o grupach: dni tygodnia, miasta (prawie w jednym punkcie), kolory, zawody, zwierzęta i uczucia. „ryba” leży z dala od pozostałych zwierząt (inne konteksty: jedzenie, wędkowanie). Dwa wymiary zachowują tylko 37% zmienności, więc odległości na wykresie są przybliżone.

Słów „mysz” i „pielęgniarka” nie ma w 20 000 słów z własnym wektorem. Mały słownik to główne ograniczenie tych wektorów.

## Krok 6. Użyj wektorów do klasyfikacji sentymentu

Teraz trenujemy Word2Vec na opiniach PolEmo (Skip-gram, 20 epok, bo korpus jest mały). Do treningu wektorów nie są potrzebne etykiety.

Żeby sklasyfikować opinię, potrzebujemy **wektora dokumentu**. Najprostszy sposób: **średnia wektorów słów** opinii. Taki wektor (100 lub 300 liczb) podajemy regresji logistycznej, tak jak w module 05 podawaliśmy wektor TF-IDF. Porównujemy wynik z modelem TF-IDF z modułu 05.

`06-word2vec/step6_sentiment_vectors.py`
```python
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
```

Wynik:

```text
Word2Vec na 5783 opiniach: 11 s, słów: 20,149

Najbliższe słowa:
   polecam: odradzam, polecę, nikomu, polecimy, zdecydowanie, polecamy, każdemu
    brudny: brzydki, kurz, farby, pająk, dopełnia, przeciekający, pachniał
      miła: pomocna, obsługa, uprzejma, sympatyczna, kompetentna, przemiła, uczynna
    lekarz: specjalista, urolog, ortopeda, fachowiec, laryngolog, terapeuta, kulturalny
    czekać: poczekać, czekali, dołożą, wymeldować, poczekamy, dopraszać, kolejkach

Podobieństwo „polecam” – „odradzam”: 0.71

Klasyfikacja sentymentu, zbiór testowy (497 opinii), regresja logistyczna:
  średni wektor Word2Vec (PolEmo)      trafność 0.907
  średni wektor spaCy (pretrenowany)   trafność 0.895
  TF-IDF + bigramy (moduł 05)          trafność 0.928
```

Wnioski:

- Sąsiedzi są bardzo trafni dla opinii: „miła” → „pomocna”, „uprzejma”, „sympatyczna”; „lekarz” → „specjalista”, „urolog”, „ortopeda”.
- **Najbliższym sąsiadem „polecam” jest „odradzam”** (podobieństwo ok. 0,7): oba słowa stoją w tym samym miejscu zdania („zdecydowanie ... tego lekarza”). Word2Vec uczy się podobieństwa kontekstu, nie znaczenia. Dla analizy sentymentu to poważna wada.
- „czekać” ma sąsiadów „poczekać”, „czekali”, „kolejkach”. W module 04 wyszukiwarka nie radziła sobie z zapytaniem „długo czekałam na wizytę”. Można by dodać do zapytania słowa podobne (**rozszerzanie zapytania**, ang. *query expansion*).
- Średni wektor Word2Vec daje ok. 0,91, pretrenowany spaCy 0,895, TF-IDF z bigramami 0,928. **Na tym zadaniu TF-IDF wygrywa**: uśrednianie zaciera kolejność słów i „nie polecam” staje się średnią z „nie” i „polecam”, a „polecam” i „odradzam” mają podobne wektory. Wektory 100-wymiarowe mają za to 380 razy mniej cech niż TF-IDF (38 174).

---

# Część B. Aplikacja Flask: eksplorator słów

Struktura folderów:

```text
06-word2vec/flask/
├── krok1-podobne/
│   ├── app.py
│   └── templates/index.html
└── krok2-analogie/
    ├── app.py
    └── templates/index.html
```

Obie aplikacje wczytują model z lektur zapisany w kroku 2 (`models/word2vec_books.model`) i wektory spaCy. Start trwa kilka sekund.

## Krok 7. Szukaj podobnych słów

Aplikacja pokazuje obok siebie najbliższe słowa w obu modelach, z paskiem długości proporcjonalnej do podobieństwa. Każde słowo z wyników jest linkiem: kliknięcie szuka podobnych do niego. Filtr `urlencode` zamienia polskie znaki na zapis dozwolony w adresie (`król` → `kr%C3%B3l`).

Funkcja `similar_words` zwraca `None`, gdy słowa nie ma w słowniku. Bez tego sprawdzenia `most_similar` zgłosiłby wyjątek `KeyError`, a użytkownik zobaczyłby stronę błędu.

`06-word2vec/flask/krok1-podobne/app.py`
```python
"""Eksplorator słów, krok 1: najbardziej podobne słowa w dwóch modelach.

Wymaga pliku models/word2vec_books.model – utwórz go skryptem 06-word2vec/step2_train_word2vec.py.
"""

from pathlib import Path

import spacy
from flask import Flask, render_template, request
from gensim.models import KeyedVectors, Word2Vec

PROJECT_DIR = Path(__file__).resolve().parents[3]
BOOKS_MODEL_PATH = PROJECT_DIR / "models" / "word2vec_books.model"


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory z pl_core_news_md (20 000 słów z własnym wektorem, tylko słowa z liter)."""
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


app = Flask(__name__)
MODELS = {  # oba modele wczytujemy raz, przy starcie aplikacji
    "lektury": Word2Vec.load(str(BOOKS_MODEL_PATH)).wv,
    "spacy": load_pretrained_vectors(),
}
MODEL_NAMES = {"lektury": "Word2Vec z lektur", "spacy": "spaCy (pretrenowany)"}


def similar_words(vectors: KeyedVectors, word: str, top_n: int = 12) -> list[tuple[str, float]] | None:
    """Zwraca listę (słowo, podobieństwo) albo None, gdy słowa nie ma w słowniku."""
    if word not in vectors:
        return None
    return vectors.most_similar(word, topn=top_n)


@app.route("/")
def index():
    word = request.args.get("word", "król").strip()
    results = {name: similar_words(vectors, word) for name, vectors in MODELS.items()} if word else {}
    return render_template("index.html", word=word, results=results, model_names=MODEL_NAMES)


if __name__ == "__main__":
    app.run(debug=True)
```

`06-word2vec/flask/krok1-podobne/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Eksplorator słów</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        input { font-size: 18px; width: 300px; }
        .columns { display: flex; gap: 40px; }
        .column { flex: 1; }
        .row { display: flex; align-items: center; margin: 3px 0; }
        .word { width: 130px; }
        .bar { background: steelblue; height: 16px; margin-right: 6px; }
        .missing { color: #c00; }
    </style>
</head>
<body>
    <h1>Eksplorator słów</h1>
    <p>Wpisz słowo (małymi literami), a zobaczysz słowa o najbardziej podobnych wektorach.</p>

    <form method="get">
        <input name="word" value="{{ word }}">
        <button type="submit">Szukaj</button>
    </form>

    <div class="columns">
        {% for name, similar in results.items() %}
            <div class="column">
                <h2>{{ model_names[name] }}</h2>
                {% if similar is none %}
                    <p class="missing">Słowa „{{ word }}” nie ma w słowniku tego modelu.</p>
                {% else %}
                    {% for other, score in similar %}
                        <div class="row">
                            <span class="word"><a href="?word={{ other | urlencode }}">{{ other }}</a></span>
                            <span class="bar" style="width: {{ (score * 200) | int }}px"></span>
                            <span>{{ "%.2f" | format(score) }}</span>
                        </div>
                    {% endfor %}
                {% endif %}
            </div>
        {% endfor %}
    </div>
</body>
</html>
```

Uruchom `app.py` i otwórz <http://127.0.0.1:5000>:

![Eksplorator słów: król](img/06-word2vec/02-flask-krok1.png)

Model z lektur widzi króla w świecie powieści historycznych (Chmielnicki, Jurand, komtur), spaCy we współczesnych tekstach (cesarz, papież, tron) i w różnych formach („króla”, „królem”). Wpisz „szabla”:

![Eksplorator słów: szabla](img/06-word2vec/03-flask-krok1-szabla.png)

Słowa nie ma w słowniku spaCy. W modelu z lektur sąsiedzi to głównie słowa w rodzaju żeńskim („zgrabną”, „padła”, „przecięła”, „czapka”): przy małej liczbie przykładów model uchwycił raczej gramatykę niż znaczenie (krok 3).

> **Sprawdź:** porównaj słowa „dom”, „wojna”, „pieniądze”, „miłość”. Który model lepiej pasuje do jakich słów?

## Krok 8. Analogie i niepasujące słowo

Druga aplikacja ma dwa formularze w jednym (`<fieldset>`): analogię i „które nie pasuje”, oraz listę wyboru modelu. Domyślnie używa wektorów spaCy, bo na nich analogie działają.

`06-word2vec/flask/krok2-analogie/app.py`
```python
"""Eksplorator słów, krok 2: analogie (a : b = c : ?) i „które słowo nie pasuje”.

Wymaga pliku models/word2vec_books.model – utwórz go skryptem 06-word2vec/step2_train_word2vec.py.
"""

from pathlib import Path

import spacy
from flask import Flask, render_template, request
from gensim.models import KeyedVectors, Word2Vec

PROJECT_DIR = Path(__file__).resolve().parents[3]
BOOKS_MODEL_PATH = PROJECT_DIR / "models" / "word2vec_books.model"


def load_pretrained_vectors() -> KeyedVectors:
    """Wektory z pl_core_news_md (20 000 słów z własnym wektorem, tylko słowa z liter)."""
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


app = Flask(__name__)
MODELS = {
    "spacy": load_pretrained_vectors(),
    "lektury": Word2Vec.load(str(BOOKS_MODEL_PATH)).wv,
}
MODEL_NAMES = {"spacy": "spaCy (pretrenowany)", "lektury": "Word2Vec z lektur"}


def missing_words(vectors: KeyedVectors, words: list[str]) -> list[str]:
    return [word for word in words if word not in vectors]


def analogy(vectors: KeyedVectors, a: str, b: str, c: str) -> dict:
    """a : b = c : ?  →  słowa najbliższe wektorowi b - a + c."""
    missing = missing_words(vectors, [a, b, c])
    if missing:
        return {"missing": missing}
    return {"answers": vectors.most_similar(positive=[b, c], negative=[a], topn=5)}


def odd_one_out(vectors: KeyedVectors, words: list[str]) -> dict:
    missing = missing_words(vectors, words)
    if missing:
        return {"missing": missing}
    if len(words) < 3:
        return {"error": "Podaj co najmniej 3 słowa."}
    return {"answer": vectors.doesnt_match(words)}


@app.route("/")
def index():
    model = request.args.get("model", "spacy")
    if model not in MODELS:
        model = "spacy"
    vectors = MODELS[model]
    a, b, c = (request.args.get(name, default).strip() for name, default in
               [("a", "mężczyzna"), ("b", "kobieta"), ("c", "król")])
    words_text = request.args.get("words", "kot pies koń stół")
    words = words_text.split()
    return render_template(
        "index.html",
        model=model, model_names=MODEL_NAMES,
        a=a, b=b, c=c, analogy_result=analogy(vectors, a, b, c),
        words_text=words_text, odd_result=odd_one_out(vectors, words),
    )


if __name__ == "__main__":
    app.run(debug=True)
```

`06-word2vec/flask/krok2-analogie/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Analogie słów</title>
    <style>
        body { font-family: sans-serif; max-width: 800px; margin: 20px auto; }
        input { font-size: 16px; width: 130px; }
        input.long { width: 380px; }
        fieldset { margin-bottom: 20px; }
        .answer { font-size: 22px; font-weight: bold; color: steelblue; }
        .missing { color: #c00; }
    </style>
</head>
<body>
    <h1>Analogie słów</h1>

    <form method="get">
        <p>
            Model:
            <select name="model">
                {% for key, name in model_names.items() %}
                    <option value="{{ key }}" {% if key == model %}selected{% endif %}>{{ name }}</option>
                {% endfor %}
            </select>
        </p>

        <fieldset>
            <legend>Analogia</legend>
            <input name="a" value="{{ a }}"> jest do
            <input name="b" value="{{ b }}"> jak
            <input name="c" value="{{ c }}"> do ?
            {% if analogy_result.missing %}
                <p class="missing">Brak w słowniku: {{ analogy_result.missing | join(", ") }}</p>
            {% else %}
                <p>Wektor <b>{{ b }} − {{ a }} + {{ c }}</b> jest najbliżej słów:</p>
                <p class="answer">{{ analogy_result.answers[0][0] }}</p>
                <p>
                    {% for word, score in analogy_result.answers %}
                        {{ word }} ({{ "%.2f" | format(score) }}){% if not loop.last %}, {% endif %}
                    {% endfor %}
                </p>
            {% endif %}
        </fieldset>

        <fieldset>
            <legend>Które słowo nie pasuje?</legend>
            <input class="long" name="words" value="{{ words_text }}"> (słowa oddzielone spacjami)
            {% if odd_result.missing %}
                <p class="missing">Brak w słowniku: {{ odd_result.missing | join(", ") }}</p>
            {% elif odd_result.error %}
                <p class="missing">{{ odd_result.error }}</p>
            {% else %}
                <p>Nie pasuje: <span class="answer">{{ odd_result.answer }}</span></p>
            {% endif %}
        </fieldset>

        <button type="submit">Sprawdź</button>
    </form>
</body>
</html>
```

Uruchom `app.py` z folderu `krok2-analogie` (zatrzymaj wcześniej krok 1):

![Analogie słów: królowa](img/06-word2vec/04-flask-krok2.png)

Stolice:

![Analogie słów: Paryż](img/06-word2vec/05-flask-krok2-stolica.png)

Drugi i trzeci wynik („Kraków”, „Wrocław”) pokazują, że analogie nie są „magiczne”: wektor `Warszawa − Polska + Francja` leży blisko miast w ogóle, a Paryż jest po prostu najbliżej.

> **Sprawdź:** przełącz model na „Word2Vec z lektur” i powtórz analogię z królową. Wypróbuj analogie gramatyczne: „dobry : lepszy = mały : ?”, „robić : robił = pisać : ?”.

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `KeyError: "Key 'xyz' not present"` | słowa nie ma w słowniku modelu (rzadkie, `min_count`, wielka litera) | sprawdzaj `if word in vectors` przed użyciem; w modelu z lektur wpisuj małymi literami |
| Inni sąsiedzi niż w materiałach | trening wielowątkowy (`workers=4`) nie jest w pełni powtarzalny | to normalne; wnioski powinny być te same |
| `FileNotFoundError: ...word2vec_books.model` | nie uruchomiono kroku 2 | uruchom `step2_train_word2vec.py` |
| `OSError: [E050] Can't find model 'pl_core_news_md'` | model spaCy nie jest zainstalowany | zainstaluj pakiety z `requirements.txt` (moduł 00) |
| Krok 6 nie pokazuje wiersza „TF-IDF + bigramy” | brak modelu z modułu 05 | uruchom `05-sentyment/step4_final_model.py` |
| Analogia zwraca jedno ze słów zapytania lub jego formę („króla”) | `most_similar` pomija tylko słowa z zapytania, nie ich formy | traktuj wynik jako listę kandydatów, nie jedną odpowiedź |

## Zadania

1. **Ręcznie na kartce.** Dla korpusu z kroku 1 wypisz kontekst słowa „rower” (okno ±2) i porównaj z kontekstem „samochód”. Dlaczego podobieństwo wynosi dokładnie 1,00?
2. **Parametry.** W `step2_train_word2vec.py` zmień kolejno `vector_size` (50, 300), `min_count` (2, 20) i `epochs` (2, 30). Zapisz, jak zmieniają się: czas treningu, wielkość słownika i sąsiedzi słów „król” i „kobieta”. Która zmiana ma największy wpływ?
3. **Lematy.** Wytrenuj Word2Vec na kolumnie `lemmas` z pliku `reviews_lemmas.csv` (moduł 04). Porównaj sąsiadów słów „polecać”, „brudny”, „czekać” z wynikiem kroku 6. Czy lematyzacja pomogła?
4. **Rozszerzanie zapytania.** W wyszukiwarce z modułu 04 (krok 7) dodaj do zapytania 3 najbliższe słowa każdego słowa zapytania (model z kroku 6). Czy wyniki dla „długo czekałam na wizytę” są lepsze?

## Pytania kontrolne

1. Co mówi hipoteza dystrybucyjna? Podaj przykład z tego modułu.
2. Czym różnią się wektory TF-IDF od wektorów Word2Vec (długość, liczba zer, co oznacza pojedyncza liczba)?
3. Czym różni się CBOW od Skip-gram? Jak szerokość okna wpływa na rodzaj podobieństwa?
4. Dlaczego „polecam” i „odradzam” mają podobne wektory? Jaki to ma skutek dla analizy sentymentu?
5. Dlaczego analogie działają na wektorach spaCy, a nie na modelu z lektur?

## Zadania dodatkowe

1. **Bohaterowie.** Na modelu z lektur sprawdź `most_similar` dla imion bohaterów różnych powieści (np. „kmicic”, „wokulski”, „staś”, „telimena”). Czy model grupuje bohaterów według powieści, czy według płci lub roli? Narysuj ich wektory metodą PCA.
2. **Mapa słów we Flasku.** Dodaj do aplikacji z kroku 7 obrazek: wpisane słowo i jego 12 sąsiadów na wykresie PCA (matplotlib, zapis do `static/`, wyświetlenie przez `<img>`).
3. **Średnia ważona.** W kroku 6 zastąp zwykłą średnią średnią ważoną wagami IDF słów (z `TfidfVectorizer`). Czy trafność wzrosła?
