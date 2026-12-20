# 04. TF-IDF

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** ważyć słowa według tego, jak dobrze odróżniają dokumenty (TF-IDF), wyciągać słowa kluczowe i zbudować wyszukiwarkę opinii we Flasku.
**Czas:** ~100 min. **Wymagania:** [moduł 03](03-bag-of-words.md).

**Efekty uczenia się.** Po ukończeniu modułu:
- wyjaśniasz znaczenie TF, DF i IDF i liczysz TF-IDF ręcznie,
- odtwarzasz wynik `TfidfVectorizer` z scikit-learn i dobierasz jego parametry (`sublinear_tf`, `ngram_range`, `min_df`),
- interpretujesz wagi IDF i wyciągasz słowa kluczowe dokumentu,
- porównujesz podobieństwo dokumentów w modelach Bag of Words i TF-IDF,
- budujesz wyszukiwarkę pełnotekstową opartą na TF-IDF i podobieństwie cosinusowym,
- przetwarzasz zapytanie i dokumenty w ten sam sposób (lematyzacja) i oceniasz, jak to zmienia wyniki.

W module 03 widzieliśmy, że w Bag of Words dominują częste słowa („i”, „w”, „się”) i że trzeba je usuwać ręczną listą stop words. TF-IDF rozwiązuje ten problem automatycznie: słowo dostaje tym mniejszą wagę, im w większej liczbie dokumentów występuje.

Kod modułu jest w folderze [`code/04-tfidf/`](code/04-tfidf/).

---

# Część A. TF-IDF krok po kroku

## Idea TF-IDF

Waga słowa *t* w dokumencie *d* to iloczyn dwóch liczb:

```text
tfidf(t, d) = tf(t, d) × idf(t)
```

- **TF** (term frequency): ile razy słowo wystąpiło w dokumencie. Słowo częste *w tym dokumencie* jest dla niego ważne.
- **IDF** (inverse document frequency): odwrotność częstości dokumentowej. Słowo, które występuje w niewielu dokumentach, dobrze je odróżnia od pozostałych. Słowo obecne wszędzie („i”, „w”) nie odróżnia niczego.

W scikit-learn IDF liczy się tak (wariant „wygładzony”, domyślny):

```text
idf(t) = ln( (1 + n) / (1 + df(t)) ) + 1
```

gdzie *n* to liczba dokumentów, a *df(t)* to liczba dokumentów zawierających słowo *t*. Jedynki w liczniku i mianowniku chronią przed dzieleniem przez zero, a „+ 1” na końcu sprawia, że słowo obecne we wszystkich dokumentach nie dostaje wagi 0. W podręcznikach spotkasz też prostszy wzór `ln(n / df)`, idea jest ta sama.

Na koniec każdy wektor dokumentu jest **normalizowany** (L2): dzielimy go przez jego długość, żeby długość wynosiła 1. Dzięki temu długie dokumenty nie dostają większych wag tylko dlatego, że są długie.

## Krok 1. Policz TF-IDF ręcznie

Używamy tych samych czterech opinii co w module 03. Liczymy kolejno TF, DF, IDF, iloczyn i normalizację, a na końcu porównujemy wynik z `TfidfVectorizer`. W pandas `(tf > 0).sum(axis=0)` liczy, w ilu wierszach (dokumentach) wartość jest większa od zera, czyli DF.

`04-tfidf/step1_tfidf_by_hand.py`
```python
"""TF-IDF policzony ręcznie krok po kroku i porównany z TfidfVectorizer."""

import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

DOCUMENTS = [
    "Lekarz był bardzo miły.",
    "Lekarz nie był miły.",
    "Bardzo miła pani doktor.",
    "Pani doktor była miła, bardzo miła!",
]
NAMES = ["D1", "D2", "D3", "D4"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    tokenized = [tokenize(d) for d in DOCUMENTS]
    vocabulary = sorted({token for tokens in tokenized for token in tokens})
    n = len(DOCUMENTS)

    # TF (term frequency): ile razy słowo wystąpiło w dokumencie
    tf = pd.DataFrame([[tokens.count(word) for word in vocabulary] for tokens in tokenized],
                      index=NAMES, columns=vocabulary)
    print("1. TF – liczba wystąpień słowa w dokumencie:")
    print(tf.to_string())

    # DF (document frequency): w ilu dokumentach wystąpiło słowo
    df = (tf > 0).sum(axis=0)
    # IDF (inverse document frequency) w wersji scikit-learn: ln((1 + n) / (1 + df)) + 1
    idf = df.apply(lambda d: math.log((1 + n) / (1 + d)) + 1)
    print("\n2. DF i IDF:")
    print(pd.DataFrame({"df": df.astype(str), "idf": idf.round(4).astype(str)}).T.to_string())

    tfidf = tf * idf
    print("\n3. TF × IDF:")
    print(tfidf.round(3).to_string())

    # normalizacja L2: każdy wiersz dzielimy przez jego długość, żeby długość wektora wynosiła 1
    lengths = np.sqrt((tfidf ** 2).sum(axis=1))
    normalized = tfidf.div(lengths, axis=0)
    print("\n4. Po normalizacji L2 (wynik ręczny):")
    print(normalized.round(3).to_string())

    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]+\b")
    sklearn_result = pd.DataFrame(vectorizer.fit_transform(DOCUMENTS).toarray(),
                                  index=NAMES, columns=vectorizer.get_feature_names_out())
    print("\n5. TfidfVectorizer:")
    print(sklearn_result.round(3).to_string())
    print(f"\nWyniki identyczne: {np.allclose(normalized.values, sklearn_result.values)}")

    print("\nNajważniejsze słowo w każdym dokumencie (największa waga TF-IDF):")
    for name in NAMES:
        row = sklearn_result.loc[name]
        print(f"  {name}: {row.idxmax():<7} ({row.max():.3f})   {DOCUMENTS[NAMES.index(name)]}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
1. TF – liczba wystąpień słowa w dokumencie:
    bardzo  był  była  doktor  lekarz  miła  miły  nie  pani
D1       1    1     0       0       1     0     1    0     0
D2       0    1     0       0       1     0     1    1     0
D3       1    0     0       1       0     1     0    0     1
D4       1    0     1       1       0     2     0    0     1

2. DF i IDF:
     bardzo     był    była  doktor  lekarz    miła    miły     nie    pani
df        3       2       1       2       2       2       2       1       2
idf  1.2231  1.5108  1.9163  1.5108  1.5108  1.5108  1.5108  1.9163  1.5108

3. TF × IDF:
    bardzo    był   była  doktor  lekarz   miła   miły    nie   pani
D1   1.223  1.511  0.000   0.000   1.511  0.000  1.511  0.000  0.000
D2   0.000  1.511  0.000   0.000   1.511  0.000  1.511  1.916  0.000
D3   1.223  0.000  0.000   1.511   0.000  1.511  0.000  0.000  1.511
D4   1.223  0.000  1.916   1.511   0.000  3.022  0.000  0.000  1.511

4. Po normalizacji L2 (wynik ręczny):
    bardzo    był   była  doktor  lekarz   miła   miły    nie   pani
D1   0.423  0.523  0.000   0.000   0.523  0.000  0.523  0.000  0.000
D2   0.000  0.466  0.000   0.000   0.466  0.000  0.466  0.591  0.000
D3   0.423  0.000  0.000   0.523   0.000  0.523  0.000  0.000  0.523
D4   0.282  0.000  0.441   0.348   0.000  0.696  0.000  0.000  0.348

5. TfidfVectorizer:
    bardzo    był   była  doktor  lekarz   miła   miły    nie   pani
D1   0.423  0.523  0.000   0.000   0.523  0.000  0.523  0.000  0.000
D2   0.000  0.466  0.000   0.000   0.466  0.000  0.466  0.591  0.000
D3   0.423  0.000  0.000   0.523   0.000  0.523  0.000  0.000  0.523
D4   0.282  0.000  0.441   0.348   0.000  0.696  0.000  0.000  0.348

Wyniki identyczne: True

Najważniejsze słowo w każdym dokumencie (największa waga TF-IDF):
  D1: był     (0.523)   Lekarz był bardzo miły.
  D2: nie     (0.591)   Lekarz nie był miły.
  D3: doktor  (0.523)   Bardzo miła pani doktor.
  D4: miła    (0.696)   Pani doktor była miła, bardzo miła!
```

Co widać w wyniku:

- `nie` i `była` występują tylko w jednym dokumencie, więc mają najwyższe IDF (1,92). `bardzo` jest w trzech dokumentach i ma najniższe IDF (1,22).
- W D2 najważniejszym słowem jest `nie` (0,591): odróżnia D2 od pozostałych opinii. W Bag of Words wszystkie słowa D2 miały wagę 1.
- W D1 trzy słowa mają tę samą wagę 0,523 (`był`, `lekarz`, `miły`), a `idxmax` zwraca pierwsze z nich. Na tak małym korpusie wagi często są równe.
- W D4 słowo `miła` wystąpiło dwa razy i ma największą wagę: wysokie TF wygrywa.
- Nasz wynik jest identyczny z wynikiem `TfidfVectorizer`.

## Krok 2. Zbadaj wagi IDF na opiniach

Teraz `TfidfVectorizer` na 5783 opiniach. Po `fit` wagi IDF są w atrybucie `idf_`. Porównujemy też najważniejsze słowa jednej opinii w Bag of Words (najczęstsze) i w TF-IDF (najbardziej charakterystyczne).

Parametr **`sublinear_tf=True`** zamienia TF na `1 + ln(tf)`. Słowo powtórzone 10 razy dostaje wtedy wagę 3,3, a nie 10. Powtórzenia nadal się liczą, ale słabiej: jedno słowo powtórzone wiele razy nie zdominuje wektora.

`04-tfidf/step2_tfidf_vectorizer.py`
```python
"""TfidfVectorizer na opiniach PolEmo: wagi IDF, słowa kluczowe opinii i parametr sublinear_tf."""

import math
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
REVIEW_INDEX = 1  # numer opinii do analizy (wiersz w train.csv, liczony od 0)


def top_words(row, words, n: int = 10) -> str:
    """Zwraca n słów o największych wartościach w wierszu macierzy rzadkiej."""
    pairs = sorted(zip(row.indices, row.data), key=lambda pair: -pair[1])[:n]
    return ", ".join(f"{words[i]} ({value:.3g})" for i, value in pairs)


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)
    matrix = vectorizer.fit_transform(texts)
    words = vectorizer.get_feature_names_out()
    idf = pd.Series(vectorizer.idf_, index=words).sort_values()
    print(f"Macierz TF-IDF: {matrix.shape[0]} opinii × {matrix.shape[1]:,} słów (min_df=2)")
    print(f"\nNajniższe IDF (słowa w prawie każdej opinii):\n  " +
          ", ".join(f"{w} ({v:.2f})" for w, v in idf.head(12).items()))
    print("\nŚrednie IDF (słowa w części opinii):\n  " +
          ", ".join(f"{w} ({idf[w]:.2f})" for w in ["polecam", "hotel", "lekarz", "brudny", "odradzam", "przystanek"]))
    rarest = sorted(idf[idf == idf.max()].index)
    print(f"\nNajwyższe IDF: {idf.max():.2f} – ma je {len(rarest):,} słów obecnych w 2 opiniach, np. {rarest[:6]}")

    counts = CountVectorizer(token_pattern=TOKEN_PATTERN, min_df=2)
    count_matrix = counts.fit_transform(texts)
    print(f"\nOpinia nr {REVIEW_INDEX}: {texts[REVIEW_INDEX][:200]}...")
    print(f"  Bag of Words (liczności): {top_words(count_matrix[REVIEW_INDEX], counts.get_feature_names_out())}")
    print(f"  TF-IDF:                   {top_words(matrix[REVIEW_INDEX], words)}")

    print("\nsublinear_tf=True zamienia liczbę wystąpień tf na 1 + ln(tf):")
    for tf in [1, 2, 5, 10, 50]:
        print(f"  tf = {tf:>2}  →  {1 + math.log(tf):.2f}")

    sublinear = TfidfVectorizer(token_pattern=TOKEN_PATTERN, min_df=2, sublinear_tf=True)
    sublinear_matrix = sublinear.fit_transform(texts)
    print(f"\nOpinia nr {REVIEW_INDEX}, TF-IDF z sublinear_tf=True:")
    print(f"  {top_words(sublinear_matrix[REVIEW_INDEX], sublinear.get_feature_names_out())}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Macierz TF-IDF: 5783 opinii × 29,026 słów (min_df=2)

Najniższe IDF (słowa w prawie każdej opinii):
  i (1.10), w (1.11), na (1.16), nie (1.24), z (1.24), do (1.36), się (1.37), to (1.43), jest (1.55), że (1.68), a (1.79), bardzo (1.79)

Średnie IDF (słowa w części opinii):
  polecam (2.37), hotel (2.26), lekarz (3.28), brudny (5.59), odradzam (4.09), przystanek (5.95)

Najwyższe IDF: 8.56 – ma je 9,627 słów obecnych w 2 opiniach, np. ['abmk', 'abonamentowej', 'absolutna', 'absolwenta', 'absolwentów', 'abstrakcja']

Opinia nr 1: Bardzo olewcze podejscie do pacjenta . Przyprowadzajac dziecko z ostra wysypka na calym ciele trwajaca od 2 tygodni Pani doktor stwierdzila ze nie widzi wskazan wystawienia dziecku skierowania na test...
  Bag of Words (liczności): na (4), do (3), nie (3), ze (3), i (2), z (2), dziecko (2), wystawienia (2), testy (2), iz (2)
  TF-IDF:                   wystawienia (0.297), iz (0.254), testy (0.246), olewcze (0.162), wskazan (0.162), siak (0.162), uczeszczac (0.162), wyszlismy (0.162), przedszkola (0.156), kierowani (0.156)

sublinear_tf=True zamienia liczbę wystąpień tf na 1 + ln(tf):
  tf =  1  →  1.00
  tf =  2  →  1.69
  tf =  5  →  2.61
  tf = 10  →  3.30
  tf = 50  →  4.91

Opinia nr 1, TF-IDF z sublinear_tf=True:
  wystawienia (0.263), iz (0.225), testy (0.218), olewcze (0.169), wskazan (0.169), siak (0.169), uczeszczac (0.169), wyszlismy (0.169), przedszkola (0.164), kierowani (0.164)
```

Wnioski:

- **Najniższe IDF** mają dokładnie te słowa, które w module 02 usuwaliśmy listą stop words. TF-IDF obniża ich wagę bez żadnej listy, na podstawie samych danych.
- **Słowa niosące treść** mają IDF w środku skali: `polecam` 2,37, `odradzam` 4,09, `brudny` 5,59.
- **Najwyższe IDF** ma ponad 9 tysięcy słów obecnych tylko w 2 opiniach. TF-IDF faworyzuje rzadkie słowa, także literówki i zapisy bez polskich znaków.
- W opinii nr 1 Bag of Words wskazuje `na`, `do`, `nie`, `ze`. TF-IDF wskazuje `wystawienia`, `testy`, `olewcze`, czyli to, o czym jest opinia. Wysoko są też `iz`, `wskazan`, `uczeszczac`: autor pisał bez polskich znaków, więc te zapisy są rzadkie i dostały wysokie IDF. Tu przydałaby się normalizacja z modułu 02.

## Krok 3. Wyciągnij słowa kluczowe utworów

Słowa o największej wadze TF-IDF w dokumencie to jego **słowa kluczowe**. Sprawdzimy to na 18 utworach z korpusu, bez żadnej listy stop words.

Funkcja `top_words_per_document` dla każdego wiersza macierzy sortuje wagi (`argsort`) i zwraca słowa z największymi wartościami.

`04-tfidf/step3_keywords.py`
```python
"""Słowa kluczowe utworów: najczęstsze słowa (BoW) a słowa o największej wadze TF-IDF."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
TOP_N = 10


def top_words_per_document(matrix, words, n: int) -> list[list[str]]:
    result = []
    for row in matrix:
        order = row.toarray()[0].argsort()[::-1][:n]
        result.append([words[i] for i in order])
    return result


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    titles = [title.split(", czyli")[0] for title in sources["title"]]

    counts = CountVectorizer(token_pattern=TOKEN_PATTERN)
    count_top = top_words_per_document(counts.fit_transform(texts), counts.get_feature_names_out(), TOP_N)

    # bez listy stop words: TF-IDF sam obniża wagę słów obecnych we wszystkich utworach
    tfidf = TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True)
    tfidf_top = top_words_per_document(tfidf.fit_transform(texts), tfidf.get_feature_names_out(), TOP_N)

    for title, by_count, by_tfidf in zip(titles, count_top, tfidf_top):
        print(f"\n{title}")
        print(f"  najczęstsze: {', '.join(by_count)}")
        print(f"  TF-IDF:      {', '.join(by_tfidf)}")


if __name__ == "__main__":
    main()
```

Wynik:

```text

Pan Tadeusz
  najczęstsze: i, w, się, z, na, nie, jak, a, do, że
  TF-IDF:      gerwazy, telimena, tadeusza, wojski, asesor, tadeusz, klucznik, horeszków, sopliców, ryków

Dziady, część III
  najczęstsze: i, w, nie, się, z, na, jak, do, to, a
  TF-IDF:      pelikan, guślarz, frejend, ks, bajkow, rollisonowa, rollison, senator, lwowicz, nowosilcow

Lalka, tom pierwszy
  najczęstsze: i, się, w, nie, na, z, do, że, a, to
  TF-IDF:      wokulski, izabela, wokulskiego, florentyna, izabeli, ignacy, rzecki, łęcki, mraczewski, wokulskiemu

Lalka, tom drugi
  najczęstsze: i, się, nie, w, na, z, że, do, a, to
  TF-IDF:      wokulski, wąsowska, wokulskiego, rzecki, geist, izabela, ochocki, starski, baronowa, stawska

Quo vadis
  najczęstsze: i, się, w, nie, na, z, że, do, a, to
  TF-IDF:      winicjusz, petroniusz, winicjusza, ligia, ligii, nero, ligię, chilo, ursus, akte

Ogniem i mieczem, tom pierwszy
  najczęstsze: i, się, w, na, nie, z, a, do, to, że
  TF-IDF:      czehryna, kniahini, tuhaj, barabasz, krzeczowski, skrzetuski, zaćwilichowski, anton, zagłoba, tatarczuk

Ogniem i mieczem, tom drugi
  najczęstsze: i, się, w, nie, na, z, to, a, do, że
  TF-IDF:      longinus, zagłoba, wołodyjowski, horpyna, skrzetuski, mołojców, bohun, burłaj, kniaziówna, mołojcy

Potop, tom pierwszy
  najczęstsze: i, się, nie, w, na, z, to, a, do, że
  TF-IDF:      kmicic, harasimowicz, kmicica, wołodyjowski, zagłoba, kiejdanch, stankiewicz, oleńka, skoraszewski, kiejdan

Potop, tom drugi
  najczęstsze: i, się, nie, w, na, z, to, do, a, że
  TF-IDF:      kmicic, kordecki, kuklinowski, wrzeszczowicz, kiemlicz, kmicica, babinicz, szwedów, miller, heski

Potop, tom trzeci
  najczęstsze: i, się, w, nie, na, z, do, że, to, a
  TF-IDF:      babinicz, kmicic, ketling, taurogach, oleńka, szwedów, hassling, zagłoba, sakowicz, duglas

Krzyżacy, tom pierwszy
  najczęstsze: i, się, nie, na, w, z, a, to, do, że
  TF-IDF:      zbyszko, maćko, jurand, zbyszka, jagienka, juranda, danusi, danusia, zbyszkowi, spychowa

Krzyżacy, tom drugi
  najczęstsze: i, się, w, nie, na, z, a, że, to, do
  TF-IDF:      maćko, zbyszko, zbyszka, jagienka, juranda, lorche, jurand, zygfryd, spychowa, rotgier

W pustyni i w puszczy
  najczęstsze: i, się, w, na, nie, z, że, do, a, to
  TF-IDF:      nel, kali, idrys, mzimu, kalego, gebhr, stasia, staś, mahdiego, chamis

Ziemia obiecana, tom pierwszy
  najczęstsze: i, się, w, nie, na, z, to, do, a, że
  TF-IDF:      borowiecki, moryc, bucholc, mela, maks, bucholca, bum, borowieckiego, bernard, müller

Ziemia obiecana, tom drugi
  najczęstsze: i, się, nie, w, na, z, do, to, a, że
  TF-IDF:      anka, moryc, maks, borowiecki, kessler, mela, grünspan, kurowski, borowieckiego, zajączkowski

Przedwiośnie
  najczęstsze: i, w, się, na, nie, z, do, to, a, o
  TF-IDF:      cezary, baryka, hipolit, cezarego, karolina, czaruś, laura, baku, seweryn, baryki

Nad Niemnem, tom pierwszy
  najczęstsze: i, się, z, w, na, nie, a, do, to, że
  TF-IDF:      justyna, korczyński, kirło, marta, anzelm, emilia, korczyńskiego, justyny, różyc, korczyna

Nad Niemnem, tom drugi
  najczęstsze: i, się, w, z, na, nie, do, a, to, że
  TF-IDF:      justyna, anzelm, kirłowa, justyny, antolka, góro, marta, korczyński, różyc, ciotko
```

Najczęstsze słowa (Bag of Words) są w każdym utworze prawie takie same: „i”, „się”, „w”, „nie”. TF-IDF bez żadnej listy stop words wyciągnął **bohaterów i miejsca** każdego utworu: Gerwazego i Telimenę, Wokulskiego i Izabelę, Kmicica i Oleńkę, Zbyszka i Jagienkę, Nel i Kalego. To słowa, które występują często w jednym utworze, a rzadko w pozostałych.

Zwróć uwagę na **odmianę**: `tadeusz` i `tadeusza`, `wokulski` i `wokulskiego`, `kmicic` i `kmicica` to osobne słowa kluczowe. Po lematyzacji połączyłyby się w jedno.

## Krok 4. Porównaj podobieństwo utworów w BoW i TF-IDF

W module 03 mapa podobieństwa utworów w Bag of Words była prawie jednolita (wszystkie pary > 0,9), dopóki nie usunęliśmy stop words. Teraz porównujemy BoW i TF-IDF, w obu przypadkach **bez listy stop words**, na wspólnej skali od 0 do 1.

`04-tfidf/step4_books_similarity.py`
```python
"""Podobieństwo utworów: Bag of Words a TF-IDF, w obu przypadkach bez listy stop words."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    texts = [(BOOKS_DIR / name).read_text(encoding="utf-8") for name in sources["file"]]
    short_titles = [title.split(", czyli")[0] for title in sources["title"]]
    labels = [f"{i}. {title} ({author.split()[-1]})"
              for i, (title, author) in enumerate(zip(short_titles, sources["author"]), start=1)]
    numbers = [str(i) for i in range(1, len(labels) + 1)]
    off_diagonal = ~np.eye(len(labels), dtype=bool)

    variants = {
        "Bag of Words": CountVectorizer(token_pattern=TOKEN_PATTERN),
        "TF-IDF": TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True),
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, (name, vectorizer) in zip(axes, variants.items()):
        similarity = cosine_similarity(vectorizer.fit_transform(texts))
        values = similarity[off_diagonal]
        print(f"{name}: podobieństwo par od {values.min():.3f} do {values.max():.3f}, średnio {values.mean():.3f}")

        # dla każdego utworu: najbardziej podobny inny utwór
        np.fill_diagonal(similarity, 0)
        for i in [0, 4, 12, 15]:
            j = similarity[i].argmax()
            print(f"    {short_titles[i]:<22} → {short_titles[j]} ({similarity[i, j]:.3f})")
        np.fill_diagonal(similarity, 1)

        image = ax.imshow(similarity, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), numbers, fontsize=8)
        ax.set_yticks(range(len(labels)), labels if ax is axes[0] else numbers, fontsize=8)
        ax.set_title(f"Podobieństwo cosinusowe: {name} (wszystkie słowa)")
        fig.colorbar(image, ax=ax, shrink=0.7)

    fig.tight_layout()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "books_similarity_tfidf.png", dpi=110)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'books_similarity_tfidf.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Bag of Words: podobieństwo par od 0.901 do 0.993, średnio 0.956
    Pan Tadeusz            → Przedwiośnie (0.968)
    Quo vadis              → Krzyżacy, tom drugi (0.975)
    W pustyni i w puszczy  → Krzyżacy, tom drugi (0.973)
    Przedwiośnie           → Pan Tadeusz (0.968)
TF-IDF: podobieństwo par od 0.159 do 0.502, średnio 0.253
    Pan Tadeusz            → Potop, tom drugi (0.260)
    Quo vadis              → Krzyżacy, tom drugi (0.303)
    W pustyni i w puszczy  → Quo vadis (0.292)
    Przedwiośnie           → Lalka, tom pierwszy (0.260)

Wykres zapisany: C:\Users\...\nlp-zajecia\output\books_similarity_tfidf.png
```

![Podobieństwo utworów: Bag of Words a TF-IDF](img/04-tfidf/04-books-similarity-tfidf.png)

W Bag of Words każdy utwór jest podobny do każdego (średnio 0,956), a „najbardziej podobny” utwór jest właściwie przypadkowy: „Pan Tadeusz” wychodzi najbliżej „Przedwiośnia”. W TF-IDF jasne kwadraty wyznaczają tomy tej samej powieści i powieści historyczne Sienkiewicza. „Pan Tadeusz” jest najbliżej „Potopu” (szlachta, Litwa, wojaczka), a „W pustyni i w puszczy” najbliżej „Quo vadis”.

---

# Część B. Wyszukiwarka opinii

## Krok 5. Zbuduj wyszukiwarkę w konsoli

Wyszukiwarka pełnotekstowa działa tak:

1. **Indeksowanie:** wszystkie dokumenty zamieniamy na wektory TF-IDF (`fit_transform`). To robimy raz.
2. **Zapytanie:** zapytanie użytkownika zamieniamy na wektor tym samym wektoryzatorem (`transform`).
3. **Ranking:** liczymy podobieństwo cosinusowe zapytania do każdego dokumentu i sortujemy malejąco.

Wektory TF-IDF mają długość 1 (normalizacja L2), więc podobieństwo cosinusowe to po prostu iloczyn skalarny. Dla wszystkich dokumentów naraz to mnożenie macierzy przez wektor: `matrix @ query_vector.T`.

Indeksujemy wszystkie 7228 opinii (train, valid i test razem: w wyszukiwarce nie trenujemy modelu, więc podział nie ma znaczenia). Używamy unigramów i bigramów (`ngram_range=(1, 2)`), żeby fraza „brudny pokój” miała większą wagę niż osobne słowa. Metoda `build_analyzer()` zwraca funkcję, która dzieli tekst na terminy tak samo jak wektoryzator. Dzięki niej widać, które słowa zapytania model zna.

`04-tfidf/step5_search_engine.py`
```python
"""Mini-wyszukiwarka opinii: TF-IDF + podobieństwo cosinusowe zapytania do każdej opinii."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

QUERIES = [
    "brudny pokój",
    "brudne pokoje",
    "długo czekałam na wizytę",
    "lekarz z powołaniem",
    "basen i sauna",
]
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}


def load_reviews() -> pd.DataFrame:
    """Wczytuje wszystkie opinie (train, valid, test) do jednej tabeli."""
    parts = [pd.read_csv(POLEMO_DIR / f"{split}.csv") for split in ["train", "valid", "test"]]
    reviews = pd.concat(parts, ignore_index=True)
    reviews["label"] = reviews["target"].map(LABEL_NAMES)
    return reviews


def search(query: str, vectorizer: TfidfVectorizer, matrix, top_n: int = 3) -> list[tuple[int, float]]:
    query_vector = vectorizer.transform([query])
    # wektory TF-IDF mają długość 1 (normalizacja L2), więc iloczyn skalarny = podobieństwo cosinusowe
    scores = (matrix @ query_vector.T).toarray().ravel()
    best = scores.argsort()[::-1][:top_n]
    return [(int(i), float(scores[i])) for i in best if scores[i] > 0]


def main() -> None:
    reviews = load_reviews()
    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(reviews["sentence"])
    print(f"Indeks: {matrix.shape[0]:,} opinii, {matrix.shape[1]:,} słów i bigramów")

    for query in QUERIES:
        known = [t for t in vectorizer.build_analyzer()(query) if t in vectorizer.vocabulary_]
        print(f"\nZapytanie: „{query}”   (terminy w słowniku: {known})")
        results = search(query, vectorizer, matrix)
        if not results:
            print("  brak wyników")
        for index, score in results:
            row = reviews.iloc[index]
            print(f"  {score:.3f} [{row['label']}] {row['sentence'][:100]}...")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Indeks: 7,228 opinii, 108,057 słów i bigramów

Zapytanie: „brudny pokój”   (terminy w słowniku: ['brudny', 'pokój', 'brudny pokój'])
  0.258 [negatywna] Hotel brudny , pokój chyba nie byl zbyt dokładnie sprzatany , gdyz z pobytu wróciła m z infekcja , k...
  0.238 [negatywna] Brudny pokój , wykładzina brudna , pajęczyna na sufitach , martwe ćmy w roletach . Ręczniki jakością...
  0.097 [negatywna] Nigdy wiecej tego hotelu . Brudny zarowno w pokojach jak i na calym obiekcie . Jedzenie to resztki z...

Zapytanie: „brudne pokoje”   (terminy w słowniku: ['brudne', 'pokoje', 'brudne pokoje'])
  0.205 [negatywna] Hotel Cyprotel Florida jest najgorszym hotelem w jakim była m ! Brud , syf , karaluchy i kompletnie ...
  0.182 [negatywna] Jedyna rzecz ładna w tym hotelu wystrój recepcji starodawny wystroj wnętrza pasuje do nazwy hotelu ,...
  0.151 [negatywna] hotel połączony z dwóch jak komuś sie uda i trafi do części atlantica to może liczyć na wakacje w 5 ...

Zapytanie: „długo czekałam na wizytę”   (terminy w słowniku: ['długo', 'na', 'wizytę', 'na wizytę'])
  0.153 [pozytywna] Jeżdżę na wizyty do doktora do Ełku i czasem kiedy długo trzeba czekać na wizytę również do Augustow...
  0.136 [negatywna] Na pewno bardzo sympatyczna pani dr . Natomiast bardziej mi zależy na pomocy niż odbyciu miłej pogaw...
  0.125 [neutralna] Widze tutaj bardzo dużo pozytywnych opinii o Pani Doktor . Tak się składa , że potrzebuje konsultacj...

Zapytanie: „lekarz z powołaniem”   (terminy w słowniku: ['lekarz', 'z', 'powołaniem', 'lekarz z', 'z powołaniem'])
  0.197 [pozytywna] dr n . med . Bogdan Badowski to nie tylko profesjonalista ale również lekarz z powołaniem . Od lat b...
  0.178 [pozytywna] Witam i podzielam wszystkie opinie dot . Pana doktora Adama Sikorę . Możecie nie uwierzyć , ale ; mn...
  0.164 [negatywna] Pani doktor chyba minęła się trochę z powołaniem . Upominanie dziecka , żeby to nie kaszlało na nią ...

Zapytanie: „basen i sauna”   (terminy w słowniku: ['basen', 'i', 'sauna', 'basen i', 'i sauna'])
  0.218 [niejednoznaczna] Płatny parking , dla mnie , dyskryminuje hotel . Informacja o płatnym parkingu w cenniku ukryta jest...
  0.204 [niejednoznaczna] b.dobry hotel na podróż służbową , basen i sauna super , jednakże poprawił by m godziny otwarcia bas...
  0.183 [negatywna] Rzeczywiście trudno ocenić ten pensjonat . Przy rezerwacji bardzo miło , na miejscu rzeczywistość zu...
```

Co widać w wyniku:

- Wyniki dla „brudny pokój” są trafne: najwyżej są opinie, w których pojawia się cała fraza (bigram).
- **„brudne pokoje” daje inne wyniki niż „brudny pokój”**, choć użytkownik pyta o to samo. Dla TF-IDF to inne słowa.
- **Słowa „czekałam” nie ma w słowniku.** W zbiorze PolEmo końcówki są oddzielone („czekała m”), więc forma „czekałam” w ogóle nie występuje. Zapytanie musi być przetwarzane **tak samo** jak dokumenty.
- Dla „lekarz z powołaniem” trzeci wynik to „Pani doktor chyba minęła się trochę z powołaniem”, czyli opinia negatywna. TF-IDF dopasowuje słowa, a nie sens.

## Krok 6. Szukaj po lematach

Rozwiązanie pierwszych dwóch problemów: zlematyzować opinie i zapytanie (moduł 02). Lematyzacja 7228 opinii trwa 1–2 minuty, więc robimy ją **raz** i zapisujemy wynik do pliku `data/polemo2/reviews_lemmas.csv`. Przy kolejnych uruchomieniach skrypt wczytuje gotowy plik. Z tego pliku skorzysta też aplikacja Flask w kroku 8.

`04-tfidf/step6_lemmatize_reviews.py`
```python
"""Lematyzuje wszystkie opinie PolEmo raz i zapisuje wynik do pliku, a potem szuka po lematach."""

import time
from pathlib import Path

import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
POLEMO_DIR = PROJECT_DIR / "data" / "polemo2"
LEMMAS_PATH = POLEMO_DIR / "reviews_lemmas.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"

QUERIES = ["brudny pokój", "brudne pokoje", "długo czekałam na wizytę"]


def lemmatize(nlp, texts: list[str]) -> list[str]:
    """Zamienia każdy tekst na ciąg lematów (małymi literami, bez interpunkcji i liczb)."""
    result = []
    for doc in nlp.pipe(texts, disable=["parser", "ner"], batch_size=64):
        result.append(" ".join(token.lemma_.lower() for token in doc if token.is_alpha))
    return result


def main() -> None:
    nlp = spacy.load("pl_core_news_md")

    if LEMMAS_PATH.exists():
        reviews = pd.read_csv(LEMMAS_PATH)
        print(f"Wczytano gotowe lematy z {LEMMAS_PATH.name}")
    else:
        parts = [pd.read_csv(POLEMO_DIR / f"{split}.csv").assign(split=split) for split in ["train", "valid", "test"]]
        reviews = pd.concat(parts, ignore_index=True)
        print(f"Lematyzuję {len(reviews):,} opinii (to potrwa 1–2 minuty, tylko za pierwszym razem)...")
        start = time.perf_counter()
        reviews["lemmas"] = lemmatize(nlp, reviews["sentence"].tolist())
        print(f"  gotowe w {time.perf_counter() - start:.0f} s")
        reviews.to_csv(LEMMAS_PATH, index=False)
        print(f"  zapisano: {LEMMAS_PATH}")

    print(f"\nPrzykład:\n  oryginał: {reviews['sentence'][1][:110]}...\n  lematy:   {reviews['lemmas'][1][:110]}...")

    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    matrix = vectorizer.fit_transform(reviews["lemmas"])
    print(f"\nIndeks lematów: {matrix.shape[1]:,} słów i bigramów (formy słów: ok. 108 tys.)")

    for query in QUERIES:
        query_lemmas = lemmatize(nlp, [query])[0]  # zapytanie przetwarzamy tak samo jak opinie
        scores = (matrix @ vectorizer.transform([query_lemmas]).T).toarray().ravel()
        print(f"\nZapytanie: „{query}” → lematy: „{query_lemmas}”")
        for index in scores.argsort()[::-1][:3]:
            print(f"  {scores[index]:.3f} {reviews['sentence'][index][:100]}...")


if __name__ == "__main__":
    main()
```

Wynik (pierwsze uruchomienie):

```text
Lematyzuję 7,228 opinii (to potrwa 1–2 minuty, tylko za pierwszym razem)...
  gotowe w 67 s
  zapisano: C:\Users\...\nlp-zajecia\data\polemo2\reviews_lemmas.csv

Przykład:
  oryginał: Bardzo olewcze podejscie do pacjenta . Przyprowadzajac dziecko z ostra wysypka na calym ciele trwajaca od 2 ty...
  lematy:   bardzo olewczy podejsć do pacjent przyprowadzajac dziecko z ostri wysypka na calym ciało trwajac od tydzień pa...

Indeks lematów: 95,681 słów i bigramów (formy słów: ok. 108 tys.)

Zapytanie: „brudny pokój” → lematy: „brudny pokój”
  0.231 Brudny pokój , wykładzina brudna , pajęczyna na sufitach , martwe ćmy w roletach . Ręczniki jakością...
  0.202 Hotel brudny , pokój chyba nie byl zbyt dokładnie sprzatany , gdyz z pobytu wróciła m z infekcja , k...
  0.197 Hotel Cyprotel Florida jest najgorszym hotelem w jakim była m ! Brud , syf , karaluchy i kompletnie ...

Zapytanie: „brudne pokoje” → lematy: „brudny pokój”
  0.231 Brudny pokój , wykładzina brudna , pajęczyna na sufitach , martwe ćmy w roletach . Ręczniki jakością...
  0.202 Hotel brudny , pokój chyba nie byl zbyt dokładnie sprzatany , gdyz z pobytu wróciła m z infekcja , k...
  0.197 Hotel Cyprotel Florida jest najgorszym hotelem w jakim była m ! Brud , syf , karaluchy i kompletnie ...

Zapytanie: „długo czekałam na wizytę” → lematy: „długo czekać być na wizyta”
  0.157 Bardzo dobry lekarz , delikatny , miły i kompetentny . Bez zniecierpliwienia odpowiada na każde pyta...
  0.145 Widze tutaj bardzo dużo pozytywnych opinii o Pani Doktor . Tak się składa , że potrzebuje konsultacj...
  0.129 Przebieg samej wizyty był dla mnie zadowalający . Nie mogę mieć tu żadnych zastrzeżeń . Pan doktor j...
```

Teraz „brudny pokój” i „brudne pokoje” dają te same wyniki, a „czekałam” zamienia się w `czekać być` (spaCy rozpoznał końcówkę „-m” jako formę „być”, tak jak w module 02). Słownik zmniejszył się o ok. 12 tysięcy terminów.

Lematyzacja ma też koszty. W przykładzie widać, że tekst bez polskich znaków lematyzuje się źle: „podejscie” → `podejsć`, „ostra” → `ostri`, „calym” zostaje bez zmian. Model spaCy uczył się na poprawnej polszczyźnie.

> **Do przemyślenia:** wyniki dla „długo czekałam na wizytę” nadal nie są dobre: pierwsza opinia jest o lekarzu, który „bez zniecierpliwienia odpowiada na każde pytanie”. Jakich słów brakuje w zapytaniu, a jakie słowa w opiniach o długim czekaniu mogą być inne niż w zapytaniu? Wrócimy do tego przy Word2Vec (moduł 06).

---

# Część C. Aplikacja Flask: wyszukiwarka opinii

Struktura folderów:

```text
04-tfidf/flask/
├── krok1-wyszukiwarka/
│   ├── app.py
│   └── templates/index.html
└── krok2-lematy/
    ├── app.py
    └── templates/index.html
```

Aplikacje leżą głębiej w drzewie projektu niż skrypty, więc katalog projektu wyznaczamy jako `Path(__file__).resolve().parents[3]`: `parents[0]` to folder z `app.py`, `parents[1]` to `flask`, `parents[2]` to `04-tfidf`, `parents[3]` to projekt.

## Krok 7. Wyszukiwarka z podświetlaniem słów

Indeks TF-IDF budujemy **raz, przy starcie aplikacji**, tak jak model spaCy w module 02. Wyniki pokazują podobieństwo, etykietę sentymentu i tekst opinii z podświetlonymi słowami z zapytania.

**Bezpieczeństwo:** podświetlenie wymaga wstawienia znaczników `<mark>` do tekstu. Jinja2 domyślnie zamienia znaki `<` i `>` na encje HTML (`&lt;`, `&gt;`), żeby tekst od użytkownika nie mógł wstrzyknąć kodu do strony (atak XSS). Dlatego funkcja `highlight` najpierw zabezpiecza tekst funkcją `escape`, dopiero potem dodaje `<mark>` i zwraca wynik jako `Markup`, czyli tekst oznaczony jako bezpieczny HTML.

`04-tfidf/flask/krok1-wyszukiwarka/app.py`
```python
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
```

`04-tfidf/flask/krok1-wyszukiwarka/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Wyszukiwarka opinii</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        input[type=text] { width: 70%; font-size: 18px; padding: 4px; }
        .result { border-bottom: 1px solid #ddd; padding: 8px 0; }
        .score { color: #666; font-size: 14px; }
        .pozytywna { color: green; }
        .negatywna { color: #c00; }
        mark { background: #fff3b0; }
    </style>
</head>
<body>
    <h1>Wyszukiwarka opinii</h1>
    <p>Przeszukujemy {{ total }} opinii o lekarzach i hotelach (TF-IDF + podobieństwo cosinusowe).</p>

    <form method="get">
        <input type="text" name="q" value="{{ query }}" placeholder="np. brudny pokój" autofocus>
        <button type="submit">Szukaj</button>
    </form>

    {% if query %}
        <h2>Wyniki dla „{{ query }}”</h2>
        {% for result in results %}
            <div class="result">
                <div class="score">
                    podobieństwo {{ "%.3f" | format(result.score) }} ·
                    <span class="{{ result.label }}">{{ result.label }}</span>
                </div>
                <div>{{ result.text }}</div>
            </div>
        {% else %}
            <p>Brak wyników. Żadne słowo z zapytania nie występuje w słowniku.</p>
        {% endfor %}
    {% endif %}
</body>
</html>
```

Uruchom `app.py` i otwórz <http://127.0.0.1:5000>. Wpisz „brudny pokój”:

![Wyszukiwarka opinii, krok 1](img/04-tfidf/07-flask-krok1.png)

> **Sprawdź:** wpisz „brudne pokoje” i porównaj wyniki. Wpisz zapytanie ze znacznikiem HTML, np. `<b>pokój</b>`: na stronie powinien pojawić się tekst ze znacznikami, a nie pogrubienie.

## Krok 8. Wyszukiwarka po lematach z filtrem sentymentu

Druga wersja korzysta z pliku `reviews_lemmas.csv` z kroku 6 (uruchom najpierw `step6_lemmatize_reviews.py`). Zapytanie lematyzujemy spaCy. Lista rozwijana (`<select>`) pozwala pokazać tylko opinie z wybraną etykietą.

Podświetlanie działa teraz na lematach: zaznaczamy słowa, których lemat jest w zapytaniu, więc dla „pokój” podświetli się też „pokoju” i „pokoje”. Lematyzujemy tylko 10 wyświetlanych opinii, więc to szybkie. `token.whitespace_` to odstęp po tokenie (spacja albo nic), dzięki niemu tekst po podświetleniu wygląda jak oryginał.

`04-tfidf/flask/krok2-lematy/app.py`
```python
"""Wyszukiwarka opinii, krok 2: wyszukiwanie po lematach i filtr sentymentu.

Wymaga pliku data/polemo2/reviews_lemmas.csv – utwórz go skryptem 04-tfidf/step6_lemmatize_reviews.py.
"""

from pathlib import Path

import pandas as pd
import spacy
from flask import Flask, render_template, request
from markupsafe import Markup, escape
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_DIR = Path(__file__).resolve().parents[3]
LEMMAS_PATH = PROJECT_DIR / "data" / "polemo2" / "reviews_lemmas.csv"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}

app = Flask(__name__)
nlp = spacy.load("pl_core_news_md")

reviews = pd.read_csv(LEMMAS_PATH)
reviews["label"] = reviews["target"].map(LABEL_NAMES)
vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
matrix = vectorizer.fit_transform(reviews["lemmas"])


def lemmatize(text: str) -> str:
    return " ".join(token.lemma_.lower() for token in nlp(text) if token.is_alpha)


def highlight(text: str, query_lemmas: set[str]) -> Markup:
    """Podświetla słowa, których lemat występuje w zapytaniu (np. „pokoje” dla zapytania „pokój”)."""
    parts = []
    for token in nlp(text):
        piece = str(escape(token.text))
        if token.is_alpha and token.lemma_.lower() in query_lemmas:
            piece = f"<mark>{piece}</mark>"
        parts.append(piece + token.whitespace_)
    return Markup("".join(parts))


def search(query: str, label: str, top_n: int = 10) -> tuple[str, list[dict]]:
    query_lemmas = lemmatize(query)
    scores = (matrix @ vectorizer.transform([query_lemmas]).T).toarray().ravel()
    results = []
    for index in scores.argsort()[::-1]:
        if scores[index] == 0 or len(results) == top_n:
            break
        row = reviews.iloc[index]
        if label and row["label"] != label:
            continue
        results.append({
            "score": scores[index],
            "label": row["label"],
            "text": highlight(row["sentence"], set(query_lemmas.split())),
        })
    return query_lemmas, results


@app.route("/")
def index():
    query = request.args.get("q", "")
    label = request.args.get("label", "")
    query_lemmas, results = search(query, label) if query.strip() else ("", [])
    return render_template("index.html", query=query, label=label, labels=LABEL_NAMES.values(),
                           query_lemmas=query_lemmas, results=results, total=len(reviews))


if __name__ == "__main__":
    app.run(debug=True)
```

`04-tfidf/flask/krok2-lematy/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Wyszukiwarka opinii (lematy)</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        input[type=text] { width: 55%; font-size: 18px; padding: 4px; }
        select { font-size: 16px; padding: 4px; }
        .result { border-bottom: 1px solid #ddd; padding: 8px 0; }
        .score { color: #666; font-size: 14px; }
        .pozytywna { color: green; }
        .negatywna { color: #c00; }
        mark { background: #fff3b0; }
    </style>
</head>
<body>
    <h1>Wyszukiwarka opinii (lematy)</h1>
    <p>Przeszukujemy {{ total }} opinii. Zapytanie i opinie są zlematyzowane, więc „brudne pokoje” znajdzie też „brudny pokój”.</p>

    <form method="get">
        <input type="text" name="q" value="{{ query }}" placeholder="np. brudne pokoje" autofocus>
        <select name="label">
            <option value="">wszystkie opinie</option>
            {% for name in labels %}
                <option value="{{ name }}" {% if name == label %}selected{% endif %}>{{ name }}</option>
            {% endfor %}
        </select>
        <button type="submit">Szukaj</button>
    </form>

    {% if query %}
        <h2>Wyniki dla „{{ query }}”</h2>
        <p class="score">Lematy zapytania: {{ query_lemmas }}</p>
        {% for result in results %}
            <div class="result">
                <div class="score">
                    podobieństwo {{ "%.3f" | format(result.score) }} ·
                    <span class="{{ result.label }}">{{ result.label }}</span>
                </div>
                <div>{{ result.text }}</div>
            </div>
        {% else %}
            <p>Brak wyników.</p>
        {% endfor %}
    {% endif %}
</body>
</html>
```

Uruchom `app.py` z folderu `krok2-lematy` (zatrzymaj wcześniej krok 1). Wpisz „brudne pokoje” i wybierz „negatywna”:

![Wyszukiwarka opinii, krok 2: lematy i filtr](img/04-tfidf/08-flask-krok2.png)

Podświetlone są różne formy: „pokoju”, „brudnym”, „Brudna”, „brudne”. Zwróć uwagę na przedostatnią opinię: „Pokoje brudne” na początku zdania nie jest podświetlone przy słowie „Pokoje”. To znana słabość lematyzatora z modułu 02 (słowa z wielkiej litery na początku zdania).

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `FileNotFoundError: ...reviews_lemmas.csv` przy starcie kroku 8 | nie uruchomiono kroku 6 | uruchom `04-tfidf/step6_lemmatize_reviews.py` i poczekaj na zapis pliku |
| Krok 6 trwa kilka minut | lematyzacja ponad 7 tysięcy opinii na wolniejszym komputerze | poczekaj; robimy to tylko raz, kolejne uruchomienia wczytują plik |
| `FileNotFoundError: ...data\polemo2\train.csv` w aplikacji Flask | folder `flask` przeniesiony w inne miejsce, `parents[3]` nie wskazuje projektu | zachowaj strukturę `projekt/04-tfidf/flask/krokN/app.py` |
| W wynikach widać `<mark>` jako tekst | brak `Markup` albo podwójne zabezpieczenie tekstu | `highlight` musi zwracać `Markup`, nie `str` |
| Brak wyników dla zapytania | żadne słowo zapytania nie występuje w słowniku (np. literówka albo forma „czekałam”) | sprawdź terminy zapytania jak w kroku 5; użyj wersji z lematami |
| Aplikacja startuje dwa razy wolniej, w konsoli dwa razy `Restarting with stat` | tryb `debug=True` uruchamia aplikację w dwóch procesach (do automatycznego przeładowania) | to normalne; w środowisku produkcyjnym nie używa się `debug=True` |
| Port 5000 zajęty | działa poprzednia aplikacja Flask | zatrzymaj ją w PyCharmie (**Stop**) |

## Zadania

1. **Ręcznie na kartce.** Dla korpusu trzech dokumentów: „kot ma kota”, „pies ma psa”, „kot i pies” policz IDF słów `kot`, `ma`, `i` wzorem scikit-learn. Sprawdź wynik w Pythonie (`TfidfVectorizer().fit(...).idf_`).
2. **Słowa kluczowe po lematach.** Przerób `step3_keywords.py` tak, żeby liczył TF-IDF na zlematyzowanych utworach (spaCy, `nlp.pipe` na akapitach jak w module 02, krok 4). Czy `wokulski` i `wokulskiego` połączyły się w jedno słowo kluczowe? Jakie nowe słowa pojawiły się w pierwszej dziesiątce?
3. **Słowa kluczowe sentymentu.** Połącz wszystkie opinie pozytywne w jeden dokument, a negatywne w drugi (tak samo neutralne i niejednoznaczne). Policz TF-IDF dla tych 4 dokumentów i wypisz 15 słów kluczowych każdej klasy. Porównaj je z wynikiem kroku 5 z modułu 01.
4. **Wyszukiwarka: więcej informacji.** Dodaj w aplikacji z kroku 8 liczbę wszystkich znalezionych opinii (z podobieństwem > 0) i rozkład ich etykiet, np. „Znaleziono 312 opinii: 250 negatywnych, 40 niejednoznacznych...”.

## Pytania kontrolne

1. Co oznaczają TF, DF i IDF? Które słowa mają najniższe IDF i dlaczego?
2. Dlaczego TF-IDF nie wymaga listy stop words, żeby obniżyć wagę słów „i”, „w”, „się”?
3. Co zmienia `sublinear_tf=True` i kiedy warto go użyć?
4. Dlaczego zapytanie wyszukiwarki przekształcamy metodą `transform`, a nie `fit_transform`? Co by się stało przy `fit_transform`?
5. Dlaczego zapytanie i dokumenty muszą przejść przez te same kroki przetwarzania? Podaj przykład z tego modułu.

## Zadania dodatkowe

1. **Wyszukiwarka cytatów.** Podziel utwory z Wolnych Lektur na akapity (po pustej linii) i zbuduj z nich wyszukiwarkę we Flasku: zapytanie „Litwo ojczyzno” powinno znaleźć inwokację „Pana Tadeusza”. Wyświetlaj tytuł utworu przy każdym wyniku.
2. **Ocena wyszukiwarki.** Przygotuj 5 zapytań i dla każdego oznacz ręcznie, które z 10 pierwszych wyników są trafne. Policz precyzję (precision@10) dla wersji z formami i z lematami. Która jest lepsza i o ile?
3. **Czy chodziło Ci o...?** Gdy słowa z zapytania nie ma w słowniku (np. literówka „brudy pokuj”), zaproponuj poprawkę. Użyj funkcji `difflib.get_close_matches(słowo, lista_słów_ze_słownika)` z biblioteki standardowej Pythona i pokaż podpowiedź w aplikacji z kroku 7 jako link z poprawionym zapytaniem.
