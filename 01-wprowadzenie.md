# 01. Wprowadzenie do NLP

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** poznać podstawowe pojęcia i zastosowania NLP oraz policzyć pierwsze statystyki prawdziwych tekstów w czystym Pythonie.
**Czas:** ~70 min. **Wymagania:** [moduł 00](00-przygotowanie.md) (projekt, biblioteki, dane).

**Efekty uczenia się.** Po ukończeniu modułu:
- wyjaśniasz, czym zajmuje się NLP, i podajesz przykłady jego zastosowań,
- rozróżniasz pojęcia: korpus, dokument, token, typ, słownik, lemat, stop words, n-gram, wektoryzacja,
- opisujesz typowy proces (pipeline) przetwarzania tekstu od surowych danych do modelu,
- liczysz w Pythonie statystyki tekstu: tokeny, typy, TTR, najczęstsze słowa,
- sprawdzasz prawo Zipfa na polskim korpusie i wyjaśniasz, co z niego wynika dla modeli,
- formułujesz wnioski z pierwszej analizy zbioru opinii, które uzasadniają kolejne kroki przetwarzania.

Kod modułu jest w folderze [`code/01-wprowadzenie/`](code/01-wprowadzenie/). Skopiuj go do projektu obok folderu `00-przygotowanie`.

---

# Część A. Pojęcia i zastosowania

## Czym jest NLP

**NLP** (Natural Language Processing, przetwarzanie języka naturalnego) to dziedzina na styku informatyki, lingwistyki i uczenia maszynowego. Zajmuje się tym, jak komputer może analizować, rozumieć i tworzyć tekst lub mowę w języku, którym posługują się ludzie.

Dla komputera tekst to tylko ciąg znaków. Żeby model mógł się czegoś z tekstu nauczyć, trzeba go zamienić na liczby. Cała sztuka polega na tym, żeby przy tej zamianie stracić jak najmniej znaczenia. Utrudniają to cechy języka:

| Trudność | Przykład |
|---|---|
| **Fleksja** (odmiana słów) | „lekarz”, „lekarza”, „lekarzowi”, „lekarzem” to jedno słowo w czterech formach. Polski jest pod tym względem dużo trudniejszy niż angielski. |
| **Wieloznaczność** | „zamek” w drzwiach i „zamek” na wzgórzu; „Widziałem człowieka z lornetką” (kto miał lornetkę?) |
| **Negacja i kontekst** | „dobry” i „nie był dobry” mają przeciwny wydźwięk, choć dzielą słowo „dobry” |
| **Ironia** | „No pięknie, trzecia godzina w kolejce” |
| **Język potoczny i błędy** | „olewcze podejscie”, „super lekarz przez duże C”, brak polskich znaków |

## Zastosowania

| Zadanie | Przykład z życia | Na tych zajęciach |
|---|---|---|
| Klasyfikacja tekstu | filtr spamu, kierowanie zgłoszeń do działów | moduł 05 |
| Analiza sentymentu | monitoring opinii o produkcie lub marce | moduł 05 |
| Wyszukiwanie informacji | wyszukiwarka w sklepie, w dokumentacji firmy | moduł 04 |
| Podobieństwo dokumentów | wykrywanie duplikatów i plagiatów, rekomendacje artykułów | moduły 03, 06 |
| Rozpoznawanie nazw własnych (NER) | wyciąganie nazwisk, firm i kwot z umów | wzmianka w module 02 |
| Tłumaczenie maszynowe | tłumacz w przeglądarce | – |
| Streszczanie, odpowiadanie na pytania, czatboty | asystenci oparci na dużych modelach językowych (LLM) | moduł 07 (porównanie) |

Duże modele językowe (LLM) potrafią dziś wiele z tych zadań naraz. Klasyczne metody z tych zajęć nadal mają sens: są szybkie, tanie, działają na zwykłym laptopie, a ich decyzje da się wyjaśnić. Pomagają też zrozumieć, co dzieje się w środku LLM, bo tam również tekst zamienia się na tokeny i wektory.

## Podstawowe pojęcia na małym przykładzie

Weźmy trzy krótkie opinie:

```text
D1: Lekarz był bardzo miły.
D2: Lekarz nie był miły.
D3: Bardzo miła pani doktor.
```

| Pojęcie | Znaczenie | W przykładzie |
|---|---|---|
| **Korpus** | zbiór tekstów, na którym pracujemy | trzy opinie D1, D2, D3 |
| **Dokument** | pojedyncza jednostka korpusu (opinia, artykuł, rozdział książki) | D1 |
| **Token** | jednostka, na którą dzielimy tekst; zwykle słowo albo znak interpunkcyjny | D1 po podziale na słowa: `lekarz`, `był`, `bardzo`, `miły` |
| **Tokenizacja** | podział tekstu na tokeny | „Lekarz był bardzo miły.” → 4 tokeny-słowa |
| **Typ** | różne tokeny; każde słowo liczymy raz | w całym korpusie jest 12 tokenów, ale tylko 8 typów: `lekarz`, `był`, `bardzo`, `miły`, `nie`, `miła`, `pani`, `doktor` |
| **Słownik** (vocabulary) | zbiór wszystkich typów w korpusie | 8 słów powyżej |
| **Lemat** | forma podstawowa słowa (jak w słowniku języka polskiego) | `miły`, `miła` → `miły`; `był` → `być` |
| **Stop words** | bardzo częste słowa o małej treści, często usuwane | `i`, `w`, `się`, `na`. Uwaga: `nie` też bywa na liście stop words, a w D2 odwraca sens całej opinii! |
| **n-gram** | ciąg n kolejnych tokenów | bigramy (n = 2) w D2: `lekarz nie`, `nie był`, `był miły` |
| **Wektoryzacja** | zamiana dokumentu na wektor liczb | D2 jako liczby wystąpień słów ze słownika: `[1, 1, 0, 1, 1, 0, 0, 0]` |

Ostatni wiersz to zapowiedź modelu **Bag of Words** (moduł 03): dokument zamieniony na wektor liczb, które mówią, ile razy pojawiło się każde słowo ze słownika. Taki wektor można już podać algorytmowi uczenia maszynowego.

> **Do przemyślenia:** D1 i D2 dostaną bardzo podobne wektory (różnią się słowami `bardzo` i `nie`), a mają przeciwny wydźwięk. Za to D1 i D3 mają podobny sens, ale dzielą tylko słowo `bardzo`. Wrócimy do tego w modułach 03–06.

## Proces przetwarzania tekstu (pipeline NLP)

Niemal każdy projekt NLP przechodzi przez te same etapy:

```mermaid
flowchart LR
    A[Surowy tekst] --> B[Czyszczenie<br>i normalizacja]
    B --> C[Tokenizacja<br>lematyzacja<br>stop words]
    C --> D[Reprezentacja<br>BoW / TF-IDF / Word2Vec]
    D --> E[Model<br>klasyfikator, wyszukiwarka]
    E --> F[Ocena<br>i interpretacja]
```

| Etap | Pytanie | Moduł |
|---|---|---|
| Surowy tekst | skąd są dane i co w nich jest? | 01 (ten moduł) |
| Czyszczenie, tokenizacja | jak podzielić tekst i które formy słów połączyć? | 02 |
| Reprezentacja | jak zamienić tekst na liczby? | 03, 04, 06 |
| Model | co chcemy przewidzieć lub znaleźć? | 04, 05, 06 |
| Ocena i interpretacja | jak dobrze działa model i dlaczego tak decyduje? | 05, 07 |

W tym module zajmujemy się pierwszym etapem: patrzymy na surowe dane, zanim cokolwiek z nimi zrobimy. To krok, którego nie wolno pomijać, bo pokazuje, jakie problemy trzeba będzie rozwiązać w następnych etapach.

---

# Część B. Pierwsza analiza tekstów w Pythonie

W tej części używamy tylko czystego Pythona (moduły `re` i `collections`) oraz pandas i matplotlib do tabel i wykresów. Biblioteki NLP poznasz w module 02.

## Krok 1. Policz tokeny i typy w „Panu Tadeuszu”

Zaczynamy od najprostszej tokenizacji: wyrażenie regularne `[^\W\d_]+` znajduje ciągi liter. Oznacza „znaki, które nie są niczym innym niż literą”: `\W` to znaki niebędące literą ani cyfrą, `\d` to cyfry, `_` to podkreślenie. W Pythonie 3 obejmuje to także polskie litery. Cały tekst zamieniamy na małe litery, żeby „Litwa” i „litwa” były tym samym tokenem.

Licznik `Counter` z modułu `collections` zlicza wystąpienia elementów listy, a jego metoda `most_common(n)` zwraca n najczęstszych.

`01-wprowadzenie/step1_first_look.py`
```python
"""Pierwsze spojrzenie na tekst: znaki, słowa, słownik i najczęstsze słowa."""

import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOK_PATH = PROJECT_DIR / "data" / "wolnelektury" / "pan-tadeusz.txt"


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    text = BOOK_PATH.read_text(encoding="utf-8")

    print(f"Plik: {BOOK_PATH.name}")
    print(f"Znaki: {len(text):,}")
    print(f"Linie: {len(text.splitlines()):,}")
    print("\nPierwsze niepuste linie:")
    non_empty_lines = [line for line in text.splitlines() if line.strip()]
    print("\n".join(non_empty_lines[:6]))

    tokens = tokenize(text)
    vocabulary = set(tokens)
    print(f"\nTokeny (wszystkie wystąpienia słów): {len(tokens):,}")
    print(f"Typy (różne słowa, czyli słownik):   {len(vocabulary):,}")
    print(f"TTR (typy / tokeny):                  {len(vocabulary) / len(tokens):.3f}")
    print(f"\nPierwsze 15 tokenów: {tokens[:15]}")

    counts = Counter(tokens)
    print("\n20 najczęstszych słów:")
    for rank, (word, count) in enumerate(counts.most_common(20), start=1):
        share = count / len(tokens) * 100
        print(f"{rank:>3}. {word:<10} {count:>6}  ({share:.1f}% tekstu)")

    top20_share = sum(count for _, count in counts.most_common(20)) / len(tokens) * 100
    print(f"\n20 najczęstszych słów to {top20_share:.1f}% wszystkich tokenów.")

    hapaxes = [word for word, count in counts.items() if count == 1]
    print(f"Słowa, które wystąpiły tylko raz: {len(hapaxes):,} "
          f"({len(hapaxes) / len(vocabulary) * 100:.1f}% słownika), np. {hapaxes[:8]}")

    print("\nRóżne formy jednego słowa to dla komputera różne słowa:")
    for word in ["litwa", "litwy", "litwie", "litwo", "litwę"]:
        print(f"  {word:<7} {counts[word]:>4}")


if __name__ == "__main__":
    main()
```

Uruchom skrypt (prawy przycisk na pliku → **Run**). Wynik:

```text
Plik: pan-tadeusz.txt
Znaki: 445,727
Linie: 10,825

Pierwsze niepuste linie:
Adam Mickiewicz
Pan Tadeusz
czyli ostatni zajazd na Litwie
ISBN 978-83-288-2495-9
Księga pierwsza
Gospodarstwo

Tokeny (wszystkie wystąpienia słów): 68,202
Typy (różne słowa, czyli słownik):   18,766
TTR (typy / tokeny):                  0.275

Pierwsze 15 tokenów: ['adam', 'mickiewicz', 'pan', 'tadeusz', 'czyli', 'ostatni', 'zajazd', 'na', 'litwie', 'isbn', 'księga', 'pierwsza', 'gospodarstwo', 'powrót', 'panicza']

20 najczęstszych słów:
  1. i            2128  (3.1% tekstu)
  2. w            1694  (2.5% tekstu)
  3. się          1497  (2.2% tekstu)
  4. z            1384  (2.0% tekstu)
  5. na           1305  (1.9% tekstu)
  6. nie           938  (1.4% tekstu)
  7. jak           578  (0.8% tekstu)
  8. do            565  (0.8% tekstu)
  9. a             565  (0.8% tekstu)
 10. że            555  (0.8% tekstu)
 11. to            531  (0.8% tekstu)
 12. o             348  (0.5% tekstu)
 13. za            335  (0.5% tekstu)
 14. po            323  (0.5% tekstu)
 15. już           313  (0.5% tekstu)
 16. tak           312  (0.5% tekstu)
 17. co            289  (0.4% tekstu)
 18. od            236  (0.3% tekstu)
 19. lecz          206  (0.3% tekstu)
 20. bo            196  (0.3% tekstu)

20 najczęstszych słów to 21.0% wszystkich tokenów.
Słowa, które wystąpiły tylko raz: 11,837 (63.1% słownika), np. ['adam', 'isbn', 'modami', 'ówczesny', 'litwo', 'ojczyzno', 'opisuję', 'tęsknię']

Różne formy jednego słowa to dla komputera różne słowa:
  litwa      6
  litwy      8
  litwie    36
  litwo      1
  litwę      3
```

Co widać w wyniku:

- **TTR** (type-token ratio) to stosunek liczby typów do liczby tokenów. Mówi, jak bogate jest słownictwo: TTR = 1 oznacza, że żadne słowo się nie powtarza.
- **Najczęstsze słowa to spójniki i przyimki** („i”, „w”, „się”, „z”, „na”). 20 najczęstszych słów tworzy ponad 1/5 tekstu, a nic nie mówi o treści utworu. To kandydaci na **stop words**.
- **Ponad 60% słownika to słowa użyte tylko raz** (tzw. hapax legomena). Model nie nauczy się wiele o słowie, które widział jeden raz.
- **„Litwa” występuje w pięciu formach**, które dla komputera są pięcioma różnymi słowami. Połączyć je pozwoli **lematyzacja** (moduł 02).
- Pierwsze tokeny to `adam`, `mickiewicz`, `isbn`: metadane pliku, nie treść utworu. W prawdziwym projekcie trzeba je usunąć na etapie czyszczenia.

> **Sprawdź:** liczby tokenów i typów są takie jak w wyniku powyżej (68 202 tokeny, 18 766 typów).

## Krok 2. Porównaj utwory i autorów

Teraz te same statystyki dla wszystkich 18 utworów. Wyniki zbieramy w tabeli **pandas** (`DataFrame`): każdy utwór to wiersz, każda statystyka to kolumna. `merge` dołącza do statystyk autora i tytuł z pliku `sources.csv`, a `groupby` liczy średnie dla każdego autora.

Skrypt liczy dodatkowo:
- **STTR** (standardized TTR): TTR policzone zawsze na pierwszych 15 000 tokenach utworu,
- średnią długość słowa (w literach) i zdania (w słowach). Zdania dzielimy bardzo prosto: po kropce, wykrzykniku, pytajniku i wielokropku.

`01-wprowadzenie/step2_corpus_stats.py`
```python
"""Statystyki całego korpusu: porównanie utworów i autorów w tabeli pandas."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"
SAMPLE_SIZE = 15_000  # tyle tokenów bierzemy z każdego utworu do porównania bogactwa słownictwa


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def split_sentences(text: str) -> list[str]:
    """Bardzo prosty podział na zdania: po kropce, wykrzykniku, pytajniku lub wielokropku."""
    sentences = re.split(r"[.!?…]+", text)
    return [s for s in sentences if tokenize(s)]


def describe_book(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    tokens = tokenize(text)
    sentences = split_sentences(text)
    return {
        "file": path.name,
        "tokens": len(tokens),
        "types": len(set(tokens)),
        "ttr": len(set(tokens)) / len(tokens),
        "sttr": len(set(tokens[:SAMPLE_SIZE])) / SAMPLE_SIZE,
        "avg_word_len": sum(len(t) for t in tokens) / len(tokens),
        "avg_sentence_len": len(tokens) / len(sentences),
    }


def main() -> None:
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    stats = pd.DataFrame([describe_book(BOOKS_DIR / name) for name in sources["file"]])
    books = sources[["file", "author", "title"]].merge(stats, on="file")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    columns = ["title", "tokens", "types", "ttr", "sttr", "avg_word_len", "avg_sentence_len"]
    print("Utwory (posortowane wg liczby tokenów):")
    print(books.sort_values("tokens", ascending=False)[columns].round(3).to_string(index=False))

    print(f"\nCały korpus: {books['tokens'].sum():,} tokenów")

    by_author = books.groupby("author").agg(
        books=("file", "count"),
        tokens=("tokens", "sum"),
        sttr=("sttr", "mean"),
        avg_sentence_len=("avg_sentence_len", "mean"),
    )
    print("\nAutorzy:")
    print(by_author.sort_values("sttr", ascending=False).round(3).to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    books.to_csv(OUTPUT_DIR / "corpus_stats.csv", index=False)

    plot_data = books.sort_values("sttr")
    authors = plot_data["author"].unique()
    colors = dict(zip(authors, plt.cm.tab10.colors))
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.barh(plot_data["title"], plot_data["sttr"], color=[colors[a] for a in plot_data["author"]])
    ax.set_xlabel(f"Udział różnych słów wśród pierwszych {SAMPLE_SIZE} tokenów (STTR)")
    ax.set_title("Bogactwo słownictwa w utworach z korpusu")
    legend_items = [Patch(color=colors[author], label=author) for author in authors]
    ax.legend(handles=legend_items, title="Autor", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "corpus_sttr.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'corpus_sttr.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Utwory (posortowane wg liczby tokenów):
                                      title  tokens  types   ttr  sttr  avg_word_len  avg_sentence_len
                                  Quo vadis  168558  25918 0.154 0.358         5.179            15.067
                           Potop, tom drugi  149795  26010 0.174 0.324         5.245            12.174
                           Lalka, tom drugi  129582  22167 0.171 0.341         5.175             9.761
                        Potop, tom pierwszy  121683  22001 0.181 0.354         5.177            11.109
             Ogniem i mieczem, tom pierwszy  121671  23406 0.192 0.377         5.199            12.459
                        Krzyżacy, tom drugi  121201  20792 0.172 0.323         5.019            15.389
                Ogniem i mieczem, tom drugi  117713  21718 0.184 0.333         5.121            12.197
                        Lalka, tom pierwszy  116880  22079 0.189 0.383         5.242            10.183
                          Potop, tom trzeci  109354  21157 0.193 0.354         5.246            13.104
                     Krzyżacy, tom pierwszy  105958  18885 0.178 0.350         5.008            14.278
                      W pustyni i w puszczy  100002  18013 0.180 0.333         5.122            15.454
              Ziemia obiecana, tom pierwszy   88364  19481 0.220 0.361         5.308            12.949
                 Ziemia obiecana, tom drugi   83031  18027 0.217 0.363         5.255            13.121
                               Przedwiośnie   81386  22924 0.282 0.433         5.460            11.271
Pan Tadeusz, czyli ostatni zajazd na Litwie   68202  18766 0.275 0.418         5.187            17.115
                     Nad Niemnem, tom drugi   53626  14184 0.264 0.365         5.244            14.427
                  Nad Niemnem, tom pierwszy   47396  13262 0.280 0.382         5.332            13.973
                          Dziady, część III   19789   6758 0.342 0.374         4.909            11.049

Cały korpus: 1,804,191 tokenów

Autorzy:
                             books   tokens   sttr  avg_sentence_len
author                                                              
Stefan Żeromski                  1    81386  0.433            11.271
Adam Mickiewicz                  2    87991  0.396            14.082
Eliza Orzeszkowa                 2   101022  0.373            14.200
Bolesław Prus                    2   246462  0.362             9.972
Władysław Stanisław Reymont      2   171395  0.362            13.035
Henryk Sienkiewicz               9  1115935  0.345            13.470

Wykres zapisany: C:\Users\...\nlp-zajecia\output\corpus_sttr.png
```

![Bogactwo słownictwa (STTR) w utworach z korpusu](img/01-wprowadzenie/02-corpus-sttr.png)

Dlaczego potrzebne jest STTR? Porównaj kolumnę `ttr` z liczbą tokenów: im dłuższy utwór, tym niższe TTR („Quo vadis” 0.154, „Dziady” 0.342). W długim tekście słowa zaczynają się powtarzać, więc TTR spada niezależnie od stylu autora. Porównywać można tylko teksty tej samej długości, dlatego STTR liczymy na równych próbkach.

Wnioski z porównania: najbogatsze słownictwo ma „Przedwiośnie” i „Pan Tadeusz”, a najuboższe kolejne tomy powieści Sienkiewicza. To jednak tylko próbka: STTR z pierwszych 15 000 tokenów opisuje początek utworu, nie cały utwór. Średnia długość zdania jest zawyżona dla „Pana Tadeusza”, bo w poezji zdanie często ciągnie się przez kilka wersów.

> **Sprawdź:** w folderze `output/` w projekcie są pliki `corpus_stats.csv` i `corpus_sttr.png`.

## Krok 3. Sprawdź prawo Zipfa

Prawo Zipfa mówi, że jeśli posortujemy słowa od najczęstszego, to częstość słowa jest w przybliżeniu odwrotnie proporcjonalna do jego miejsca w rankingu (rangi): f(r) ≈ C / r. Drugie słowo występuje mniej więcej dwa razy rzadziej niż pierwsze, dziesiąte dziesięć razy rzadziej itd. Wtedy iloczyn ranga × częstość jest mniej więcej stały.

Na wykresie z obiema osiami w skali logarytmicznej (`loglog`) taka zależność jest linią prostą.

`01-wprowadzenie/step3_zipf.py`
```python
"""Prawo Zipfa: częstość słowa jest odwrotnie proporcjonalna do jego miejsca w rankingu."""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
OUTPUT_DIR = PROJECT_DIR / "output"


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def main() -> None:
    counts = Counter()
    for path in sorted(BOOKS_DIR.glob("*.txt")):
        counts.update(tokenize(path.read_text(encoding="utf-8")))

    total = sum(counts.values())
    ranked = counts.most_common()
    print(f"Korpus: {total:,} tokenów, {len(ranked):,} różnych słów\n")

    print("Ranga  Słowo          Częstość   Ranga × częstość")
    for rank in [1, 2, 3, 10, 100, 1_000, 10_000, 100_000]:
        word, freq = ranked[rank - 1]
        print(f"{rank:>6}  {word:<12} {freq:>10,}   {rank * freq:>12,}")

    covered = 0
    for needed, (_, freq) in enumerate(ranked, start=1):
        covered += freq
        if covered >= total / 2:
            break
    print(f"\nPołowę wszystkich tokenów tworzy zaledwie {needed} najczęstszych słów "
          f"({needed / len(ranked) * 100:.2f}% słownika).")
    once = sum(1 for _, freq in ranked if freq == 1)
    print(f"Słów użytych tylko raz: {once:,} ({once / len(ranked) * 100:.1f}% słownika).")

    ranks = range(1, len(ranked) + 1)
    freqs = [freq for _, freq in ranked]
    # prawo Zipfa: f(r) = C / r; stałą C bierzemy jako medianę iloczynu ranga × częstość
    constant = np.median([r * f for r, f in zip(ranks, freqs)][9:10_000])
    ideal = [constant / r for r in ranks]
    print(f"Stała C (mediana ranga × częstość dla rang 10–10 000): {constant:,.0f}")

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ranks, freqs, label="korpus Wolnych Lektur")
    ax.loglog(ranks, ideal, "--", label=f"prawo Zipfa: {constant:,.0f} / r")
    for rank in [1, 10, 100, 1_000]:
        word, freq = ranked[rank - 1]
        ax.annotate(word, (rank, freq), textcoords="offset points", xytext=(5, 5))
    ax.set_xlabel("Ranga słowa (skala logarytmiczna)")
    ax.set_ylabel("Liczba wystąpień (skala logarytmiczna)")
    ax.set_title("Prawo Zipfa w polskiej literaturze")
    ax.legend()
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "zipf.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'zipf.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Korpus: 1,804,191 tokenów, 126,745 różnych słów

Ranga  Słowo          Częstość   Ranga × częstość
     1  i                66,363         66,363
     2  się              46,407         92,814
     3  w                38,960        116,880
    10  że               18,901        189,010
   100  potem             1,574        157,400
  1000  zęby                179        179,000
 10000  zjawisko             18        180,000
100000  upieczon              1        100,000

Połowę wszystkich tokenów tworzy zaledwie 439 najczęstszych słów (0.35% słownika).
Słów użytych tylko raz: 58,542 (46.2% słownika).
Stała C (mediana ranga × częstość dla rang 10–10 000): 180,660

Wykres zapisany: C:\Users\...\nlp-zajecia\output\zipf.png
```

![Prawo Zipfa w korpusie Wolnych Lektur](img/01-wprowadzenie/03-zipf.png)

Prawo Zipfa sprawdza się bardzo dobrze w środkowej części wykresu (rangi od ok. 10 do 10 000): ranga × częstość wynosi tam ok. 180 000. Odchylenia są na obu końcach: kilka najczęstszych słów występuje rzadziej, niż przewiduje prawo, a na końcu są „schodki” słów użytych 1, 2, 3 razy.

Co z tego wynika dla NLP:
- **kilkaset słów tworzy połowę tekstu**, to głównie słowa funkcyjne: „i”, „się”, „w”. Dlatego w module 04 zmniejszymy ich wagę (TF-IDF), a w module 02 nauczysz się je usuwać,
- **prawie połowa słownika to słowa użyte raz**. Wektor Bag of Words z 126 tysiącami kolumn byłby prawie cały wypełniony zerami. Dlatego w module 03 będziemy ograniczać słownik do słów, które występują wystarczająco często.

## Krok 4. Zobacz słowo w kontekście

Statystyki mówią, *ile razy* słowo występuje, ale nie *jak* jest użyte. Do tego służy **konkordancja** (KWIC, keyword in context): lista wystąpień słowa razem z kilkudziesięcioma znakami przed i po nim. Tak pracują językoznawcy, a w projektach NLP to szybki sposób, żeby sprawdzić, co naprawdę kryje się za liczbami.

Wyrażenie `\bojczyzn\w*` znajduje słowa zaczynające się od „ojczyzn” (`\b` to granica słowa, `\w*` to dowolna końcówka).

`01-wprowadzenie/step4_concordance.py`
```python
"""Konkordancja: każde wystąpienie słowa razem z jego otoczeniem (tzw. KWIC, keyword in context)."""

import re
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"

QUERY = "ojczyzn"  # początek słowa: znajdzie ojczyzna, ojczyzny, ojczyznę...
CONTEXT = 40       # ile znaków pokazać z każdej strony
MAX_LINES = 12


def find_occurrences(text: str, prefix: str) -> list[re.Match]:
    pattern = re.compile(rf"\b{prefix}\w*", re.IGNORECASE)
    return list(pattern.finditer(text))


def show_in_context(text: str, match: re.Match) -> str:
    left = text[max(0, match.start() - CONTEXT):match.start()]
    right = text[match.end():match.end() + CONTEXT]
    left = " ".join(left.split())  # zamiana znaków nowej linii i wielu spacji na jedną spację
    right = " ".join(right.split())
    return f"{left:>{CONTEXT}} [{match.group()}] {right:<{CONTEXT}}"


def main() -> None:
    forms = Counter()
    per_book = Counter()
    lines = []

    for path in sorted(BOOKS_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for match in find_occurrences(text, QUERY):
            forms[match.group().lower()] += 1
            per_book[path.stem] += 1
            if len(lines) < MAX_LINES:
                lines.append(f"{path.stem[:18]:<18} {show_in_context(text, match)}")

    print(f"Szukam słów zaczynających się od „{QUERY}”\n")
    print("\n".join(lines))

    print(f"\nZnalezione formy ({sum(forms.values())} wystąpień):")
    for form, count in forms.most_common():
        print(f"  {form:<14} {count:>4}")

    print("\nW których utworach:")
    for book, count in per_book.most_common():
        print(f"  {book:<38} {count:>4}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Szukam słów zaczynających się od „ojczyzn”

dziady-dziady-poem  rzełamano w ręku; Żywy, zostanę dla mej [ojczyzny] umarły, I myśl legnie zamknięta w duszy 
dziady-dziady-poem       cię strąca! Teraz duszą jam w moję [ojczyznę] wcielony; Ciałem połknąłem jej dusz     
dziady-dziady-poem         Ciałem połknąłem jej duszę, Ja i [ojczyzna] to jedno. Nazywam się Milijon — bo      
dziady-dziady-poem      Kocham i cierpię katusze. Patrzę na [ojczyznę] biedną, Jak syn na ojca wplecionego     
dziady-dziady-poem      spać, północ biła. EWA Jużem się za [ojczyznę] moję pomodliła, Jak nauczono, i za ojca 
dziady-dziady-poem  ni tak daleko, ale to są dziatki Jednej [ojczyzny] naszej, Polski, jednej matki. Litwin, c 
krzyzacy-tom-drugi  eczne słowa mówią, z zamorskiej Anglii, [ojczyzny] celnych łuczników, i nawet z dalekiej H 
lalka-tom-drugi     ofierze dla dobra rodziny, a może nawet [ojczyzny] . Bawiłbym się w końcu śledząc, w jaki s
lalka-tom-pierwszy  iała, jak gorąco kocha tę swoją duchową [ojczyznę] , gdzie kryształowe pająki zastępują sło
lalka-tom-pierwszy  ię, posągi i kolumny — drzewa. Tę drugą [ojczyznę] , która ogarnia arystokrację wszystkich 
lalka-tom-pierwszy   ba, nawet mnożyliby się. Co za piękne, [ojczyzno] , będziesz miała potomstwo, urodzone i w
nad-niemnem-tom-pi  nie i śpiewa: „Bywaj, dziewczę, zdrowe, [ojczyzna] mię woła!” A potem ja jemu śpiewam: „Sz 

Znalezione formy (326 wystąpień):
  ojczyzny        185
  ojczyznę         80
  ojczyzna         46
  ojczyzną         11
  ojczyzno          4

W których utworach:
  potop-tom-drugi                          87
  potop-tom-pierwszy                       87
  potop-tom-trzeci                         65
  ogniem-i-mieczem-tom-pierwszy            23
  ogniem-i-mieczem-tom-drugi               19
  pan-tadeusz                              19
  przedwiosnie                              7
  dziady-dziady-poema-dziady-czesc-iii      6
  quo-vadis                                 6
  lalka-tom-pierwszy                        3
  krzyzacy-tom-drugi                        1
  lalka-tom-drugi                           1
  nad-niemnem-tom-pierwszy                  1
  ziemia-obiecana-tom-pierwszy              1
```

Wyszukiwanie po początku słowa to prosty sposób na połączenie form odmiany. Ma jednak wadę, którą odkryjesz w zadaniu 2: nie wszystkie formy słowa „ojczyzna” zaczynają się od „ojczyzn”.

## Krok 5. Przyjrzyj się opiniom do analizy sentymentu

Na koniec drugi zbiór danych: opinie PolEmo 2.0, na których w module 05 wytrenujemy klasyfikator sentymentu. Wczytujemy plik CSV do pandas, nadajemy etykietom polskie nazwy (`map`) i liczymy, ile jest opinii w każdej klasie i jak są długie.

Potem szukamy słów **typowych** dla opinii pozytywnych i negatywnych. Dla każdego słowa liczymy, jaką część wszystkich słów w opiniach pozytywnych stanowi, i dzielimy przez to samo dla opinii negatywnych. Wynik 10× oznacza, że słowo jest 10 razy częstsze w opiniach pozytywnych. Do licznika i mianownika dodajemy 1, żeby słowo nieobecne w jednej z grup nie dawało dzielenia przez zero.

`01-wprowadzenie/step5_reviews_first_look.py`
```python
"""Pierwsze spojrzenie na opinie PolEmo 2.0: etykiety, długości i słowa typowe dla opinii."""

import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"
OUTPUT_DIR = PROJECT_DIR / "output"

LABEL_NAMES = {
    "__label__meta_plus_m": "pozytywna",
    "__label__meta_minus_m": "negatywna",
    "__label__meta_zero": "neutralna",
    "__label__meta_amb": "niejednoznaczna",
}
MIN_COUNT = 30  # słowo musi wystąpić co najmniej tyle razy, żeby liczyć dla niego proporcje


def tokenize(text: str) -> list[str]:
    """Dzieli tekst na słowa: ciągi liter (także polskich), zamienione na małe litery."""
    return re.findall(r"[^\W\d_]+", text.lower())


def count_words(texts: pd.Series) -> Counter:
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))
    return counts


def main() -> None:
    reviews = pd.read_csv(TRAIN_PATH)
    reviews["label"] = reviews["target"].map(LABEL_NAMES)
    reviews["words"] = reviews["sentence"].apply(lambda text: len(tokenize(text)))

    print(f"Opinii w zbiorze treningowym: {len(reviews)}\n")
    summary = reviews.groupby("label").agg(
        reviews=("sentence", "count"),
        avg_words=("words", "mean"),
        median_words=("words", "median"),
    ).sort_values("reviews", ascending=False)
    summary["share_%"] = summary["reviews"] / len(reviews) * 100
    print(summary.round(1).to_string())

    print("\nPrzykładowe opinie (pierwsze 150 znaków):")
    for label in LABEL_NAMES.values():
        example = reviews[reviews["label"] == label].iloc[0]["sentence"]
        print(f"\n[{label}] {example[:150]}...")

    positive = count_words(reviews.loc[reviews["label"] == "pozytywna", "sentence"])
    negative = count_words(reviews.loc[reviews["label"] == "negatywna", "sentence"])

    print("\nNajczęstsze słowa:")
    print(f"  pozytywne: {[word for word, _ in positive.most_common(12)]}")
    print(f"  negatywne: {[word for word, _ in negative.most_common(12)]}")

    pos_total, neg_total = sum(positive.values()), sum(negative.values())
    ratios = {}
    for word in set(positive) | set(negative):
        if positive[word] + negative[word] >= MIN_COUNT:
            pos_share = (positive[word] + 1) / pos_total  # +1, żeby nie dzielić przez zero
            neg_share = (negative[word] + 1) / neg_total
            ratios[word] = pos_share / neg_share
    ranked = sorted(ratios, key=ratios.get)

    print(f"\nSłowa najbardziej typowe dla opinii (min. {MIN_COUNT} wystąpień):")
    print("  pozytywnych: " + ", ".join(f"{w} ({ratios[w]:.1f}×)" for w in reversed(ranked[-10:])))
    print("  negatywnych: " + ", ".join(f"{w} ({1 / ratios[w]:.1f}×)" for w in ranked[:10]))

    fig, (ax_counts, ax_len) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_counts.bar(summary.index, summary["reviews"], color="tab:blue")
    ax_counts.set_title("Liczba opinii w klasach")
    ax_counts.set_ylabel("Liczba opinii")
    order = list(summary.index)
    ax_len.boxplot([reviews.loc[reviews["label"] == label, "words"] for label in order],
                   tick_labels=order, showfliers=False)
    ax_len.set_title("Długość opinii (bez wartości odstających)")
    ax_len.set_ylabel("Liczba słów")
    fig.tight_layout()

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / "reviews_overview.png", dpi=120)
    print(f"\nWykres zapisany: {OUTPUT_DIR / 'reviews_overview.png'}")
    plt.show()


if __name__ == "__main__":
    main()
```

Wynik:

```text
Opinii w zbiorze treningowym: 5783

                 reviews  avg_words  median_words  share_%
label                                                     
negatywna           2194      124.5         104.0     37.9
pozytywna           1568       99.8          88.0     27.1
niejednoznaczna     1050      108.9          91.0     18.2
neutralna            971      113.1         110.0     16.8

Przykładowe opinie (pierwsze 150 znaków):

[pozytywna] Super lekarz i człowiek przez duże C . Bardzo duże doświadczenie i trafne diagnozy . Wielka cierpliwość do ludzi starszych . Od lat opiekuje się moją ...

[negatywna] Bardzo olewcze podejscie do pacjenta . Przyprowadzajac dziecko z ostra wysypka na calym ciele trwajaca od 2 tygodni Pani doktor stwierdzila ze nie wid...

[neutralna] " Konsumenci oczywiście kierują się ceną . Te leki są tańsze , ale dzisiaj nie możemy już powiedzieć , że znacznie tańsze . Jest to mniej krępujące , ...

[niejednoznaczna] Lekarz zalecił mi kurację alternatywną do dotychczasowej , więc jeszcze nie daję najwyższej oceny ( zobaczymy na ile okaże się skuteczna ) . Do Pana d...

Najczęstsze słowa:
  pozytywne: ['i', 'w', 'na', 'z', 'nie', 'się', 'do', 'bardzo', 'to', 'jest', 'm', 'że']
  negatywne: ['nie', 'w', 'i', 'na', 'z', 'się', 'to', 'do', 'm', 'że', 'po', 'jest']

Słowa najbardziej typowe dla opinii (min. 30 wystąpień):
  pozytywnych: konkretny (59.3×), przepyszne (29.7×), najwyższym (26.2×), sumieniem (21.4×), przestronne (20.6×), wspaniały (19.6×), świetny (19.2×), pomocna (16.9×), przystanek (16.9×), powołania (13.5×)
  negatywnych: odradzam (78.5×), brudne (48.4×), masakra (38.4×), brudny (33.2×), smród (31.5×), recepcjonistka (25.2×), syf (24.6×), grzyb (24.6×), brudna (23.2×), śmierdzi (21.8×)

Wykres zapisany: C:\Users\...\nlp-zajecia\output\reviews_overview.png
```

![Liczba i długość opinii w klasach](img/01-wprowadzenie/05-reviews-overview.png)

Wnioski, które przydadzą się w kolejnych modułach:

1. **Klasy nie są równe**: opinii negatywnych jest ponad dwa razy więcej niż neutralnych. Model, który zawsze odpowiada „negatywna”, miałby 38% trafności. To punkt odniesienia dla klasyfikatora w module 05.
2. **Najczęstsze słowa są w obu grupach te same** („i”, „w”, „nie”, „na”). Same częstości nie odróżnią opinii pozytywnej od negatywnej. Trzeba patrzeć na słowa, które są *charakterystyczne* dla grupy, a to właśnie robi TF-IDF (moduł 04) i klasyfikator (moduł 05).
3. **Słowa typowe dla klasy mają sens**: „odradzam”, „brudne”, „masakra”, „smród” po stronie negatywnej; „świetny”, „wspaniały”, „przepyszne” po stronie pozytywnej. Pojawiają się jednak też słowa, które pasują przypadkiem: „przystanek” (hotele blisko przystanku zbierają dobre opinie) albo „recepcjonistka” (o recepcji piszą zwykle niezadowoleni goście). Model uczy się takich skojarzeń tak samo jak tych sensownych.
4. **Dziwny token `m`** jest wśród najczęstszych. Twórcy zbioru oddzielili końcówki osobowe czasowników: „była m”, „leczyła m”. Zobaczysz to w zadaniu 3. Tokenizację trzeba zawsze dopasować do danych.
5. **Teksty są już podzielone spacjami** przed znakami interpunkcyjnymi („doktor .”), część opinii jest bez polskich znaków („podejscie”, „calym”). To typowe dla danych z internetu.

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `FileNotFoundError: ...data\wolnelektury\pan-tadeusz.txt` | dane nie zostały pobrane albo folder modułu leży w złym miejscu | uruchom `00-przygotowanie/download_data.py`; folder `01-wprowadzenie` musi być w katalogu głównym projektu, obok `data/` |
| `ModuleNotFoundError: No module named 'pandas'` | skrypt uruchomiony innym interpreterem niż `.venv` projektu | sprawdź interpreter w prawym dolnym rogu PyCharma ([moduł 00](00-przygotowanie.md), Typowe problemy) |
| Wykres nie pojawia się albo skrypt „wisi” na końcu | okno wykresu jest otwarte; skrypt kończy się dopiero po jego zamknięciu | zamknij okno wykresu; plik PNG i tak jest zapisany w `output/` |
| Wykres otwiera się w panelu *SciView* zamiast w osobnym oknie | ustawienie PyCharma | to nie błąd; wykres jest też zapisany w `output/` |
| Zamiast polskich liter w konsoli są „krzaki” | konsola nie używa UTF-8 | uruchamiaj skrypty z PyCharma (konsola PyCharma używa UTF-8) albo ustaw zmienną `PYTHONIOENCODING=utf-8` |
| Inne liczby w wyniku niż w instrukcji | w `download_data.py` zmieniono listę utworów (np. w zadaniu z modułu 00) | to normalne; wnioski powinny pozostać takie same |

## Zadania

1. **Inny utwór.** Zmień w `step1_first_look.py` plik na `quo-vadis.txt`. Porównaj TTR i udział słów użytych tylko raz z wynikami dla „Pana Tadeusza”. Dlaczego TTR jest tak różne? Która statystyka z kroku 2 pozwala uczciwie porównać oba utwory?
2. **Brakujące formy.** Uruchom `step4_concordance.py` dla `QUERY = "ojczyź"`. Ile wystąpień pominęło pierwsze wyszukiwanie? Zaproponuj wyrażenie regularne, które znajdzie wszystkie formy słowa „ojczyzna” naraz, i sprawdź je w skrypcie.
3. **Token `m`.** Zmień w `step4_concordance.py` folder i pliki tak, żeby przeszukać opinie z `data/polemo2/train.csv` (wystarczy wczytać plik jako jeden tekst). Znajdź kontekst samotnego tokenu `m` (podpowiedź: `QUERY = "m"` znajdzie wszystkie słowa na „m”, więc zmień wzorzec na `\bm\b`). Jakie słowa stoją przed nim?
4. **Stop words.** Dopisz w `step1_first_look.py` listę 20 najczęstszych słów z wyniku jako `STOP_WORDS` i wypisz 20 najczęstszych słów *z pominięciem* tej listy. Czy wynik lepiej opisuje treść „Pana Tadeusza”? Czy któreś ze słów z listy jest jednak ważne dla znaczenia tekstu?

## Pytania kontrolne

1. Czym różni się token od typu? Ile tokenów i ile typów ma zdanie „Ala ma kota, a kot ma Alę.” (bez interpunkcji, małymi literami)?
2. Dlaczego TTR nie nadaje się do porównywania tekstów różnej długości i jak sobie z tym radzimy?
3. Co mówi prawo Zipfa i jakie dwie konsekwencje ma dla budowania słownika modelu?
4. Dlaczego usunięcie słowa „nie” jako stop word może zaszkodzić analizie sentymentu?
5. Zbiór opinii ma 38% opinii negatywnych. Jaką trafność ma „model”, który każdą opinię uznaje za negatywną, i po co nam ta liczba?

## Zadania dodatkowe

1. **Polskie znaki.** Część opinii PolEmo jest napisana bez polskich znaków. Napisz funkcję, która sprawdza, czy opinia zawiera choć jedną literę z `ąćęłńóśźż`, i policz, jaki procent opinii jest bez polskich znaków. Czy ten procent jest różny w klasach?
2. **Długość a sentyment.** Policz korelację liczby słów w opinii z tym, czy opinia jest negatywna (`reviews["label"] == "negatywna"`). Czy sama długość opinii mogłaby być przydatną cechą dla klasyfikatora?
3. **Prawo Zipfa dla opinii.** Przerób `step3_zipf.py` tak, żeby rysował wykres dla opinii z PolEmo zamiast dla literatury. Czy prawo Zipfa działa też dla krótkich tekstów z internetu? Ile słów tworzy połowę tokenów w opiniach?
