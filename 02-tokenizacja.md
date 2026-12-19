# 02. Tokenizacja i przetwarzanie wstępne

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** przygotować tekst do analizy: podzielić go na tokeny, ujednolicić, usunąć zbędne słowa, sprowadzić słowa do formy podstawowej i zbudować n-gramy.
**Czas:** ~90 min. **Wymagania:** [moduł 01](01-wprowadzenie.md).

**Efekty uczenia się.** Po ukończeniu modułu:
- porównujesz tokenizatory (wyrażenia regularne, NLTK, spaCy) i dobierasz tokenizator do danych,
- stosujesz kroki normalizacji tekstu i oceniasz ich wpływ na rozmiar słownika,
- usuwasz stop words i dostosowujesz ich listę do zadania (np. analizy sentymentu),
- wyjaśniasz różnicę między stemmingiem a lematyzacją i lematyzujesz polski tekst w spaCy,
- budujesz n-gramy i wyjaśniasz, jaki kontekst zachowują,
- opisujesz tokenizację podwyrazową (BPE) stosowaną w dużych modelach językowych,
- budujesz aplikację Flask, która pokazuje wyniki przetwarzania tekstu.

W module 01 tokenizowaliśmy tekst jednym wyrażeniem regularnym i od razu zobaczyliśmy problemy: „Litwa” w pięciu formach, dziwny token `m`, najczęstsze słowa bez treści. W tym module rozwiązujemy je po kolei. Każdy krok to decyzja, a nie przepis: to, co pomaga w jednym zadaniu, w innym może szkodzić.

Kod modułu jest w folderze [`code/02-tokenizacja/`](code/02-tokenizacja/).

---

# Część A. Przetwarzanie wstępne krok po kroku

## Krok 1. Porównaj tokenizatory

**Tokenizacja** to podział tekstu na tokeny. Wydaje się prosta („dziel po spacjach”), ale tekst z życia zawiera skróty („Dr.”, „godz.”), godziny, kwoty, adresy e-mail, emotikony i słowa z łącznikiem. Porównamy pięć sposobów:

| Tokenizator | Jak działa |
|---|---|
| `str.split()` | dzieli po białych znakach; interpunkcja zostaje przyklejona do słów |
| `re.findall(r"\w+")` | ciągi liter i cyfr; wszystko inne to separator |
| `re.findall(r"[^\W\d_]+")` | tylko litery (tak jak w module 01) |
| NLTK `word_tokenize` | reguły i wyjątki dla języka (zna typowe skróty), interpunkcja jako osobne tokeny |
| spaCy | reguły dla języka polskiego + wyjątki; dodatkowo dzieli tekst na zdania z pomocą modelu |

`02-tokenizacja/step1_tokenizers.py`
```python
"""Porównanie tokenizatorów: split, wyrażenia regularne, NLTK i spaCy."""

import re

import spacy
from nltk.tokenize import sent_tokenize, word_tokenize

TEXT = ("Dr. Kowalski przyjął mnie o godz. 10:30 w Warszawie, ale... nie polecam!!! "
        "Wizyta kosztowała 250 zł. Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.")


def show(name: str, tokens: list[str]) -> None:
    print(f"\n{name}\n   liczba tokenów: {len(tokens)}")
    print(" | ".join(tokens))


def main() -> None:
    print(f"Tekst:\n{TEXT}")

    print("\n=== Podział na słowa ===")
    show("1. str.split() – podział po spacjach", TEXT.split())
    show(r"2. re.findall(r'\w+') – ciągi liter i cyfr", re.findall(r"\w+", TEXT))
    show(r"3. re.findall(r'[^\W\d_]+') – tylko litery (moduł 01)", re.findall(r"[^\W\d_]+", TEXT))
    show("4. NLTK word_tokenize", word_tokenize(TEXT, language="polish"))

    nlp = spacy.load("pl_core_news_md")
    doc = nlp(TEXT)
    show("5. spaCy", [token.text for token in doc])

    print("\n=== Podział na zdania ===")
    print("\nWyrażenie regularne (po . ! ?):")
    for sentence in re.split(r"(?<=[.!?])\s+", TEXT):
        print(f"  - {sentence}")
    print("\nNLTK sent_tokenize:")
    for sentence in sent_tokenize(TEXT, language="polish"):
        print(f"  - {sentence}")
    print("\nspaCy (doc.sents):")
    for sentence in doc.sents:
        print(f"  - {sentence.text}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Tekst:
Dr. Kowalski przyjął mnie o godz. 10:30 w Warszawie, ale... nie polecam!!! Wizyta kosztowała 250 zł. Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.

=== Podział na słowa ===

1. str.split() – podział po spacjach
   liczba tokenów: 24
Dr. | Kowalski | przyjął | mnie | o | godz. | 10:30 | w | Warszawie, | ale... | nie | polecam!!! | Wizyta | kosztowała | 250 | zł. | Pisz: | jan.kowalski@example.com | :) | Biało-czerwony | szalik | zostawiłam | w | poczekalni.

2. re.findall(r'\w+') – ciągi liter i cyfr
   liczba tokenów: 28
Dr | Kowalski | przyjął | mnie | o | godz | 10 | 30 | w | Warszawie | ale | nie | polecam | Wizyta | kosztowała | 250 | zł | Pisz | jan | kowalski | example | com | Biało | czerwony | szalik | zostawiłam | w | poczekalni

3. re.findall(r'[^\W\d_]+') – tylko litery (moduł 01)
   liczba tokenów: 25
Dr | Kowalski | przyjął | mnie | o | godz | w | Warszawie | ale | nie | polecam | Wizyta | kosztowała | zł | Pisz | jan | kowalski | example | com | Biało | czerwony | szalik | zostawiłam | w | poczekalni

4. NLTK word_tokenize
   liczba tokenów: 36
Dr | . | Kowalski | przyjął | mnie | o | godz. | 10:30 | w | Warszawie | , | ale | ... | nie | polecam | ! | ! | ! | Wizyta | kosztowała | 250 | zł | . | Pisz | : | jan.kowalski | @ | example.com | : | ) | Biało-czerwony | szalik | zostawiłam | w | poczekalni | .

5. spaCy
   liczba tokenów: 38
Dr | . | Kowalski | przyjął | mnie | o | godz | . | 10:30 | w | Warszawie | , | ale | . | . | . | nie | polecam | ! | ! | ! | Wizyta | kosztowała | 250 | zł | . | Pisz | : | jan.kowalski@example.com | :) | Biało | - | czerwony | szalik | zostawiłam | w | poczekalni | .

=== Podział na zdania ===

Wyrażenie regularne (po . ! ?):
  - Dr.
  - Kowalski przyjął mnie o godz.
  - 10:30 w Warszawie, ale...
  - nie polecam!!!
  - Wizyta kosztowała 250 zł.
  - Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.

NLTK sent_tokenize:
  - Dr.
  - Kowalski przyjął mnie o godz. 10:30 w Warszawie, ale... nie polecam!!!
  - Wizyta kosztowała 250 zł.
  - Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.

spaCy (doc.sents):
  - Dr. Kowalski przyjął mnie o godz. 10:30 w Warszawie, ale... nie polecam!!!
  - Wizyta kosztowała 250 zł.
  - Pisz: jan.kowalski@example.com :) Biało-czerwony szalik zostawiłam w poczekalni.
```

Porównaj wyniki:

- `split()` zostawia `Warszawie,` i `polecam!!!`, więc „polecam” i „polecam!!!” byłyby różnymi słowami.
- `\w+` rozbija godzinę `10:30` i adres e-mail na kawałki. Wersja „tylko litery” w ogóle gubi liczby (cena 250 zł znika).
- NLTK zachowuje `godz.` i `10:30`, ale rozkłada adres e-mail i emotikonę `:)` na części.
- spaCy rozpoznaje adres e-mail i emotikonę jako całość, ale rozdziela `Biało-czerwony` i kropkę w `godz.`.
- **Podział na zdania:** wyrażenie regularne myli kropkę po skrócie z końcem zdania („Dr.”, „godz.”). NLTK radzi sobie z „godz.”, ale nie z „Dr.”. spaCy dzieli poprawnie.

> **Wniosek:** nie ma jednego najlepszego tokenizatora. Do opinii, w których liczą się słowa, wystarczą wyrażenia regularne. Gdy potrzebne są lematy, części mowy albo zdania, używamy spaCy.

## Krok 2. Znormalizuj tekst

**Normalizacja** sprowadza różne zapisy tego samego słowa do jednej postaci. Każdy krok zmniejsza słownik, a mniejszy słownik to więcej przykładów na każde słowo dla modelu. Sprawdzimy to na opiniach PolEmo.

Polskie znaki usuwamy metodą `str.translate`: `str.maketrans` buduje tabelę „znak → znak” (ą → a, ć → c...), a `translate` podmienia wszystkie znaki naraz.

`02-tokenizacja/step2_normalization.py`
```python
"""Normalizacja tekstu: jak kolejne kroki zmieniają słownik opinii PolEmo."""

import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

POLISH_TO_ASCII = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def vocabulary_size(texts: list[str], tokenizer) -> int:
    vocabulary = set()
    for text in texts:
        vocabulary.update(tokenizer(text))
    return len(vocabulary)


def remove_polish_chars(text: str) -> str:
    return text.translate(POLISH_TO_ASCII)


def letters_only(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text)


def main() -> None:
    texts = pd.read_csv(TRAIN_PATH)["sentence"].tolist()

    steps = [
        ("1. podział po spacjach (split)", lambda t: t.split()),
        ("2. + małe litery (lower)", lambda t: t.lower().split()),
        ("3. + tylko litery (bez cyfr i interpunkcji)", lambda t: letters_only(t.lower())),
        ("4. + bez polskich znaków", lambda t: letters_only(remove_polish_chars(t.lower()))),
    ]
    print(f"Opinii: {len(texts)}\n")
    print("Krok normalizacji                              Rozmiar słownika")
    for name, tokenizer in steps:
        print(f"{name:<46} {vocabulary_size(texts, tokenizer):>10,}")

    counts = Counter(token for text in texts for token in letters_only(text.lower()))
    groups = defaultdict(list)
    for word in counts:
        groups[remove_polish_chars(word)].append(word)

    def show_groups(ascii_forms: list[str]) -> None:
        """Wypisuje, jakie zapisy (z liczbą wystąpień) połączyły się w daną formę bez polskich znaków."""
        for ascii_form in ascii_forms:
            forms = sorted(groups[ascii_form], key=counts.get, reverse=True)
            print(f"  {ascii_form:<10} ← " + ", ".join(f"{w} ({counts[w]})" for w in forms))

    print("\nUsunięcie polskich znaków łączy różne zapisy tego samego słowa:")
    show_groups(["sie", "podejscie", "pozniej", "dziekuje", "sniadanie"])

    print("\n...ale łączy też słowa, które znaczą coś innego:")
    show_groups(["zeby", "zle", "pan", "ja", "te"])


if __name__ == "__main__":
    main()
```

Wynik:

```text
Opinii: 5783

Krok normalizacji                              Rozmiar słownika
1. podział po spacjach (split)                     74,562
2. + małe litery (lower)                           66,557
3. + tylko litery (bez cyfr i interpunkcji)        65,415
4. + bez polskich znaków                           59,468

Usunięcie polskich znaków łączy różne zapisy tego samego słowa:
  sie        ← się (9700), sie (1327)
  podejscie  ← podejście (185), podejscie (22), podejśćie (1)
  pozniej    ← później (154), pozniej (21), pózniej (7), poźniej (5), póżniej (4)
  dziekuje   ← dziękuję (113), dziękuje (19), dziekuje (13), dziekuję (1)
  sniadanie  ← śniadanie (474), sniadanie (40)

...ale łączy też słowa, które znaczą coś innego:
  zeby       ← żeby (494), zeby (80), zęby (62)
  zle        ← źle (108), złe (59), zle (19), żle (2)
  pan        ← pan (738), pań (31)
  ja         ← ja (620), ją (142)
  te         ← te (460), tę (89)
```

Zamiana na małe litery i usunięcie interpunkcji to kroki prawie zawsze bezpieczne. Usuwanie polskich znaków to już kompromis. Opinie z internetu często są pisane bez ogonków (1327 razy „sie” obok 9700 razy „się”), więc połączenie zapisów pomaga. Jednocześnie „żeby” i „zęby”, „pan” i „pań” albo „ja” i „ją” stają się jednym słowem.

> **Do przemyślenia:** czy w opiniach o dentystach połączenie „żeby” i „zęby” może zaszkodzić? A w opiniach o hotelach?

## Krok 3. Usuń stop words, ale z głową

**Stop words** to bardzo częste słowa o małej treści: spójniki, przyimki, zaimki. spaCy ma gotową listę dla języka polskiego. Usunięcie stop words skraca tekst i sprawia, że najczęstsze słowa zaczynają mówić coś o treści.

`02-tokenizacja/step3_stopwords.py`
```python
"""Stop words: gotowa lista spaCy, jej wpływ na opinie i pułapka negacji."""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

# słowa z listy spaCy, które w analizie sentymentu niosą znaczenie
KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = STOP_WORDS - KEEP_FOR_SENTIMENT


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def remove_stop_words(tokens: list[str], stop_words: set[str]) -> list[str]:
    return [token for token in tokens if token not in stop_words]


def main() -> None:
    print(f"Lista stop words spaCy dla języka polskiego: {len(STOP_WORDS)} słów")
    print(f"Przykłady: {sorted(STOP_WORDS)[:25]}")
    print("\nCzy na liście są słowa ważne dla sentymentu?")
    for word in sorted(KEEP_FOR_SENTIMENT):
        print(f"  {word:<7} {'TAK' if word in STOP_WORDS else 'nie'}")

    reviews = pd.read_csv(TRAIN_PATH)
    all_tokens = [token for text in reviews["sentence"] for token in tokenize(text)]
    without_stop = remove_stop_words(all_tokens, STOP_WORDS)
    print(f"\nTokeny w opiniach: {len(all_tokens):,}, po usunięciu stop words: {len(without_stop):,} "
          f"({len(without_stop) / len(all_tokens) * 100:.0f}%)")

    for label, name in [("__label__meta_plus_m", "pozytywne"), ("__label__meta_minus_m", "negatywne")]:
        texts = reviews.loc[reviews["target"] == label, "sentence"]
        counts = Counter(t for text in texts for t in remove_stop_words(tokenize(text), STOP_WORDS))
        print(f"\nNajczęstsze słowa bez stop words, opinie {name}:")
        print("  " + ", ".join(word for word, _ in counts.most_common(15)))

    print("\nPułapka negacji:")
    for sentence in ["Lekarz był bardzo miły.", "Lekarz nie był miły.", "Nie polecam, nic nie pomógł."]:
        tokens = tokenize(sentence)
        print(f"  {sentence}")
        print(f"    lista spaCy:      {remove_stop_words(tokens, STOP_WORDS)}")
        print(f"    lista poprawiona: {remove_stop_words(tokens, CUSTOM_STOP_WORDS)}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Lista stop words spaCy dla języka polskiego: 381 słów
Przykłady: ['a', 'aby', 'ach', 'acz', 'aczkolwiek', 'aj', 'albo', 'ale', 'alez', 'ależ', 'ani', 'az', 'aż', 'bardziej', 'bardzo', 'beda', 'bede', 'bedzie', 'bez', 'bo', 'bowiem', 'by', 'byc', 'byl', 'byla']

Czy na liście są słowa ważne dla sentymentu?
  ale     TAK
  bardzo  TAK
  bez     TAK
  dobrze  TAK
  lecz    TAK
  nic     TAK
  nie     TAK
  nigdy   TAK

Tokeny w opiniach: 653,807, po usunięciu stop words: 394,228 (60%)

Najczęstsze słowa bez stop words, opinie pozytywne:
  m, polecam, hotel, śmy, doktor, hotelu, em, obsługa, dr, pokoje, miła, lekarz, doktora, jedzenie, pokój

Najczęstsze słowa bez stop words, opinie negatywne:
  m, śmy, hotelu, hotel, doktor, em, niestety, polecam, pokoju, brak, lekarza, pokój, obsługa, dr, lekarz

Pułapka negacji:
  Lekarz był bardzo miły.
    lista spaCy:      ['lekarz', 'miły']
    lista poprawiona: ['lekarz', 'bardzo', 'miły']
  Lekarz nie był miły.
    lista spaCy:      ['lekarz', 'miły']
    lista poprawiona: ['lekarz', 'nie', 'miły']
  Nie polecam, nic nie pomógł.
    lista spaCy:      ['polecam', 'pomógł']
    lista poprawiona: ['nie', 'polecam', 'nic', 'nie', 'pomógł']
```

Co widać w wyniku:

- Lista spaCy usuwa 40% tokenów. Najczęstsze słowa to teraz `polecam`, `hotel`, `doktor`, `obsługa`, czyli słowa o treści.
- **„polecam” jest wśród najczęstszych słów w opiniach negatywnych.** Lista spaCy zawiera „nie”, więc z „nie polecam” zostaje samo „polecam”.
- Na liście są też „bardzo”, „bez”, „nic”, „nigdy”, „dobrze”. Po ich usunięciu zdania „Lekarz był bardzo miły” i „Lekarz nie był miły” wyglądają tak samo: `['lekarz', 'miły']`.
- Wśród najczęstszych słów są `m`, `śmy`, `em`. To końcówki odcięte przez twórców zbioru („była m”, „byli śmy”). Nie ma ich na liście stop words, choć nie niosą treści. Do tego zbioru warto je do listy dopisać.

Dlatego listę stop words **dostosowujemy do zadania**. W skrypcie `CUSTOM_STOP_WORDS` to lista spaCy bez słów ważnych dla sentymentu. Operator `-` na zbiorach (`set`) usuwa elementy jednego zbioru z drugiego.

## Krok 4. Sprowadź słowa do formy podstawowej

Polskie słowo może mieć kilkanaście form. Są dwa sposoby, żeby je połączyć:

| | Stemming | Lematyzacja |
|---|---|---|
| Wynik | **rdzeń** (stem), np. `ojczy` | **lemat**, czyli forma słownikowa, np. `ojczyzna` |
| Jak działa | obcina końcówki według reguł | korzysta ze słownika i modelu, który rozpoznaje część mowy w zdaniu |
| Zalety | szybki, prosty | wynik to prawdziwe słowo; łączy formy nieregularne (`ludzie` → `człowiek`) |
| Wady | myli różne słowa o tym samym początku, nie łączy form nieregularnych | wolniejszy, potrzebuje modelu językowego, czasem się myli |

Dla angielskiego popularny jest stemmer Portera (w NLTK). Dla polskiego, z bogatą odmianą, stemming działa słabo i zwykle stosuje się lematyzację. W skrypcie zamiast prawdziwego stemmera użyjemy najprostszego obcinania do 5 liter, żeby zobaczyć ideę.

spaCy przy okazji lematyzacji rozpoznaje też **części mowy** (POS, part of speech: NOUN rzeczownik, VERB czasownik, ADJ przymiotnik, ADV przysłówek, PROPN nazwa własna...) oraz **nazwy własne** (NER, named entity recognition: osoby `persName`, miejsca `placeName`, daty, godziny).

`02-tokenizacja/step4_lemmatization.py`
```python
"""Stemming a lematyzacja, części mowy i nazwy własne w spaCy."""

import time
from pathlib import Path

import spacy

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOK_PATH = PROJECT_DIR / "data" / "wolnelektury" / "pan-tadeusz.txt"

# (zdanie, sprawdzane słowo) – lematyzator działa najlepiej na całych zdaniach, nie na pojedynczych słowach
EXAMPLES = [
    ("Wróciłem do Litwy.", "Litwy"),
    ("Mieszkam na Litwie.", "Litwie"),
    ("Tęsknię za Litwą.", "Litwą"),
    ("Myślę o ojczyźnie.", "ojczyźnie"),
    ("Bronili ojczyzny.", "ojczyzny"),
    ("Ja jestem zmęczony.", "jestem"),
    ("Oni będą jutro.", "będą"),
    ("My byliśmy tam.", "byliśmy"),
    ("To lepszy hotel.", "lepszy"),
    ("To najlepsza klinika.", "najlepsza"),
    ("Ci ludzie pomogli.", "ludzie"),
    ("Rozmawiam z ludźmi.", "ludźmi"),
]


def naive_stem(word: str, length: int = 5) -> str:
    """Najprostszy „stemmer”: obcina słowo do pierwszych liter."""
    return word.lower()[:length]


def main() -> None:
    nlp = spacy.load("pl_core_news_md")

    print("Zdanie                 Forma       Stem (5 liter)  Lemat (spaCy)")
    for sentence, word in EXAMPLES:
        token = next(t for t in nlp(sentence) if t.text == word)
        print(f"{sentence:<22} {word:<11} {naive_stem(word):<15} {token.lemma_}")

    sentence = "Wczoraj doktor Nowak z Wrocławia bardzo szybko przyjęła moją chorą córkę."
    doc = nlp(sentence)
    print(f"\nZdanie: {sentence}")
    print("Token        Lemat        Część mowy  Stop word")
    for token in doc:
        print(f"{token.text:<12} {token.lemma_:<12} {token.pos_:<11} {token.is_stop}")
    print("Nazwy własne (NER):", [(ent.text, ent.label_) for ent in doc.ents])

    print("\nGdzie lematyzator się myli:")
    for text in ["Studenci kupili książki.", "Kupiłem nowe buty.", "Pisz do mnie."]:
        print(f"  {text:<26} → {' '.join(t.lemma_ for t in nlp(text))}")

    print(f"\nLematyzacja całego utworu: {BOOK_PATH.name}")
    paragraphs = BOOK_PATH.read_text(encoding="utf-8").split("\n\n")
    start = time.perf_counter()
    forms, lemmas = set(), set()
    # parser i NER nie są potrzebne do lematów, wyłączenie ich przyspiesza przetwarzanie
    for doc in nlp.pipe(paragraphs, disable=["parser", "ner"]):
        for token in doc:
            if token.is_alpha:
                forms.add(token.text.lower())
                lemmas.add(token.lemma_.lower())
    print(f"  czas: {time.perf_counter() - start:.1f} s")
    print(f"  różne formy słów: {len(forms):,}")
    print(f"  różne lematy:     {len(lemmas):,} ({len(lemmas) / len(forms) * 100:.0f}% słownika form)")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Zdanie                 Forma       Stem (5 liter)  Lemat (spaCy)
Wróciłem do Litwy.     Litwy       litwy           Litwa
Mieszkam na Litwie.    Litwie      litwi           Litwa
Tęsknię za Litwą.      Litwą       litwą           Litwa
Myślę o ojczyźnie.     ojczyźnie   ojczy           ojczyzna
Bronili ojczyzny.      ojczyzny    ojczy           ojczyzna
Ja jestem zmęczony.    jestem      jeste           być
Oni będą jutro.        będą        będą            być
My byliśmy tam.        byliśmy     byliś           być być
To lepszy hotel.       lepszy      lepsz           dobry
To najlepsza klinika.  najlepsza   najle           najlepsza
Ci ludzie pomogli.     ludzie      ludzi           człowiek
Rozmawiam z ludźmi.    ludźmi      ludźm           człowiek

Zdanie: Wczoraj doktor Nowak z Wrocławia bardzo szybko przyjęła moją chorą córkę.
Token        Lemat        Część mowy  Stop word
Wczoraj      wczoraj      ADV         False
doktor       doktor       NOUN        False
Nowak        Nowak        PROPN       False
z            z            ADP         True
Wrocławia    Wrocław      PROPN       False
bardzo       bardzo       ADV         True
szybko       szybko       ADV         False
przyjęła     przyjąć      VERB        False
moją         mój          DET         False
chorą        chory        ADJ         False
córkę        córka        NOUN        False
.            .            PUNCT       False
Nazwy własne (NER): [('Nowak', 'persName'), ('Wrocławia', 'placeName')]

Gdzie lematyzator się myli:
  Studenci kupili książki.   → Studenci kupić książka .
  Kupiłem nowe buty.         → Kupiłem nowy but .
  Pisz do mnie.              → Pisz do ja .

Lematyzacja całego utworu: pan-tadeusz.txt
  czas: 8.6 s
  różne formy słów: 18,765
  różne lematy:     13,155 (70% słownika form)
```

Co widać w wyniku:

- Obcinanie do 5 liter łączy `ojczyzna` i `ojczyźnie` (`ojczy`), ale nie łączy form „Litwy”, „Litwie”, „Litwą”, bo różnią się już na piątej literze. Lematyzator łączy je poprawnie.
- Lematyzator łączy formy nieregularne: `jestem`, `będą` → `być`; `ludzie`, `ludźmi` → `człowiek`; `lepszy` → `dobry`. Nie zrobi tego żaden stemmer. Za to `najlepsza` zostaje bez zmian, więc model nie jest konsekwentny.
- **`byliśmy` → `być być`.** Polska gramatyka traktuje końcówkę „-śmy” jako osobną cząstkę, która jest formą czasownika „być” (tzw. aglutynant). spaCy rozpoznaje w słowie dwie części, „byli” i „śmy”, i zwraca lemat dla każdej z nich. Ten sam podział zastosowali twórcy zbioru PolEmo, pisząc „była m”.
- Lematyzator myli się na słowach na początku zdania pisanych wielką literą („Studenci”, „Kupiłem”, „Pisz” zostają bez zmian). Pojedyncze słowa bez kontekstu lematyzuje gorzej niż całe zdania, dlatego w skrypcie podajemy krótkie zdania.
- W całym „Panu Tadeuszu” lematyzacja zmniejsza słownik z 18 765 form do 13 155 lematów, czyli o 30%.

> **Wskazówka:** `nlp.pipe(teksty, disable=["parser", "ner"])` przetwarza wiele tekstów naraz i wyłącza niepotrzebne elementy modelu. To kilka razy szybsze niż wywoływanie `nlp(tekst)` w pętli.

## Krok 5. Zbuduj n-gramy

Pojedyncze słowa gubią kolejność. **N-gram** to ciąg n kolejnych tokenów: unigramy (n = 1) to pojedyncze słowa, bigramy (n = 2) to pary, trigramy (n = 3) to trójki. N-gramy zachowują fragment kontekstu, np. negację.

Funkcja `ngrams` łączy tokeny od pozycji `i` do `i + n` w jeden napis. Funkcja `is_informative` odrzuca n-gramy złożone tylko ze stop words, ale zostawia te z „nie”.

`02-tokenizacja/step5_ngrams.py`
```python
"""N-gramy: pary i trójki kolejnych słów zachowują część kontekstu, np. negację."""

import re
from collections import Counter
from pathlib import Path

import pandas as pd
from spacy.lang.pl.stop_words import STOP_WORDS

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def ngrams(tokens: list[str], n: int) -> list[str]:
    """Zwraca n-gramy jako napisy, np. dla n=2: ['lekarz nie', 'nie był', ...]."""
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def is_informative(ngram: str) -> bool:
    """N-gram jest ciekawy, jeśli nie składa się wyłącznie ze stop words (wyjątek: „nie”)."""
    return any(word not in STOP_WORDS or word == "nie" for word in ngram.split())


def main() -> None:
    tokens = tokenize("Lekarz nie był miły i nie polecam.")
    for n in [1, 2, 3]:
        print(f"{n}-gramy: {ngrams(tokens, n)}")

    reviews = pd.read_csv(TRAIN_PATH)
    all_bigrams = Counter(bg for text in reviews["sentence"] for bg in ngrams(tokenize(text), 2))
    print(f"\nRóżnych bigramów w opiniach: {len(all_bigrams):,}")
    print("Najczęstsze bigramy (bez filtrowania):")
    print("  " + ", ".join(bg for bg, _ in all_bigrams.most_common(12)))

    bigrams_by_class = {}
    for label, name in [("__label__meta_plus_m", "pozytywne"), ("__label__meta_minus_m", "negatywne")]:
        texts = reviews.loc[reviews["target"] == label, "sentence"]
        bigrams_by_class[name] = Counter(bg for text in texts for bg in ngrams(tokenize(text), 2))

    for name, counts in bigrams_by_class.items():
        informative = Counter({bg: c for bg, c in counts.items() if is_informative(bg)})
        print(f"\nNajczęstsze bigramy z treścią, opinie {name}:")
        print("  " + ", ".join(f"{bg} ({c})" for bg, c in informative.most_common(15)))

    negative = bigrams_by_class["negatywne"]
    with_negation = Counter({bg: c for bg, c in negative.items() if bg.startswith("nie ")})
    print("\nBigramy z „nie”, opinie negatywne:")
    print("  " + ", ".join(f"{bg} ({c})" for bg, c in with_negation.most_common(15)))

    print("\nTo samo słowo „polecam” w różnych bigramach:")
    for bg in ["serdecznie polecam", "zdecydowanie polecam", "nie polecam"]:
        print(f"  {bg:<22} pozytywne: {bigrams_by_class['pozytywne'][bg]:>4}   "
              f"negatywne: {bigrams_by_class['negatywne'][bg]:>4}")

if __name__ == "__main__":
    main()
```

Wynik:

```text
1-gramy: ['lekarz', 'nie', 'był', 'miły', 'i', 'nie', 'polecam']
2-gramy: ['lekarz nie', 'nie był', 'był miły', 'miły i', 'i nie', 'nie polecam']
3-gramy: ['lekarz nie był', 'nie był miły', 'był miły i', 'miły i nie', 'i nie polecam']

Różnych bigramów w opiniach: 373,962
Najczęstsze bigramy (bez filtrowania):
  pani doktor, nie ma, w tym, nie polecam, w hotelu, w pokoju, m się, się na, i nie, nie jest, się że, była m

Najczęstsze bigramy z treścią, opinie pozytywne:
  pani doktor (306), m się (190), była m (187), w hotelu (181), pana doktora (136), i nie (136), bardzo dobre (126), na pewno (124), dla dzieci (123), nie ma (122), by m (121), bardzo miła (119), pan doktor (117), miała m (115), w pokoju (109)

Najczęstsze bigramy z treścią, opinie negatywne:
  nie polecam (638), pani doktor (549), nie ma (462), m się (370), w pokoju (348), i nie (302), w hotelu (279), była m (276), że nie (256), nie było (254), miała m (253), nie jest (251), to nie (250), by m (233), się nie (189)

Bigramy z „nie”, opinie negatywne:
  nie polecam (638), nie ma (462), nie było (254), nie jest (251), nie wiem (167), nie można (111), nie była (82), nie do (81), nie mam (79), nie mogę (75), nie miała (65), nie jestem (63), nie był (63), nie działa (55), nie są (52)

To samo słowo „polecam” w różnych bigramach:
  serdecznie polecam     pozytywne:   35   negatywne:    0
  zdecydowanie polecam   pozytywne:   31   negatywne:    1
  nie polecam            pozytywne:    7   negatywne:  638
```

Bigram `nie polecam` wystąpił 638 razy w opiniach negatywnych i tylko 7 razy w pozytywnych. Sam unigram `polecam` jest częsty w obu klasach, więc niewiele mówi. Bigramy `serdecznie polecam` i `zdecydowanie polecam` są za to wyraźnie pozytywne.

Ceną jest rozmiar słownika: w opiniach jest ok. 65 tysięcy różnych słów, ale 374 tysiące różnych bigramów, a większość z nich występuje raz. W module 03 zobaczysz, jak `CountVectorizer` buduje n-gramy automatycznie (parametr `ngram_range`) i jak ogranicza ich liczbę.

## Krok 6. Zobacz, jak tekst dzielą duże modele językowe

Duże modele językowe (LLM, np. GPT) nie używają słownika słów ani lematów. Używają **tokenizacji podwyrazowej** (subword tokenization), najczęściej algorytmem **BPE** (Byte Pair Encoding):

1. Zaczynamy od pojedynczych znaków (a dokładniej bajtów).
2. W ogromnym korpusie znajdujemy najczęstszą parę sąsiednich tokenów i łączymy ją w nowy token (np. `p` + `o` → `po`).
3. Powtarzamy, aż słownik osiągnie zadany rozmiar (np. 200 tysięcy tokenów).

Częste słowa stają się jednym tokenem, rzadkie dzielą się na kawałki. Dzięki temu model nie ma słów „spoza słownika”: każde słowo da się złożyć z kawałków. Biblioteka `tiktoken` zawiera tokenizator modeli z rodziny GPT-4o (`o200k_base`).

`02-tokenizacja/step6_subword_tokens.py`
```python
"""Tokenizacja podwyrazowa (BPE): jak tekst dzielą duże modele językowe."""

import re
from pathlib import Path

import pandas as pd
import tiktoken

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_DIR / "data" / "polemo2" / "train.csv"

PARALLEL = [
    ("Lekarz był bardzo miły i pomocny.", "The doctor was very kind and helpful."),
    ("Nie polecam tego hotelu, pokój był brudny.", "I do not recommend this hotel, the room was dirty."),
    ("Najprzystojniejszymi mieszkańcami Wrocławia są krasnale.", "The most handsome residents of Wrocław are gnomes."),
]


def show_tokens(encoding: tiktoken.Encoding, text: str) -> None:
    pieces = [encoding.decode([token_id]) for token_id in encoding.encode(text)]
    words = len(text.split())
    print(f"  {len(pieces):>2} tokenów / {words} słów: " + "|".join(pieces))


def main() -> None:
    encoding = tiktoken.get_encoding("o200k_base")  # tokenizator modeli z rodziny GPT-4o
    print(f"Tokenizator: {encoding.name}, rozmiar słownika: {encoding.n_vocab:,} tokenów\n")

    print("Identyfikatory tokenów dla słowa „lekarz”:", encoding.encode("lekarz"))

    for polish, english in PARALLEL:
        print(f"\nPL: {polish}")
        show_tokens(encoding, polish)
        print(f"EN: {english}")
        show_tokens(encoding, english)

    print("\nRzadkie słowa dzielą się na kawałki, częste zostają w całości:")
    for word in ["dom", "szpital", "niepodległościowymi", "pielęgniarka", "przychodnia", "konstantynopolitańczykiem"]:
        pieces = [encoding.decode([t]) for t in encoding.encode(word)]
        print(f"  {word:<26} → {'|'.join(pieces)}")

    sample = pd.read_csv(TRAIN_PATH)["sentence"].head(500)
    words = sum(len(re.findall(r"\w+", text)) for text in sample)
    tokens = sum(len(encoding.encode(text)) for text in sample)
    print(f"\n500 opinii PolEmo: {words:,} słów → {tokens:,} tokenów BPE "
          f"({tokens / words:.2f} tokenu na słowo)")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Tokenizator: o200k_base, rozmiar słownika: 200,019 tokenów

Identyfikatory tokenów dla słowa „lekarz”: [282, 10428, 89]

PL: Lekarz był bardzo miły i pomocny.
  10 tokenów / 6 słów: Lek|arz| był| bardzo| mi|ły| i| pomoc|ny|.
EN: The doctor was very kind and helpful.
   8 tokenów / 7 słów: The| doctor| was| very| kind| and| helpful|.

PL: Nie polecam tego hotelu, pokój był brudny.
  14 tokenów / 7 słów: Nie| pole|cam| tego| hotel|u|,| pok|ój| był| br|ud|ny|.
EN: I do not recommend this hotel, the room was dirty.
  12 tokenów / 10 słów: I| do| not| recommend| this| hotel|,| the| room| was| dirty|.

PL: Najprzystojniejszymi mieszkańcami Wrocławia są krasnale.
  18 tokenów / 5 słów: Naj|pr|zyst|oj|niejs|zym|i| mieszkań|c|ami| W|roc|ław|ia| są| kras|nale|.
EN: The most handsome residents of Wrocław are gnomes.
  13 tokenów / 8 słów: The| most| handsome| residents| of| W|roc|ław| are| g|nom|es|.

Rzadkie słowa dzielą się na kawałki, częste zostają w całości:
  dom                        → dom
  szpital                    → sz|pital
  niepodległościowymi        → nie|pod|leg|łości|ow|ymi
  pielęgniarka               → piel|ęg|ni|arka
  przychodnia                → pr|zych|od|nia
  konstantynopolitańczykiem  → kon|stant|yn|opol|ita|ńczy|kiem

500 opinii PolEmo: 55,900 słów → 117,143 tokenów BPE (2.10 tokenu na słowo)
```

Wnioski:

- Tokenizator nauczył się głównie na tekstach angielskich, więc angielskie słowa są zwykle jednym tokenem, a polskie dzielą się na 2–3 kawałki (`Lek|arz`, `pole|cam`).
- Ten sam sens po polsku zajmuje więcej tokenów niż po angielsku. Dostawcy LLM liczą opłaty i limity kontekstu w tokenach, więc przetwarzanie polskiego tekstu jest droższe.
- Kawałki nie są lematami ani rdzeniami: `pole|cam` nie ma nic wspólnego z polem. Model uczy się znaczenia kawałków dopiero z kontekstu, w którym występują.

---

# Część B. Aplikacja Flask: analizator tekstu

Teraz zbudujemy prostą aplikację webową, w której można wkleić dowolny tekst i zobaczyć wyniki przetwarzania. Formularz wysyła tekst metodą GET, więc wynik ma własny adres i można go zapisać w zakładkach albo wysłać komuś.

Struktura folderów:

```text
02-tokenizacja/flask/
├── krok1-tokeny/
│   ├── app.py
│   └── templates/index.html
└── krok2-spacy/
    ├── app.py
    └── templates/index.html
```

## Krok 7. Analizator tokenów i statystyk

Pierwsza wersja używa tokenizacji z modułu 01 i pokazuje statystyki, tokeny i najczęstsze słowa. Jeśli pole tekstowe jest puste (np. przy pierwszym wejściu), aplikacja pokazuje przykładowy tekst.

`02-tokenizacja/flask/krok1-tokeny/app.py`
```python
"""Analizator tekstu, krok 1: tokeny, statystyki i najczęstsze słowa."""

import re
from collections import Counter

from flask import Flask, render_template, request

app = Flask(__name__)

EXAMPLE_TEXT = ("Pani doktor była bardzo miła i cierpliwa. Wizyta trwała pół godziny, "
                "a pani doktor wszystko dokładnie wyjaśniła. Polecam!")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.lower())


def analyze(text: str) -> dict:
    tokens = tokenize(text)
    types = set(tokens)
    return {
        "characters": len(text),
        "tokens": tokens,
        "token_count": len(tokens),
        "type_count": len(types),
        "ttr": len(types) / len(tokens) if tokens else 0,
        "top_words": Counter(tokens).most_common(10),
    }


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    result = analyze(text) if text.strip() else None
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)
```

`02-tokenizacja/flask/krok1-tokeny/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Analizator tekstu</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        textarea { width: 100%; height: 100px; font-size: 16px; }
        .token { display: inline-block; background: #e3eefc; border-radius: 4px; padding: 2px 6px; margin: 2px; }
        table { border-collapse: collapse; }
        td, th { border: 1px solid #ccc; padding: 4px 10px; text-align: left; }
    </style>
</head>
<body>
    <h1>Analizator tekstu</h1>

    <form method="get">
        <textarea name="text">{{ text }}</textarea>
        <p><button type="submit">Analizuj</button></p>
    </form>

    {% if result %}
        <h2>Statystyki</h2>
        <table>
            <tr><th>Znaki</th><td>{{ result.characters }}</td></tr>
            <tr><th>Tokeny</th><td>{{ result.token_count }}</td></tr>
            <tr><th>Typy (różne słowa)</th><td>{{ result.type_count }}</td></tr>
            <tr><th>TTR</th><td>{{ "%.2f" | format(result.ttr) }}</td></tr>
        </table>

        <h2>Tokeny</h2>
        <p>
            {% for token in result.tokens %}
                <span class="token">{{ token }}</span>
            {% endfor %}
        </p>

        <h2>Najczęstsze słowa</h2>
        <table>
            <tr><th>Słowo</th><th>Liczba</th></tr>
            {% for word, count in result.top_words %}
                <tr><td>{{ word }}</td><td>{{ count }}</td></tr>
            {% endfor %}
        </table>
    {% endif %}
</body>
</html>
```

Uruchom `app.py` (prawy przycisk → **Run**) i otwórz w przeglądarce adres <http://127.0.0.1:5000>.

![Analizator tekstu, krok 1](img/02-tokenizacja/07-flask-krok1.png)

> **Sprawdź:** zmień tekst w polu i kliknij **Analizuj**. W pasku adresu przeglądarki pojawi się Twój tekst jako parametr `?text=...`.

Zatrzymaj aplikację przyciskiem **Stop** (czerwony kwadrat) w PyCharmie, zanim uruchomisz krok 2. Obie wersje używają tego samego portu 5000.

## Krok 8. Lematy, części mowy i nazwy własne

Druga wersja korzysta ze spaCy. Model wczytujemy **raz, przy starcie aplikacji** (poza funkcją widoku): wczytanie trwa kilka sekund i nie może się powtarzać przy każdym kliknięciu. Dwa pola wyboru (checkbox) pozwalają liczyć najczęstsze słowa jako lematy i pominąć stop words. Lista stop words to lista dostosowana do sentymentu z kroku 3.

`02-tokenizacja/flask/krok2-spacy/app.py`
```python
"""Analizator tekstu, krok 2: lematy, części mowy, stop words i nazwy własne ze spaCy."""

from collections import Counter

import spacy
from flask import Flask, render_template, request
from spacy.lang.pl.stop_words import STOP_WORDS

app = Flask(__name__)
nlp = spacy.load("pl_core_news_md")  # wczytujemy model raz, przy starcie aplikacji

KEEP_FOR_SENTIMENT = {"nie", "bardzo", "bez", "nic", "nigdy", "dobrze", "lecz", "ale"}
CUSTOM_STOP_WORDS = STOP_WORDS - KEEP_FOR_SENTIMENT

EXAMPLE_TEXT = ("Pani doktor Nowak z Wrocławia była bardzo miła i cierpliwa. Wizyta trwała pół godziny, "
                "a lekarka wszystko dokładnie wyjaśniła. Byłam już u wielu lekarzy, ale takiej "
                "lekarki nie spotkałam. Polecam!")


def analyze(text: str, use_lemmas: bool, remove_stop_words: bool) -> dict:
    doc = nlp(text)
    rows = []
    words = []
    for token in doc:
        is_stop = token.text.lower() in CUSTOM_STOP_WORDS
        rows.append({
            "text": token.text,
            "lemma": token.lemma_,
            "pos": token.pos_,
            "is_stop": is_stop,
            "entity": token.ent_type_,
        })
        if not token.is_alpha or (remove_stop_words and is_stop):
            continue
        words.append(token.lemma_.lower() if use_lemmas else token.text.lower())

    return {
        "rows": rows,
        "word_count": len(words),
        "type_count": len(set(words)),
        "top_words": Counter(words).most_common(10),
        "entities": [(ent.text, ent.label_) for ent in doc.ents],
        "sentences": [sentence.text for sentence in doc.sents],
    }


@app.route("/")
def index():
    text = request.args.get("text", EXAMPLE_TEXT)
    use_lemmas = request.args.get("lemmas") == "on"
    remove_stop_words = request.args.get("stop") == "on"
    result = analyze(text, use_lemmas, remove_stop_words) if text.strip() else None
    return render_template("index.html", text=text, result=result,
                           use_lemmas=use_lemmas, remove_stop_words=remove_stop_words)


if __name__ == "__main__":
    app.run(debug=True)
```

`02-tokenizacja/flask/krok2-spacy/templates/index.html`
```html
<!DOCTYPE html>
<html lang="pl">
<head>
    <meta charset="UTF-8">
    <title>Analizator tekstu (spaCy)</title>
    <style>
        body { font-family: sans-serif; max-width: 900px; margin: 20px auto; }
        textarea { width: 100%; height: 100px; font-size: 16px; }
        table { border-collapse: collapse; }
        td, th { border: 1px solid #ccc; padding: 3px 10px; text-align: left; }
        .stop { color: #999; }
        .entity { background: #fff3b0; }
        .columns { display: flex; gap: 40px; align-items: flex-start; }
    </style>
</head>
<body>
    <h1>Analizator tekstu (spaCy)</h1>

    <form method="get">
        <textarea name="text">{{ text }}</textarea>
        <p>
            <label><input type="checkbox" name="lemmas" {% if use_lemmas %}checked{% endif %}> licz lematy zamiast form</label>
            <label><input type="checkbox" name="stop" {% if remove_stop_words %}checked{% endif %}> pomiń stop words</label>
            <button type="submit">Analizuj</button>
        </p>
    </form>

    {% if result %}
        <h2>Zdania ({{ result.sentences | length }})</h2>
        <ol>
            {% for sentence in result.sentences %}
                <li>{{ sentence }}</li>
            {% endfor %}
        </ol>

        <h2>Nazwy własne</h2>
        <p>
            {% for text, label in result.entities %}
                <span class="entity">{{ text }}</span> ({{ label }}){% if not loop.last %}, {% endif %}
            {% else %}
                brak
            {% endfor %}
        </p>

        <div class="columns">
            <div>
                <h2>Tokeny</h2>
                <table>
                    <tr><th>Token</th><th>Lemat</th><th>Część mowy</th><th>Nazwa własna</th></tr>
                    {% for row in result.rows %}
                        <tr class="{% if row.is_stop %}stop{% endif %} {% if row.entity %}entity{% endif %}">
                            <td>{{ row.text }}</td><td>{{ row.lemma }}</td><td>{{ row.pos }}</td><td>{{ row.entity }}</td>
                        </tr>
                    {% endfor %}
                </table>
                <p class="stop">Szarym kolorem oznaczono stop words.</p>
            </div>
            <div>
                <h2>Najczęstsze słowa</h2>
                <p>Słów: {{ result.word_count }}, różnych: {{ result.type_count }}</p>
                <table>
                    <tr><th>{% if use_lemmas %}Lemat{% else %}Słowo{% endif %}</th><th>Liczba</th></tr>
                    {% for word, count in result.top_words %}
                        <tr><td>{{ word }}</td><td>{{ count }}</td></tr>
                    {% endfor %}
                </table>
            </div>
        </div>
    {% endif %}
</body>
</html>
```

Uruchom `app.py` z folderu `krok2-spacy` i otwórz <http://127.0.0.1:5000>. Zaznacz oba pola i kliknij **Analizuj**:

![Analizator tekstu, krok 2: lematy bez stop words](img/02-tokenizacja/09-flask-krok2-lematy.png)

Przy zaznaczonych lematach `lekarka` i `lekarki` liczą się razem (2 wystąpienia), a `lekarzy` liczy się jako `lekarz`. W tabeli tokenów widać też dwa lematy dla „Byłam” (`być być`) i „spotkałam” (`spotkać być`), czyli ten sam efekt co przy „byliśmy” w kroku 4.

> **Sprawdź:** odznacz pole „licz lematy” i porównaj liczbę różnych słów. Wklej fragment opinii z `data/polemo2/train.csv` i sprawdź, jak spaCy radzi sobie z tokenami `m` i `śmy`.

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `OSError: [E050] Can't find model 'pl_core_news_md'` | model spaCy nie jest zainstalowany w tym środowisku | `pip install -r requirements.txt` w terminalu PyCharma ([moduł 00](00-przygotowanie.md)) |
| `LookupError: Resource punkt_tab not found` | brak danych NLTK | uruchom ponownie `00-przygotowanie/download_data.py` |
| `ModuleNotFoundError: No module named 'tiktoken'` | `requirements.txt` z wcześniejszej wersji materiałów | `pip install -r requirements.txt` z aktualnym plikiem |
| `tiktoken` zgłasza błąd połączenia | przy pierwszym użyciu tokenizator pobiera słownik z internetu | połącz się z siecią i uruchom `download_data.py` (krok 4 skryptu) |
| `OSError: [Errno 98]` / `Address already in use` / port 5000 zajęty | działa już inna aplikacja Flask (np. krok 1) | zatrzymaj poprzednią aplikację w PyCharmie (**Stop**) |
| `jinja2.exceptions.TemplateNotFound: index.html` | brak folderu `templates` obok `app.py` albo zła nazwa | sprawdź strukturę folderów z części B |
| Aplikacja krok 2 długo się uruchamia | wczytywanie modelu spaCy | poczekaj, aż w konsoli pojawi się `Running on http://127.0.0.1:5000` |
| Strona się nie zmienia po edycji `app.py` | przeglądarka pokazuje starą wersję albo aplikacja nie przeładowała się | w trybie `debug=True` Flask przeładowuje się sam po zapisaniu pliku; odśwież stronę (`F5`) |

## Zadania

1. **Tokenizator do opinii.** Napisz wyrażenie regularne, które zachowa jako całość słowa z łącznikiem (`biało-czerwony`), liczby z przecinkiem (`4,5`) i emotikony `:)` `:(`, a resztę podzieli na słowa. Sprawdź je na zdaniu z kroku 1 i na pięciu opiniach z PolEmo.
2. **Stop words dla PolEmo.** Rozbuduj `CUSTOM_STOP_WORDS` w `step3_stopwords.py` o końcówki odcięte w zbiorze (`m`, `śmy`, `em`...) oraz o słowa, które Twoim zdaniem nic nie wnoszą do opinii o lekarzach i hotelach. Ile tokenów zostaje teraz? Jak zmieniły się najczęstsze słowa w obu klasach?
3. **Lematy w opiniach.** Przerób `step5_ngrams.py` tak, żeby bigramy były budowane z lematów spaCy zamiast z form słów (użyj `nlp.pipe` z kroku 4). Czy bigramy z „nie” w opiniach negatywnych są teraz bardziej czytelne? O ile zmniejszyła się liczba różnych bigramów?
4. **Analizator: n-gramy.** Dodaj do aplikacji z kroku 8 tabelę 10 najczęstszych bigramów (słowa bez stop words, z uwzględnieniem pola „licz lematy”). Funkcję `ngrams` skopiuj z kroku 5.

## Pytania kontrolne

1. Dlaczego `str.split()` to zwykle za mało do tokenizacji? Podaj dwa przykłady problemów.
2. Kiedy usunięcie polskich znaków pomaga, a kiedy szkodzi? Podaj przykład z opinii PolEmo.
3. Dlaczego gotowa lista stop words może zaszkodzić analizie sentymentu?
4. Czym różni się lemat od rdzenia (stemu)? Dlaczego dla języka polskiego częściej stosuje się lematyzację?
5. Dlaczego ten sam tekst po polsku zajmuje w LLM więcej tokenów niż po angielsku i jakie ma to skutki?

## Zadania dodatkowe

1. **Własny BPE.** Zaimplementuj w czystym Pythonie kilka kroków algorytmu BPE na małym korpusie (np. 20 słów z opinii): zacznij od liter, policz najczęstszą parę sąsiednich tokenów, połącz ją i powtórz 10 razy. Wypisz słownik po każdym kroku.
2. **NER w literaturze.** Policz nazwy własne (`doc.ents`) w „Panu Tadeuszu” w podziale na typy (`persName`, `placeName`...). Którzy bohaterowie i które miejsca pojawiają się najczęściej? Czy spaCy myli się przy nazwiskach w poezji?
3. **Koszt tokenów.** Oblicz, ile tokenów `o200k_base` zajmuje cały zbiór treningowy PolEmo. Sprawdź aktualny cennik wybranego dostawcy LLM i oszacuj, ile kosztowałoby przesłanie wszystkich opinii do modelu (np. do analizy sentymentu przez LLM).
