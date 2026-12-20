# 08. Mini-projekt końcowy

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** samodzielnie, dla siebie, przejść całą ścieżkę projektu NLP: od danych, przez porównanie metod i analizę błędów, do prostej aplikacji Flask.
**Czas:** ~20 min omówienia na zajęciach, dalej praca własna. **Wymagania:** moduły 01–07.

**Efekty uczenia się.** Po ukończeniu projektu:
- dobierasz zbiór danych do problemu i sprawdzasz jego licencję,
- planujesz eksperyment z punktem odniesienia i poprawnym podziałem na zbiory,
- porównujesz co najmniej dwie reprezentacje tekstu i uzasadniasz wybór najlepszej,
- analizujesz błędy modelu i rozpoznajesz skróty myślowe w danych,
- udostępniasz model w aplikacji Flask,
- zapisujesz wyniki, ograniczenia i wnioski tak, żeby wrócić do nich później.

Kod modułu jest w folderze [`code/08-projekt/`](code/08-projekt/).

---

## Krok 1. Wybierz temat

Wybierz jeden temat. Każdy da się zrobić metodami z zajęć, na zwykłym laptopie.

| Temat | Dane | Zadanie | Na co uważać |
|---|---|---|---|
| **A. Kto to napisał?** | akapity 18 utworów z Wolnych Lektur (masz je już w `data/wolnelektury`) | rozpoznać autora po akapicie | klasy niezrównoważone (Sienkiewicz to 62% akapitów); model uczy się imion bohaterów zamiast stylu |
| **B. Sentyment w innej dziedzinie** | PolEmo 2.0-OUT: opinie o produktach i wykładach na uczelni (krok 2) | sprawdzić, jak model z modułu 05 radzi sobie z nową dziedziną i jak to poprawić | zbiór OUT ma tylko część walidacyjną i testową; prawie nie ma klasy „neutralna” |
| **C. Czy to streszczenia tego samego tekstu?** | PSC (Polish Summaries Corpus): pary streszczeń artykułów prasowych (krok 2) | rozpoznać, czy dwa streszczenia dotyczą tego samego artykułu | to zadanie na **podobieństwo** dwóch tekstów: zacznij od cosinusa TF-IDF i progu, potem cechy dla klasyfikatora |
| **D. Własny temat** | dowolny polski (lub angielski) zbiór tekstów | dowolne zadanie z zajęć: klasyfikacja, wyszukiwanie, słowa kluczowe, podobieństwo | zbiór musi mieć **jasną licencję** pozwalającą na użycie w nauce; nie używaj danych osobowych |

## Krok 2. Pobierz dane do tematów B i C

Oba zbiory pochodzą z polskiego benchmarku [KLEJ](https://klejbenchmark.com/) i są udostępnione na Hugging Face:

- [PolEmo 2.0-OUT](https://huggingface.co/datasets/allegro/klej-polemo2-out): licencja CC BY-SA 4.0, ten sam format co PolEmo-IN (`sentence`, `target`),
- [PSC](https://huggingface.co/datasets/allegro/klej-psc): licencja CC BY-SA 3.0, kolumny `extract_text` (streszczenie wybranymi zdaniami artykułu), `summary_text` (streszczenie napisane przez człowieka) i `label` (1: ten sam artykuł, 0: inny).

`08-projekt/download_project_data.py`
```python
"""Pobiera dodatkowe zbiory danych do mini-projektu (z benchmarku KLEJ na Hugging Face).

- PolEmo 2.0-OUT: opinie z innych dziedzin (produkty, wykłady na uczelni), licencja CC BY-SA 4.0,
- PSC (Polish Summaries Corpus): pary streszczeń artykułów prasowych, licencja CC BY-SA 3.0.
"""

import io
from pathlib import Path

import pandas as pd
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
TIMEOUT = 60

DATASETS = {
    # folder: (adres z {split}, lista podziałów)
    "polemo2_out": ("https://huggingface.co/datasets/allegro/klej-polemo2-out/resolve/main/{split}.csv", ["valid", "test"]),
    "psc": ("https://huggingface.co/datasets/allegro/klej-psc/resolve/main/{split}.csv", ["train", "test"]),
}


def main() -> None:
    for folder, (url, splits) in DATASETS.items():
        target_dir = DATA_DIR / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        for split in splits:
            target = target_dir / f"{split}.csv"
            if target.exists():
                print(f"[jest] {target.relative_to(PROJECT_DIR)}")
                continue
            response = requests.get(url.format(split=split), timeout=TIMEOUT)
            response.raise_for_status()
            data = pd.read_csv(io.StringIO(response.text))
            data.to_csv(target, index=False)
            print(f"[pobrano] {target.relative_to(PROJECT_DIR)}: {len(data)} wierszy, kolumny {list(data.columns)}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
[pobrano] data\polemo2_out\valid.csv: 494 wierszy, kolumny ['sentence', 'target']
[pobrano] data\polemo2_out\test.csv: 494 wierszy, kolumny ['sentence', 'target']
[pobrano] data\psc\train.csv: 4302 wierszy, kolumny ['extract_text', 'summary_text', 'label']
[pobrano] data\psc\test.csv: 1078 wierszy, kolumny ['extract_text', 'summary_text', 'label']
```

Dla porównania: model TF-IDF z modułu 05 ma na opiniach pozytywnych i negatywnych z PolEmo-OUT (test) trafność **0,825**, a na PolEmo-IN 0,928. To punkt startowy tematu B.

## Krok 3. Uruchom szablon projektu

Szablon `starter_classifier.py` ma wszystkie kroki z modułu 05: wczytanie danych, podział na zbiory, punkt odniesienia, TF-IDF z regresją logistyczną, raport klasyfikacji i najważniejsze słowa każdej klasy. Jako przykład rozpoznaje autora (temat A). We własnym projekcie zmieniasz funkcję `load_data()`, która musi zwrócić tabelę z kolumnami `text` i `label`.

`08-projekt/starter_classifier.py`
```python
"""Szablon projektu klasyfikacji tekstu: dane → punkt odniesienia → TF-IDF + regresja logistyczna → analiza.

Przykład: rozpoznawanie autora po akapicie utworu z Wolnych Lektur.
Żeby użyć szablonu we własnym projekcie, zmień tylko funkcję load_data(): ma zwrócić DataFrame
z kolumnami „text” i „label”.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent.parent
BOOKS_DIR = PROJECT_DIR / "data" / "wolnelektury"
TOKEN_PATTERN = r"(?u)\b[^\W\d_]+\b"
MIN_WORDS = 40  # krótsze akapity (dialogi, tytuły) pomijamy


def load_data() -> pd.DataFrame:
    """Akapity utworów (oddzielone pustą linią) z autorem jako etykietą."""
    sources = pd.read_csv(BOOKS_DIR / "sources.csv")
    rows = []
    for _, source in sources.iterrows():
        text = (BOOKS_DIR / source["file"]).read_text(encoding="utf-8")
        for paragraph in re.split(r"\n\s*\n", text):
            if len(paragraph.split()) >= MIN_WORDS:
                rows.append({"text": paragraph.strip(), "label": source["author"], "title": source["title"]})
    return pd.DataFrame(rows)


def main() -> None:
    data = load_data()
    print(f"Liczba tekstów: {len(data)}")
    print(data["label"].value_counts().to_string(), "\n")

    # stratify: w obu częściach te same proporcje klas
    train, test = train_test_split(data, test_size=0.2, stratify=data["label"], random_state=42)

    baseline = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    print(f"Punkt odniesienia (zawsze najczęstsza klasa): {accuracy_score(test['label'], baseline.predict(test['text'])):.3f}")

    model = Pipeline([
        ("vectorizer", TfidfVectorizer(token_pattern=TOKEN_PATTERN, sublinear_tf=True, min_df=2)),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])
    model.fit(train["text"], train["label"])
    predictions = model.predict(test["text"])
    print(f"TF-IDF + regresja logistyczna: {accuracy_score(test['label'], predictions):.3f}\n")
    print(classification_report(test["label"], predictions, digits=3, zero_division=0))

    words = model.named_steps["vectorizer"].get_feature_names_out()
    print("Słowa o największych wagach dla każdej klasy:")
    for label, coefficients in zip(model.classes_, model.named_steps["classifier"].coef_):
        top = np.argsort(coefficients)[::-1][:10]
        print(f"  {label}: {', '.join(words[i] for i in top)}")


if __name__ == "__main__":
    main()
```

Wynik:

```text
Liczba tekstów: 13090
label
Henryk Sienkiewicz             8147
Bolesław Prus                  1959
Władysław Stanisław Reymont    1006
Adam Mickiewicz                 767
Eliza Orzeszkowa                614
Stefan Żeromski                 597 

Punkt odniesienia (zawsze najczęstsza klasa): 0.623
TF-IDF + regresja logistyczna: 0.843

                             precision    recall  f1-score   support

            Adam Mickiewicz      1.000     0.425     0.596       153
              Bolesław Prus      0.894     0.796     0.842       392
           Eliza Orzeszkowa      1.000     0.374     0.544       123
         Henryk Sienkiewicz      0.813     1.000     0.897      1630
            Stefan Żeromski      1.000     0.429     0.600       119
Władysław Stanisław Reymont      0.990     0.507     0.671       201

                   accuracy                          0.843      2618
                  macro avg      0.950     0.588     0.692      2618
               weighted avg      0.867     0.843     0.824      2618

Słowa o największych wagach dla każdej klasy:
  Adam Mickiewicz: hrabia, sędzia, tadeusz, wojski, lecz, gerwazy, jak, telimena, szlachta, tadeusza
  Bolesław Prus: wokulski, ażeby, nawet, wokulskiego, rubli, jeżeli, pani, izabela, sklepu, dziś
  Eliza Orzeszkowa: justyna, prawie, korczyński, kiedy, jan, trochę, pewno, jej, anzelm, marta
  Henryk Sienkiewicz: by, jeno, zaś, zagłoba, też, ale, począł, kmicic, zbyszko, albowiem
  Stefan Żeromski: cezary, baryka, tutaj, cezarego, hipolit, lulek, iż, tam, żeby, polski
  Władysław Stanisław Reymont: fabryki, bo, łodzi, borowiecki, niby, oczami, bardzo, karol, bucholc, fabryk
```

Trafność 0,843 wygląda dobrze, ale analiza pokazuje dwa problemy. Takiej analizy warto szukać w każdym projekcie:

1. **Niezrównoważone klasy.** Model chętnie odpowiada „Sienkiewicz” (czułość 1,000), a akapity Mickiewicza, Orzeszkowej i Żeromskiego rozpoznaje w mniej niż połowie przypadków. Lepiej patrzeć na macro avg (0,692) niż na accuracy. Do sprawdzenia: parametr `class_weight="balanced"` w `LogisticRegression`.
2. **Skrót myślowy: imiona bohaterów.** Najważniejsze słowa to „wokulski”, „kmicic”, „telimena”, „baryka”. Akapity z tej samej powieści są i w treningu, i w teście, więc model rozpoznaje **powieść**, a nie autora. Uczciwy test: uczyć na jednych utworach, testować na innych (`GroupShuffleSplit` z kolumną `title`) albo usunąć imiona. Wtedy zostaną słowa **stylu**: „ażeby”, „jeno”, „albowiem”, „iż”.

## Krok 4. Zrealizuj projekt

Projekt robisz dla siebie: nic nie oddajesz i nikt go nie ocenia. Poniższa lista to propozycja zakresu, który przeprowadzi Cię przez wszystkie etapy z zajęć. Możesz ją skrócić albo rozszerzyć.

**Proponowany zakres:**

- [ ] Opis problemu: co przewidujesz i po co (2–3 zdania).
- [ ] Dane: źródło, licencja, liczba tekstów, rozkład klas, przykładowe teksty.
- [ ] Podział na zbiory treningowy i testowy (dla wyboru wariantów także walidacyjny), uzasadniony: czy w teście nie ma „przecieku” z treningu?
- [ ] Punkt odniesienia (`DummyClassifier` lub prosta reguła).
- [ ] Co najmniej **dwie reprezentacje tekstu** z zajęć (np. BoW, TF-IDF, n-gramy, lematy, Word2Vec) porównane w tabeli tą samą miarą.
- [ ] Analiza błędów: macierz pomyłek, kilka błędnych przykładów z komentarzem, najważniejsze cechy modelu.
- [ ] Aplikacja Flask (jeden krok wystarczy): użytkownik wpisuje tekst i widzi wynik modelu.
- [ ] Notatka `README.md` dla siebie: wyniki, wnioski, ograniczenia i co zrobić dalej.

**Struktura projektu:**

```text
projekt/
├── README.md              ← notatka: problem, dane, metody, tabela wyników, analiza błędów, wnioski
├── prepare_data.py        ← wczytanie i przygotowanie danych
├── train_models.py        ← porównanie wariantów, zapis najlepszego modelu
├── analyze_errors.py      ← macierz pomyłek, błędne przykłady, wagi cech
└── flask/
    ├── app.py
    └── templates/index.html
```

Nazwy plików możesz zmienić. Warto, żeby każdy skrypt dało się uruchomić w PyCharmie (Run), a kolejność była zapisana w notatce: po kilku tygodniach łatwiej wtedy wrócić do projektu.

**Wskazówki do tematów:**

- **A:** porównaj podział losowy i podział według utworów; sprawdź `class_weight="balanced"`; spróbuj cech stylu (n-gramy znaków: `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))`).
- **B:** oceń model z modułu 05 na OUT, zobacz najpewniejsze błędy, porównaj wagi słów ważnych w obu dziedzinach; sprawdź transformer z modułu 07; spróbuj douczyć model na części zbioru OUT (np. połowa `valid.csv`).
- **C:** policz podobieństwo cosinusowe TF-IDF i średnich wektorów słów dla każdej pary; dobierz próg na zbiorze `train.csv`; porównaj z klasyfikatorem uczonym na kilku cechach (cosinus TF-IDF, cosinus Word2Vec, liczba wspólnych słów).

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| Bardzo wysoka trafność (> 0,98) „od razu” | przeciek: te same lub prawie te same teksty w treningu i teście | sprawdź duplikaty (`data["text"].duplicated()`), dziel według źródła (utworu, autora opinii) |
| Model zawsze wybiera jedną klasę | klasy niezrównoważone | patrz na macro avg; `class_weight="balanced"`; sprawdź punkt odniesienia |
| `ValueError: The least populated classes in y have only 1 member, which is too few` | klasa z jednym przykładem przy `stratify` | usuń bardzo rzadkie klasy (np. „neutralna” w PolEmo-OUT) albo połącz je z inną |
| `UnicodeDecodeError` przy wczytywaniu własnych danych | plik w innym kodowaniu niż UTF-8 | `pd.read_csv(..., encoding="cp1250")` albo zapisz plik jako UTF-8 |
| Trening trwa bardzo długo | za duży słownik (n-gramy znaków, brak `min_df`) albo transformer na całym zbiorze | ustaw `min_df`, `max_features`; transformer uruchamiaj na próbce i zapisuj wyniki do pliku |

## Pytania kontrolne

Gdy skończysz, odpowiedz sobie na pytania:

1. O ile Twój najlepszy model jest lepszy od punktu odniesienia i czy ta różnica ma znaczenie w praktyce?
2. Czy w zbiorze testowym mogą być teksty „podobne” do treningowych (ten sam autor, ta sama książka, ten sam produkt)? Jak to sprawdziłeś?
3. Których przykładów model nie rozpoznaje i dlaczego?
4. Jakie skróty myślowe (spurious correlations) widzisz w wagach modelu?
5. Czy wynik przeniesie się na nowe dane, np. z innego źródła albo z innego okresu?

## Zadania dodatkowe

1. **Dwa tematy w jednej aplikacji.** Zbuduj aplikację Flask z dwiema podstronami (`@app.route("/autor")` i `@app.route("/sentyment")`) i wspólnym menu w szablonie bazowym (`{% extends %}`).
2. **Wyjaśnianie wyniku.** Dodaj do aplikacji z projektu kolorowanie słów według wkładu w decyzję, jak w module 05 (krok 8). Dla wielu klas pokazuj wkład do klasy wybranej przez model.
3. **Powtarzalność.** Uruchom eksperyment 5 razy z różnym `random_state` w `train_test_split` i zapisz średnią i rozrzut trafności. Czy różnice między Twoimi wariantami są większe niż ten rozrzut?
