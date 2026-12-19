# 00. Przygotowanie środowiska

*Opracował: Bartosz Bryniarski* · [← spis treści](README.md)

**Cel:** przygotować projekt w PyCharmie z bibliotekami i danymi do całych zajęć.
**Czas:** ~20 min. **Wymagania:** Python 3.12, PyCharm, około 1 GB wolnego miejsca, internet.

**Efekty uczenia się.** Po ukończeniu modułu:
- tworzysz projekt w PyCharmie z własnym środowiskiem wirtualnym (`.venv`),
- instalujesz biblioteki z pliku `requirements.txt` z przypiętymi wersjami,
- pobierasz dane do zajęć skryptem i wiesz, skąd pochodzą i na jakiej licencji,
- sprawdzasz gotowość środowiska skryptem `check_setup.py`.

---

## Krok 1. Utwórz projekt w PyCharmie

1. W PyCharmie wybierz **File → New Project**.
2. Typ projektu: **Pure Python**. Nazwa (Location): np. `nlp-zajecia`.
3. Interpreter: **Project venv** (PyCharm utworzy folder `.venv` w projekcie), wersja Pythona **3.12**.
4. Odznacz tworzenie przykładowego pliku `main.py` i kliknij **Create**.

Środowisko wirtualne to osobna „kopia” Pythona tylko dla tego projektu. Biblioteki zainstalowane w projekcie nie mieszają się z innymi projektami na Twoim komputerze.

> **Sprawdź:** na dole okna PyCharma (pasek stanu, prawy róg) widać interpreter `Python 3.12 (nlp-zajecia)`.

## Krok 2. Skopiuj pliki zajęć do projektu

Skopiuj do folderu projektu zawartość folderu [`code/`](code/) z materiałów: plik `requirements.txt`, plik `.gitignore` i folder `00-przygotowanie`. Foldery kolejnych modułów będziesz dokładać w ten sam sposób.

Po skopiowaniu projekt wygląda tak:

```text
nlp-zajecia/
├── .venv/                  ← środowisko wirtualne (utworzył PyCharm)
├── .gitignore
├── requirements.txt
└── 00-przygotowanie/
    ├── check_setup.py
    └── download_data.py
```

Wszystkie skrypty szukają danych w folderze `data/` w katalogu głównym projektu. Utworzy go skrypt z kroku 4.

## Krok 3. Zainstaluj biblioteki

Plik `requirements.txt` zawiera listę bibliotek z dokładnymi wersjami, na których sprawdzono wszystkie przykłady:

`requirements.txt`
```text
scikit-learn==1.10.0
pandas==3.1.2
numpy==2.5.5
matplotlib==3.11.2
gensim==4.4.0
spacy==3.8.21
pl_core_news_md @ https://github.com/explosion/spacy-models/releases/download/pl_core_news_md-3.8.0/pl_core_news_md-3.8.0-py3-none-any.whl
nltk==3.10.4
flask==3.1.3
joblib==1.6.0
requests==2.34.2
tiktoken==0.14.0
```

Do czego posłużą:

| Biblioteka | Zastosowanie na zajęciach |
|---|---|
| `scikit-learn` | Bag of Words (`CountVectorizer`), TF-IDF (`TfidfVectorizer`), klasyfikatory, metryki |
| `gensim` | Word2Vec: trenowanie wektorów słów i wyszukiwanie słów podobnych |
| `spacy` + `pl_core_news_md` | tokenizacja i lematyzacja języka polskiego (model `pl_core_news_md` to ok. 60 MB) |
| `nltk` | klasyczne tokenizery (słowa, zdania) |
| `pandas`, `numpy`, `matplotlib` | tabele, obliczenia, wykresy |
| `flask` | proste aplikacje webowe pokazujące wyniki modeli |
| `joblib` | zapisywanie i wczytywanie wytrenowanych modeli |
| `requests` | pobieranie danych z internetu |
| `tiktoken` | tokenizator dużych modeli językowych (GPT), do porównania w module 02 |

Otwórz terminal w PyCharmie (**View → Tool Windows → Terminal** albo `Alt+F12`). Terminal PyCharma ma już aktywne środowisko `.venv` (na początku linii widać `(.venv)`). Wpisz:

```powershell
pip install -r requirements.txt
```

Instalacja trwa kilka minut i zajmuje ok. 650 MB.

> **Sprawdź:** instalacja kończy się linią `Successfully installed ...` bez komunikatów `ERROR`.

## Krok 4. Pobierz dane

Na zajęciach pracujemy na dwóch zbiorach tekstów po polsku.

**1. Korpus literatury z Wolnych Lektur.** 18 plików z polską prozą i poezją XIX i początku XX wieku (Mickiewicz, Prus, Sienkiewicz, Reymont, Żeromski, Orzeszkowa), razem ok. 12 MB tekstu. Posłuży do statystyk tekstu, Bag of Words, TF-IDF i trenowania Word2Vec. Wszystkie utwory są w **domenie publicznej**, a biblioteka Wolne Lektury udostępnia je do swobodnego wykorzystania.

![Strona utworu w bibliotece Wolne Lektury](img/00-przygotowanie/02-wolne-lektury-quo-vadis.png)

**2. Opinie PolEmo 2.0-IN.** Ok. 7200 opinii internetowych o lekarzach i hotelach, każda z etykietą sentymentu nadaną przez ekspertów. Posłuży do analizy sentymentu. Zbiór pochodzi z polskiego benchmarku KLEJ i jest udostępniony w serwisie Hugging Face na licencji **CC BY-SA 4.0** (wolno go używać i przetwarzać z podaniem źródła).

![Karta zbioru klej-polemo2-in w serwisie Hugging Face](img/00-przygotowanie/01-polemo-karta-zbioru.png)

Etykiety w zbiorze:

| Etykieta | Znaczenie |
|---|---|
| `__label__meta_plus_m` | opinia pozytywna |
| `__label__meta_minus_m` | opinia negatywna |
| `__label__meta_zero` | opinia neutralna |
| `__label__meta_amb` | opinia niejednoznaczna (są w niej i plusy, i minusy) |

Oba zbiory pobiera skrypt `download_data.py`. Z plików Wolnych Lektur odcina stopkę z informacją o licencji (żeby nie trafiła do analiz) i zapisuje źródła w pliku `sources.csv`. Pobiera też dane tokenizera NLTK i słownik tokenizatora `tiktoken`.

`00-przygotowanie/download_data.py`
```python
"""Pobiera dane potrzebne na zajęciach do folderu data/ w katalogu projektu.

1. Korpus polskiej literatury z Wolnych Lektur (domena publiczna).
2. Zbiór opinii PolEmo 2.0-IN z etykietami sentymentu (licencja CC BY-SA 4.0).
3. Dane tokenizera NLTK (punkt_tab).
4. Słownik tokenizatora tiktoken (o200k_base), używany w module 02.

Skrypt można uruchamiać wielokrotnie: pliki już pobrane są pomijane.
"""

import csv
from pathlib import Path

import nltk
import requests
import tiktoken

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
BOOKS_DIR = DATA_DIR / "wolnelektury"
POLEMO_DIR = DATA_DIR / "polemo2"

BOOK_SLUGS = [
    "pan-tadeusz",
    "dziady-dziady-poema-dziady-czesc-iii",
    "lalka-tom-pierwszy",
    "lalka-tom-drugi",
    "quo-vadis",
    "ogniem-i-mieczem-tom-pierwszy",
    "ogniem-i-mieczem-tom-drugi",
    "potop-tom-pierwszy",
    "potop-tom-drugi",
    "potop-tom-trzeci",
    "krzyzacy-tom-pierwszy",
    "krzyzacy-tom-drugi",
    "w-pustyni-i-w-puszczy",
    "ziemia-obiecana-tom-pierwszy",
    "ziemia-obiecana-tom-drugi",
    "przedwiosnie",
    "nad-niemnem-tom-pierwszy",
    "nad-niemnem-tom-drugi",
]

BOOK_API_URL = "https://wolnelektury.pl/api/books/{slug}/"
BOOK_TXT_URL = "https://wolnelektury.pl/media/book/txt/{slug}.txt"
POLEMO_URL = "https://huggingface.co/datasets/allegro/klej-polemo2-in/resolve/main/{split}.csv"
FOOTER_MARK = "\n-----\n"  # od tej linii zaczyna się stopka Wolnych Lektur
TIMEOUT = 60


def download_text(url: str) -> str:
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    response.encoding = "utf-8"
    return response.text.replace("\r\n", "\n")  # jednolite końce linii


def split_footer(text: str) -> tuple[str, str]:
    """Oddziela treść utworu od stopki z informacją o licencji."""
    body, _, footer = text.partition(FOOTER_MARK)
    return body.strip() + "\n", footer


def download_books() -> None:
    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    sources = []
    for slug in BOOK_SLUGS:
        info = requests.get(BOOK_API_URL.format(slug=slug), timeout=TIMEOUT).json()
        author = ", ".join(a["name"] for a in info["authors"])
        target = BOOKS_DIR / f"{slug}.txt"

        if target.exists():
            print(f"  [jest]    {target.name}")
            license_info = "domena publiczna"
        else:
            body, footer = split_footer(download_text(BOOK_TXT_URL.format(slug=slug)))
            if "domenie publicznej" in footer:
                license_info = "domena publiczna"
            else:
                license_info = "SPRAWDŹ LICENCJĘ"
                print(f"  UWAGA: {slug} – w stopce brak informacji o domenie publicznej")
            target.write_text(body, encoding="utf-8", newline="\n")
            print(f"  [pobrano] {target.name} ({len(body) // 1024} KB)")

        sources.append({
            "file": target.name,
            "author": author,
            "title": info["title"],
            "url": info["url"],
            "license": license_info,
        })

    with open(BOOKS_DIR / "sources.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sources[0]))
        writer.writeheader()
        writer.writerows(sources)


def download_polemo() -> None:
    POLEMO_DIR.mkdir(parents=True, exist_ok=True)
    for split in ["train", "valid", "test"]:
        target = POLEMO_DIR / f"{split}.csv"
        if target.exists():
            print(f"  [jest]    {target.name}")
            continue
        target.write_text(download_text(POLEMO_URL.format(split=split)), encoding="utf-8", newline="\n")
        print(f"  [pobrano] {target.name}")


def main() -> None:
    print(f"Folder danych: {DATA_DIR}")

    print("\n1. Korpus Wolnych Lektur")
    download_books()

    print("\n2. Opinie PolEmo 2.0-IN")
    download_polemo()

    print("\n3. Tokenizer NLTK (punkt_tab)")
    nltk.download("punkt_tab", quiet=True)
    print("  gotowe")

    print("\n4. Słownik tokenizatora tiktoken (o200k_base)")
    tiktoken.get_encoding("o200k_base")  # przy pierwszym użyciu pobiera plik i zapisuje go w pamięci podręcznej
    print("  gotowe")

    print("\nDane pobrane.")


if __name__ == "__main__":
    main()
```

Uruchom skrypt: w drzewie projektu kliknij prawym przyciskiem `download_data.py` i wybierz **Run 'download_data'** (albo otwórz plik i naciśnij `Ctrl+Shift+F10`). Wynik (skrócony):

```text
Folder danych: C:\Users\...\nlp-zajecia\data

1. Korpus Wolnych Lektur
  [pobrano] pan-tadeusz.txt (447 KB)
  [pobrano] dziady-dziady-poema-dziady-czesc-iii.txt (140 KB)
  [pobrano] lalka-tom-pierwszy.txt (765 KB)
  ...
  [pobrano] nad-niemnem-tom-drugi.txt (344 KB)

2. Opinie PolEmo 2.0-IN
  [pobrano] train.csv
  [pobrano] valid.csv
  [pobrano] test.csv

3. Tokenizer NLTK (punkt_tab)
  gotowe

4. Słownik tokenizatora tiktoken (o200k_base)
  gotowe

Dane pobrane.
```

> **Sprawdź:** w projekcie pojawił się folder `data/` z podfolderami `wolnelektury/` (18 plików `.txt` i `sources.csv`) oraz `polemo2/` (3 pliki `.csv`).

Folder `data/` jest wpisany do `.gitignore`. Danych nie wrzucamy do repozytorium: każdy może je pobrać tym samym skryptem.

## Krok 5. Sprawdź środowisko

Skrypt `check_setup.py` sprawdza wersję Pythona, biblioteki, polski model spaCy, tokenizatory NLTK i tiktoken oraz dane.

`00-przygotowanie/check_setup.py`
```python
"""Sprawdza, czy środowisko jest gotowe do zajęć z NLP."""

import importlib
import sys
from importlib.metadata import version
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

REQUIRED_PACKAGES = [
    ("sklearn", "scikit-learn"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("gensim", "gensim"),
    ("spacy", "spacy"),
    ("nltk", "nltk"),
    ("flask", "flask"),
    ("joblib", "joblib"),
    ("requests", "requests"),
    ("tiktoken", "tiktoken"),
]

problems = []


def report(ok: bool, message: str) -> None:
    print(f"  [{'OK' if ok else 'BŁĄD'}] {message}")
    if not ok:
        problems.append(message)


def check_python() -> None:
    print("Python")
    py = sys.version_info
    report(py[:2] == (3, 12), f"wersja {py.major}.{py.minor}.{py.micro} (wymagany 3.12)")
    in_venv = sys.prefix != sys.base_prefix
    report(in_venv, f"środowisko wirtualne: {sys.prefix}")


def check_packages() -> None:
    print("\nPakiety")
    for module_name, package_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(module_name)
            report(True, f"{package_name} {version(package_name)}")
        except ImportError:
            report(False, f"{package_name} – brak, uruchom: pip install -r requirements.txt")


def check_spacy_model() -> None:
    print("\nModel spaCy dla języka polskiego")
    try:
        import spacy

        nlp = spacy.load("pl_core_news_md")
        doc = nlp("Lekarze przyjmowali pacjentów.")
        lemmas = " ".join(token.lemma_ for token in doc)
        report(True, f"pl_core_news_md: „{doc.text}” → „{lemmas}”")
    except (ImportError, OSError):
        report(False, "pl_core_news_md – brak modelu, uruchom: pip install -r requirements.txt")


def check_nltk_data() -> None:
    print("\nDane NLTK")
    try:
        from nltk.tokenize import word_tokenize

        tokens = word_tokenize("Ala ma kota.", language="polish")
        report(True, f"punkt_tab: {tokens}")
    except LookupError:
        report(False, "punkt_tab – brak, uruchom download_data.py")


def check_tiktoken() -> None:
    print("\nTokenizator tiktoken")
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        report(True, f"o200k_base: „lekarz” → {encoding.encode('lekarz')}")
    except Exception as error:  # brak pakietu albo brak sieci przy pierwszym pobraniu słownika
        report(False, f"o200k_base – {error}")


def check_data() -> None:
    print("\nDane")
    books = list((DATA_DIR / "wolnelektury").glob("*.txt"))
    size_mb = sum(book.stat().st_size for book in books) / 1024 / 1024
    report(len(books) >= 18, f"Wolne Lektury: {len(books)} plików, {size_mb:.1f} MB")

    for split in ["train", "valid", "test"]:
        path = DATA_DIR / "polemo2" / f"{split}.csv"
        if path.exists():
            rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
            report(True, f"PolEmo 2.0 {split}: {rows} opinii")
        else:
            report(False, f"PolEmo 2.0 {split} – brak pliku, uruchom download_data.py")


def main() -> None:
    check_python()
    check_packages()
    check_spacy_model()
    check_nltk_data()
    check_tiktoken()
    check_data()

    if problems:
        print(f"\nDo poprawienia: {len(problems)}. Zajrzyj do sekcji „Typowe problemy”.")
    else:
        print("\nWszystko gotowe!")


if __name__ == "__main__":
    main()
```

Uruchom `check_setup.py` tak samo jak poprzedni skrypt. Wynik:

```text
Python
  [OK] wersja 3.12.2 (wymagany 3.12)
  [OK] środowisko wirtualne: C:\Users\...\nlp-zajecia\.venv

Pakiety
  [OK] scikit-learn 1.10.0
  [OK] pandas 3.1.2
  [OK] numpy 2.5.5
  [OK] matplotlib 3.11.2
  [OK] gensim 4.4.0
  [OK] spacy 3.8.21
  [OK] nltk 3.10.4
  [OK] flask 3.1.3
  [OK] joblib 1.6.0
  [OK] requests 2.34.2
  [OK] tiktoken 0.14.0

Model spaCy dla języka polskiego
  [OK] pl_core_news_md: „Lekarze przyjmowali pacjentów.” → „lekarz przyjmować pacjent .”

Dane NLTK
  [OK] punkt_tab: ['Ala', 'ma', 'kota', '.']

Tokenizator tiktoken
  [OK] o200k_base: „lekarz” → [282, 10428, 89]

Dane
  [OK] Wolne Lektury: 18 plików, 12.2 MB
  [OK] PolEmo 2.0 train: 5783 opinii
  [OK] PolEmo 2.0 valid: 723 opinii
  [OK] PolEmo 2.0 test: 722 opinii

Wszystko gotowe!
```

Zwróć uwagę na linię z modelem spaCy: zdanie „Lekarze przyjmowali pacjentów.” zamieniło się w „lekarz przyjmować pacjent”, czyli w **lematy** (formy podstawowe słów). To jedna z technik, które poznasz w module 02.

> **Sprawdź:** ostatnia linia to `Wszystko gotowe!`. Wersja Pythona może się różnić ostatnią cyfrą (np. 3.12.10).

---

## Typowe problemy

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| `[BŁĄD] wersja 3.13...` lub `3.11...` | projekt utworzony z innym Pythonem | **File → Settings → Project → Python Interpreter**, dodaj interpreter z Pythonem 3.12 (*Add Interpreter → Virtualenv*) i zainstaluj pakiety ponownie |
| `[BŁĄD] środowisko wirtualne` | skrypt uruchomiony systemowym Pythonem | ustaw interpreter projektu na `.venv` (jak wyżej) |
| `pip` nie jest rozpoznawany albo instaluje do systemowego Pythona | terminal otwarty poza PyCharmem lub bez `(.venv)` | otwórz terminal w PyCharmie albo użyj `python -m pip install -r requirements.txt` |
| `ERROR: Could not find a version that satisfies the requirement ...` | Python inny niż 3.12 (dla nowszych wersji Pythona część pakietów może nie mieć jeszcze gotowych plików instalacyjnych) | użyj Pythona 3.12 |
| Błąd przy instalacji `pl_core_news_md` | brak dostępu do GitHuba (np. firmowa sieć) | pobierz plik `.whl` z adresu w `requirements.txt` w przeglądarce i zainstaluj: `pip install pl_core_news_md-3.8.0-py3-none-any.whl` |
| `requests.exceptions.ConnectionError` lub `HTTPError` w `download_data.py` | chwilowy brak sieci albo niedostępny serwer | uruchom skrypt ponownie, pobrane pliki zostaną pominięte |
| `UWAGA: ... brak informacji o domenie publicznej` | zmieniła się stopka na stronie Wolnych Lektur | sprawdź licencję utworu na jego stronie (adres jest w `sources.csv`) |
| `Wolne Lektury: 0 plików` mimo pobrania | folder `00-przygotowanie` nie leży bezpośrednio w katalogu projektu | sprawdź strukturę z kroku 2, folder `data/` musi być obok `00-przygotowanie/` |

## Zadania

1. Otwórz `data/wolnelektury/sources.csv` w PyCharmie. Ilu autorów jest w korpusie? Który autor ma w nim najwięcej tekstu (w KB)?
2. Otwórz `data/polemo2/train.csv`. Znajdź po jednej opinii z każdą z czterech etykiet i oceń, czy zgadzasz się z etykietą. Która etykieta była najtrudniejsza do odgadnięcia?
3. Dopisz w `download_data.py` do listy `BOOK_SLUGS` jeszcze jeden utwór z Wolnych Lektur (nazwę znajdziesz w adresie strony utworu, np. `.../katalog/lektura/quo-vadis/`). Uruchom skrypt ponownie i sprawdź, że pobrał tylko nowy plik.

## Pytania kontrolne

1. Po co każdy projekt ma osobne środowisko wirtualne?
2. Dlaczego w `requirements.txt` podajemy dokładne wersje bibliotek (`==`)?
3. Dlaczego folder `data/` jest w `.gitignore`?
4. Co oznacza licencja CC BY-SA 4.0 dla osoby, która chce wykorzystać zbiór PolEmo we własnym projekcie?

## Zadania dodatkowe

1. Sprawdź w Menedżerze plików, ile miejsca zajmuje folder `.venv`. Które pakiety są największe? (Podpowiedź: `.venv\Lib\site-packages`.)
2. Przejrzyj kartę zbioru [klej-polemo2-in](https://huggingface.co/datasets/allegro/klej-polemo2-in) w serwisie Hugging Face. Ile opinii jest w zbiorze treningowym, a ile w testowym? Z jakich dziedzin pochodzą opinie?
