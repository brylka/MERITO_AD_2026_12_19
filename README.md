# Przetwarzanie Danych Tekstowych (NLP) z Pythonem

*Opracował: mgr inż. Bartosz Bryniarski* · Uniwersytet WSB Merito we Wrocławiu

Materiały do przedmiotu **„Przetwarzanie Danych Tekstowych (NLP) z Pythonem”** na studiach podyplomowych **„Analiza danych – Data Science z elementami AI”**.

Przejdziemy drogę od surowego tekstu do modeli, które go „rozumieją”: tokenizacja, Bag of Words, TF-IDF, analiza sentymentu i Word2Vec. Pracujemy na tekstach po polsku. Wyniki modeli pokażemy w prostych aplikacjach webowych we Flasku.

## Spis treści

| Moduł | Temat | Czas |
|---|---|---|
| [00](00-przygotowanie.md) | **Przygotowanie** – projekt w PyCharmie, biblioteki, dane | ~20 min |
| [01](01-wprowadzenie.md) | **Wprowadzenie do NLP** – pojęcia, zastosowania, statystyki tekstu | ~70 min |
| [02](02-tokenizacja.md) | **Tokenizacja i przetwarzanie wstępne** – tokeny, lematy, stop words, n-gramy, BPE; analizator tekstu we Flasku | ~90 min |
| [03](03-bag-of-words.md) | **Bag of Words** – od zera i w scikit-learn, podobieństwo dokumentów | ~90 min |
| [04](04-tfidf.md) | **TF-IDF** – ważenie słów, słowa kluczowe; wyszukiwarka opinii we Flasku | ~100 min |
| [05](05-sentyment.md) | **Analiza sentymentu** – klasyfikacja opinii i interpretacja modelu | ~130 min |
| [06](06-word2vec.md) | **Word2Vec z Gensim** – wektory słów, podobieństwa, analogie | ~130 min |
| [07](07-interpretacja.md) | **Analiza i interpretacja wyników** – porównanie modeli, elementy AI | ~70 min |
| [08](08-projekt.md) | **Mini-projekt końcowy** | ~20 min |

Zagadnienia z programu przedmiotu:
1. Wprowadzenie do przetwarzania języka naturalnego (NLP) – podstawowe pojęcia i zastosowania.
2. Analiza tekstu – tokenizacja, ekstrakcja cech za pomocą TF-IDF z scikit-learn, analiza sentymentu.
3. Modele NLP w Pythonie – implementacja modelu Bag of Words, Word2Vec z Gensim, analiza i interpretacja wyników.

## Wymagania

- Python 3.12, PyCharm,
- około 1 GB wolnego miejsca na dysku (biblioteki i dane) oraz dodatkowo ok. 1,3 GB na moduł 07 (biblioteki `torch`, `transformers` i model językowy; najlepiej pobrać je po pierwszym dniu zajęć),
- dostęp do internetu przy pobieraniu bibliotek i danych (moduły 00, 07 i 08).

Wszystkie przykłady działają na zwykłym laptopie, bez karty graficznej.

## Jak korzystać z materiałów

- Każdy moduł to jeden plik `NN-temat.md`. Zaczyna się od **efektów uczenia się**, a kończy **zadaniami**, **pytaniami kontrolnymi** i zadaniami dodatkowymi. Wykresy i zrzuty ekranu są w `img/NN-temat/`.
- Kod każdego modułu jest w folderze [`code/`](code/) w podfolderze `NN-temat/`. Kod w instrukcji i w plikach jest identyczny.
- Folder `code/` odpowiada Twojemu projektowi w PyCharmie: kopiujesz do projektu foldery kolejnych modułów.
- Nazwy funkcji i zmiennych w kodzie są po angielsku (zgodnie z konwencją Pythona), a komentarze, komunikaty i strony WWW po polsku.
- Moduł 07 wymaga dodatkowych bibliotek z pliku `code/requirements-transformers.txt` (ok. 1,3 GB razem z modelem). Zainstaluj je i uruchom raz `07-interpretacja/step1_transformer_first_look.py` najlepiej po pierwszym dniu zajęć.

### Pliki tworzone w jednym module i używane w kolejnych

Jeśli opuścisz część zajęć, uruchom te skrypty, zanim przejdziesz dalej:

| Plik | Tworzy go skrypt | Używają go |
|---|---|---|
| `data/` (lektury, PolEmo) | `00-przygotowanie/download_data.py` | wszystkie moduły |
| `data/polemo2/reviews_lemmas.csv` | `04-tfidf/step6_lemmatize_reviews.py` | moduł 04 (Flask, krok 2), moduł 05 (krok 3) |
| `models/sentiment_model.joblib` | `05-sentyment/step4_final_model.py` | moduł 05 (kroki 5–6, Flask), moduł 06 (krok 6), moduł 07 |
| `models/word2vec_books.model` | `06-word2vec/step2_train_word2vec.py` | moduł 06 (krok 4, Flask) |
| `data/polemo2_out/`, `data/psc/` | `08-projekt/download_project_data.py` | mini-projekt (tematy B i C) |

## Dane

| Zbiór | Opis | Licencja |
|---|---|---|
| [Wolne Lektury](https://wolnelektury.pl) | 18 utworów polskiej literatury (ok. 12 MB tekstu) | domena publiczna |
| [PolEmo 2.0-IN](https://huggingface.co/datasets/allegro/klej-polemo2-in) | ok. 7200 opinii o lekarzach i hotelach z etykietami sentymentu | CC BY-SA 4.0 |
| [PolEmo 2.0-OUT](https://huggingface.co/datasets/allegro/klej-polemo2-out) | opinie z innych dziedzin (mini-projekt, moduł 08) | CC BY-SA 4.0 |
| [PSC](https://huggingface.co/datasets/allegro/klej-psc) | pary streszczeń artykułów prasowych (mini-projekt, moduł 08) | CC BY-SA 3.0 |

Model językowy w module 07: [Voicelab/herbert-base-cased-sentiment](https://huggingface.co/Voicelab/herbert-base-cased-sentiment) (licencja CC BY 4.0).

Dane pobierają skrypty z modułów 00 i 08. Nie są przechowywane w repozytorium.
