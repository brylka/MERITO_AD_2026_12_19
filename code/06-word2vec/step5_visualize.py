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
