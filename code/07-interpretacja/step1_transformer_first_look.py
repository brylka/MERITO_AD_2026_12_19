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
