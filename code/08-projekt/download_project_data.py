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
