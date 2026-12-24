"""Split CUAD contract titles into train/val/test by contract."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data_prep import load_cuad


def split_titles(cuad_path: str | Path, test_path: str | Path, val_size: int = 40, seed: int = 42) -> tuple[list[str], list[str], list[str]]:
    """Split contract titles into train/val/test by contract.

    test = titles in test.json.
    validation = val_size titles sampled with `seed` from remaining (sorted first).
    train = the rest.

    Returns (train_titles, val_titles, test_titles).
    """
    cuad = load_cuad(cuad_path)
    all_titles = {c["title"] for c in cuad["data"]}

    test_data = load_cuad(test_path)
    test_titles = sorted({c["title"] for c in test_data["data"]})

    remaining = sorted(all_titles - set(test_titles))
    rng = random.Random(seed)
    val_titles = sorted(rng.sample(remaining, val_size))
    train_titles = sorted(set(remaining) - set(val_titles))

    return train_titles, val_titles, test_titles
