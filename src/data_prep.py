"""Download and extract the CUAD dataset."""
from pathlib import Path
import json
import zipfile

import requests

CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"


def download_cuad(dest_dir: str | Path) -> Path:
    """Download CUAD data.zip (if missing) and extract into data/raw/cuad_data."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "data.zip"
    extract_dir = dest / "cuad_data"

    if not zip_path.exists():
        resp = requests.get(CUAD_URL, timeout=120)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)

    return extract_dir


def load_cuad(json_path: str | Path) -> dict:
    """Load a CUAD JSON file and return the parsed dict."""
    return json.loads(Path(json_path).read_text(encoding="utf-8"))


def chunk_offsets(token_offsets: list[tuple[int, int]], chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Convert per-token (char_start, char_end) offsets into chunk (char_start, char_end) ranges.

    Each chunk covers up to `chunk_size` tokens. Adjacent chunks overlap by
    `overlap` tokens. The last chunk may be shorter if tokens remain.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be strictly less than chunk_size")
    chunks = []
    start = 0
    n = len(token_offsets)
    while start < n:
        end = min(start + chunk_size, n)
        chunk_start = token_offsets[start][0]
        chunk_end = token_offsets[end - 1][1]
        chunks.append((chunk_start, chunk_end))
        if end >= n:
            break
        start = end - overlap
    return chunks


def chunk_contract(text: str, tokenizer, chunk_size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Split a contract into overlapping chunks using a tokenizer.

    Calls tokenizer(text, return_offsets_mapping=True) to get per-token
    (char_start, char_end) offsets, then delegates to chunk_offsets to
    compute chunk character ranges, and slices the text accordingly.
    Returns a list of (char_start, char_end, chunk_text) tuples.
    Requires a fast tokenizer.
    """
    if not tokenizer.is_fast:
        raise ValueError("chunk_contract requires a fast tokenizer (return_offsets_mapping)")
    encoding = tokenizer(text, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    token_offsets = [(s, e) for s, e in offsets if s is not None and e is not None]
    ranges = chunk_offsets(token_offsets, chunk_size, overlap)
    return [(s, e, text[s:e]) for s, e in ranges]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]  # contractlens/
    cuad_dir = download_cuad(root / "data" / "raw")
    print("Extracted files:")
    for p in sorted(cuad_dir.rglob("*")):
        if p.is_file():
            print(p)
