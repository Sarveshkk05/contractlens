"""Test chunk_contract on one real CUAD contract."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_prep import load_cuad, chunk_contract
from transformers import AutoTokenizer


def test_chunk_contract_real():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    assert tok.is_fast, "Expected a fast tokenizer"
    cuad = load_cuad("data/raw/cuad_data/CUADv1.json")
    text = cuad["data"][0]["paragraphs"][0]["context"]
    chunks = chunk_contract(text, tok, chunk_size=1000, overlap=200)
    assert len(chunks) > 0
    for start, end, chunk_text in chunks:
        assert text[start:end] == chunk_text, "chunk text must equal contract[start:end]"
    print(f"Contract chars: {len(text)}, chunks: {len(chunks)}")
    print(f"First chunk (200 chars): {chunks[0][2][:200]!r}")
