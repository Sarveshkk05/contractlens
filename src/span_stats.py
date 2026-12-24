"""Span statistics per category: contracts present, token lengths, boundary cuts."""
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from statistics import quantiles

from data_prep import load_cuad, chunk_contract
from gold_spans import get_gold_spans
from schema import CATEGORIES
from transformers import AutoTokenizer


def span_stats(cuad_path: str | Path, chunk_size: int = 1000, overlap: int = 200, output_path: str | Path = "span_stats_report.txt") -> None:
    """Print per-category span statistics and write to output_path."""
    cuad = load_cuad(cuad_path)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")

    cat_contracts: dict[str, set[str]] = defaultdict(set)
    cat_spans: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    cat_cut_any: dict[str, int] = defaultdict(int)
    cat_lost: dict[str, int] = defaultdict(int)

    for contract in cuad["data"]:
        title = contract["title"]
        text = contract["paragraphs"][0]["context"]
        qa_list = contract["paragraphs"][0]["qas"]
        spans = get_gold_spans(qa_list, categories=CATEGORIES)

        # Chunk this contract to check boundary cuts
        chunks = chunk_contract(text, tok, chunk_size, overlap)
        chunk_ranges = [(s, e) for s, e, _ in chunks]

        for cat, span_text, start, end in spans:
            cat_contracts[cat].add(title)
            cat_spans[cat].append((span_text, start, end))

            # Check if span is cut by any chunk boundary (partially overlaps some chunk)
            cut_by_boundary = any(
                start < ce and cs < end and not (cs <= start and end <= ce)
                for cs, ce in chunk_ranges
            )
            if cut_by_boundary:
                cat_cut_any[cat] += 1

            # Check if span never fits whole inside any chunk (dropped under whole-span rule)
            inside_any = any(cs <= start and end <= ce for cs, ce in chunk_ranges)
            if not inside_any:
                cat_lost[cat] += 1

    lines = [
        f"Span statistics across {len(cuad['data'])} contracts (chunk_size={chunk_size}, overlap={overlap}):",
        "",
    ]
    for cat in CATEGORIES:
        n_contracts = len(cat_contracts[cat])
        spans_list = cat_spans[cat]
        n_spans = len(spans_list)
        n_cut_any = cat_cut_any[cat]
        n_lost = cat_lost[cat]

        if spans_list:
            token_lens = [len(tok.encode(s[0], add_special_tokens=False)) for s in spans_list]
            p95 = quantiles(token_lens, n=20)[18] if len(token_lens) > 1 else token_lens[0]
            max_tok = max(token_lens)
            n_over_200 = sum(1 for tl in token_lens if tl > 200)
        else:
            p95 = 0
            max_tok = 0
            n_over_200 = 0

        lines.append(f"{cat}:")
        lines.append(f"  contracts present: {n_contracts}")
        lines.append(f"  total spans: {n_spans}")
        lines.append(f"  span token length: p95={p95:.0f}, max={max_tok}, >200tok={n_over_200}")
        lines.append(f"  spans cut by a boundary ({chunk_size}/{overlap}): {n_cut_any}")
        lines.append(f"  spans lost (fit inside no chunk whole): {n_lost}")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    Path(output_path).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    span_stats(
        root / "data" / "raw" / "cuad_data" / "CUADv1.json",
        chunk_size=1000,
        overlap=200,
        output_path=root / "span_stats_report.txt",
    )
