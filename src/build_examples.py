"""Attach gold spans to chunks and build training examples."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from prompt import build_prompt, build_response
from schema import CATEGORIES

Span = tuple[str, str, int, int]


def attach_gold(
    chunks: list[tuple[int, int, str]],
    spans: list[Span],
) -> dict[int, tuple[list[Span], list[Span]]]:
    """Attach gold spans to chunks using the whole-span rule plus partial-overlap check.

    For each chunk (c_start, c_end, _), returns (whole_spans, partial_spans):
    - whole_spans: spans where c_start <= start and end <= c_end.
    - partial_spans: spans that overlap the chunk (start < c_end and c_start < end)
      but do not lie wholly inside it.

    Duplicate (category, text, start, end) spans are deduplicated while
    preserving order.
    """
    unique_spans: list[Span] = []
    seen: set[Span] = set()
    for span in spans:
        if span not in seen:
            seen.add(span)
            unique_spans.append(span)

    attached: dict[int, tuple[list[Span], list[Span]]] = {}
    for ci, (c_start, c_end, _) in enumerate(chunks):
        whole: list[Span] = []
        partial: list[Span] = []
        for span in unique_spans:
            _, _, start, end = span
            if c_start <= start and end <= c_end:
                whole.append(span)
            elif start < c_end and c_start < end:
                partial.append(span)
        attached[ci] = (whole, partial)
    return attached


def build_examples(
    chunks: list[tuple[int, int, str]],
    spans: list[Span],
    contract_title: str,
    categories: list[str] = CATEGORIES,
    split: str = "train",
) -> list[dict]:
    """Build examples from chunks and gold spans.

    - For split == "train": skip any chunk with non-empty partial_spans.
    - For val/test: keep chunks with partial_spans and set "has_cut_span": True.
    - Emit one clause entry per deduplicated whole span.

    Each example has keys:
    prompt, response, contract_title, chunk_start, chunk_end, has_cut_span.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split: {split!r}")

    attached = attach_gold(chunks, spans)
    examples: list[dict] = []
    for ci, (c_start, c_end, chunk_text) in enumerate(chunks):
        whole_spans, partial_spans = attached[ci]
        has_cut_span = bool(partial_spans)

        if split == "train" and has_cut_span:
            continue

        clauses: list[dict[str, str]] = []
        seen_clauses: set[tuple[str, str, int, int]] = set()
        for cat, text, start, end in whole_spans:
            key = (cat, text, start, end)
            if key in seen_clauses:
                continue
            seen_clauses.add(key)
            clauses.append({"type": cat, "evidence": text})

        prompt = build_prompt(chunk_text, categories)
        response = build_response(clauses)
        examples.append({
            "prompt": prompt,
            "response": response,
            "contract_title": contract_title,
            "chunk_start": c_start,
            "chunk_end": c_end,
            "has_cut_span": has_cut_span,
        })
    return examples
