"""Extract gold clause spans from CUAD QA lists."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from schema import CATEGORIES


def get_gold_spans(qa_list: list[dict], categories: list[str] = CATEGORIES) -> list[tuple[str, str, int, int]]:
    """Return (category, text, start, end) for answers in target categories.

    Only spans whose category matches one of `categories` are included.
    Deduplicates identical (category, text, start, end) tuples.
    Skips qa entries with empty answers (is_impossible == true).
    """
    cat_set = set(categories)
    seen = set()
    spans = []
    for qa in qa_list:
        question = qa["question"]
        m = re.search(r'related to "([^"]+)"', question)
        if not m:
            continue
        cat = m.group(1)
        if cat not in cat_set:
            continue
        for ans in qa["answers"]:
            text = ans["text"]
            start = ans["answer_start"]
            end = start + len(text)
            key = (cat, text, start, end)
            if key not in seen:
                seen.add(key)
                spans.append(key)
    return spans
