"""Shared prompt and response formatting for ContractLens.

Used by both dataset building (training) and generation (inference) so the
formats can never drift apart.
"""

import json

SYSTEM_MESSAGE = (
    "You are a contract analysis assistant. Your task is to read a chunk of a "
    "commercial contract and identify which of the listed clause types are "
    "present. For each clause type found, output the exact verbatim evidence "
    "text from the chunk. Respond with valid JSON only, no extra text."
)


def build_prompt(chunk: str, categories: list[str]) -> str:
    """Build the model input prompt from a contract chunk and target categories."""
    cat_list = "\n".join(f"- {c}" for c in categories)
    return (
        f"{SYSTEM_MESSAGE}\n\n"
        f"Target clause types:\n{cat_list}\n\n"
        f"Contract chunk:\n{chunk}\n\n"
        f'Output: {{"clauses": [{{"type": "<category>", "evidence": "<verbatim text>"}}]}}'
    )


def build_response(clauses: list[dict[str, str]]) -> str:
    """Serialize a list of clause dicts into the expected JSON response string.

    Each clause dict has keys "type" and "evidence". Empty list means no
    target clause found: {"clauses": []}.
    """
    return json.dumps({"clauses": clauses}, ensure_ascii=False)
