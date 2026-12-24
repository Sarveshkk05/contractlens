"""Category list and risk rules for ContractLens.

CATEGORIES: chosen from the Task 5 frequency table, spelled exactly as
parsed from CUAD questions. The model extracts clauses of these types.
RISK_RULES: category -> {"level": "low"/"medium"/"high", "reason": ...}.
Applied post-extraction; the model does not predict risk.
"""

CATEGORIES: list[str] = [
    "Governing Law",
    "Anti-Assignment",
    "Cap On Liability",
    "License Grant",
    "Audit Rights",
    "Termination For Convenience",
    "Renewal Term",
]

RISK_RULES: dict[str, dict[str, str]] = {
    "Governing Law": {
        "level": "low",
        "reason": "Informational, but sets which law and courts apply",
    },
    "Anti-Assignment": {
        "level": "medium",
        "reason": "Can block transferring the contract in a sale or merger",
    },
    "Cap On Liability": {
        "level": "medium",
        "reason": "Limits recovery if the other side fails",
    },
    "License Grant": {
        "level": "high",
        "reason": "Defines scope of rights and restrictions on use",
    },
    "Audit Rights": {
        "level": "medium",
        "reason": "Lets the other side inspect records, costing time and data exposure",
    },
    "Termination For Convenience": {
        "level": "medium",
        "reason": "Allows exit without cause, which affects planning and revenue",
    },
    "Renewal Term": {
        "level": "low",
        "reason": "Controls auto-renewal and notice timing",
    },
}
