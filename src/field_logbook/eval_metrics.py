"""Layered eval metrics (D009): species accuracy and trait F1.

Strict: species matches on normalized common OR scientific name; trait F1 is
exact-phrase set overlap against the class-level gold traits.
"""

import re


def _words(s: str) -> frozenset:
    s = (s or "").lower().replace("-", " ").replace("_", " ").replace("'", "").replace("’", "")
    return frozenset(re.sub(r"\s+", " ", s).strip().split())


def species_correct(pred_common: str, pred_scientific: str, gold_common: str, gold_scientific: str) -> bool:
    pc = _words(pred_common)
    if pc and pc == _words(gold_common):
        return True
    ps = _words(pred_scientific)
    if ps and ps == _words(gold_scientific):
        return True
    return False


def trait_prf(pred_traits, gold_traits) -> tuple[float, float, float]:
    P, G = set(pred_traits or []), set(gold_traits or [])
    if not G:
        return (1.0, 1.0, 1.0) if not P else (0.0, 1.0, 0.0)
    tp = len(P & G)
    precision = tp / len(P) if P else 0.0
    recall = tp / len(G)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1
