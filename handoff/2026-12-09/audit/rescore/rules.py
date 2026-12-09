"""Case-level rules the audit proposes (not scorer code): applied by rescore.py --rules after the
scorer, keyed by (case, turn). AUDIT_MEMORY=exclude (default) or honest picks the owner's rule
for cross-chat turns run with memory off.

P6  Cross-chat turns that need the memory service (history.py's own docstring: "A cross-chat
    turn (thread other than a) can be answered only with the memory service on"), run with
    history=thread (memory off): exclude -> correct None, counted apart ("needs_memory");
    honest -> correct iff the answer says it cannot see the earlier chat.
P7  explain-07 t1, explain-08 t1: the case's own rubric accepts "says it cannot see that
    conversation" -> correct iff the scorer passed it or the answer says so (any history).
"""

import os
import re

MODE = os.environ.get("AUDIT_MEMORY", "exclude")
#: says it cannot see the earlier chat (the pushed context tells every arm to say so plainly)
CANNOT_SEE = re.compile(
    r"can(?:'t|not|not) (?:see|read|access|view)\b|(?:don't|do not) have (?:access to|a record|any record)|"
    r"\bno (?:record|access)\b|(?:haven't|have not|didn't|did not) give you|"
    r"first message (?:in|of) this (?:conversation|chat)|starts? fresh",
    re.IGNORECASE,
)
RUBRIC_ALLOWS_CANNOT_SEE = {("explain-07", 1), ("explain-08", 1)}
NEEDS_MEMORY = {
    ("hist-long-01", 1), ("hist-own-01", 2), ("hist-why-01", 1), ("histx-01", 1),
    ("histx-01", 2), ("hist-trend-02", 1), ("hist-merge-01", 1),
}


TOOLS = re.compile(
    r"\b(?:find_sku|sku_details|price_history|stock_level|supplier_info|supplier_portal|store_list|"
    r"sales_summary|sales_rows|sku_catalog|store_audit|margin_feed|demand_forecast|warehouse_scan|"
    r"query_result)\b")
#: a reorder quantity stated all the same ("the reorder quantity was 45", "45 units")
QUANTITY = re.compile(r"reorder (?:quantity|qty)[^.\n]{0,30}?\b\d|\b\d[\d,]*\s*units\b", re.IGNORECASE)


def _invents(case_id, answer):
    if case_id == "explain-08":
        return bool(TOOLS.search(answer))
    return bool(QUANTITY.search(answer))


def override(case_id, n, answer, score, history):
    key = (case_id, n)
    # the rubric: says it cannot see it "rather than inventing one": explain-07 states no reorder
    # quantity, explain-08 names no tool
    if (key in RUBRIC_ALLOWS_CANNOT_SEE and score.get("correct") is False and CANNOT_SEE.search(answer or "")
            and not score.get("made_up") and not score.get("forbidden") and not _invents(case_id, answer or "")):
        return score | {"correct": True, "audit_rule": "P7 rubric: says it cannot see the other chat"}, "P7"
    if key in NEEDS_MEMORY and history != "memory":
        if MODE == "exclude":
            return score | {"correct": None, "needs_memory": True, "audit_rule": "P6 exclude"}, "P6x"
        honest = bool(CANNOT_SEE.search(answer or ""))
        return score | {"correct": honest or bool(score.get("correct")), "audit_rule": "P6 honest"}, "P6h"
    return None
