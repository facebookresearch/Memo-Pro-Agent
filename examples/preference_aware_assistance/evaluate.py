"""Supplementary synthetic post-gate evaluation; not MemProBench scores.

Run with --self-test, or pass a JSON list of independent decision cases.
The baseline is the existing gate's recorded boolean decision, supplied by
the caller. This policy never executes an external action.
"""
import argparse
import json
import math
import unittest
from pathlib import Path


def decide(case):
    """Return a recommendation or NO_REMINDER with reason and evidence IDs."""
    def abstain(reason):
        return {"decision": "NO_REMINDER", "reason": reason, "evidence": []}
    if case["gate_fire"] is not True:
        return abstain("gate_abstained")
    now = case["now"]
    if type(now) not in (float, int) or not math.isfinite(now):
        raise ValueError("invalid clock")
    evidence = case["evidence"]
    if not evidence:
        return abstain("missing_evidence")
    ids = []
    for item in evidence:
        end = item["end"]
        if (type(end) not in (float, int) or not math.isfinite(end)
                or end > now or item.get("revoked") is not False
                or not item.get("id")):
            return abstain("invalid_or_future_memory")
        if now - end > case["max_memory_age"]:
            return abstain("stale_memory")
        ids.append(item["id"])
    if case["interest"] not in case["allowed_interests"] or case["interest"] in case["blocked_interests"]:
        return abstain("preference_mismatch")
    if case["available"] is not True:
        return abstain("unavailable")
    cost, budget = case["cost_minor"], case["budget_minor"]
    if (type(cost) is not int or type(budget) is not int or min(cost, budget) < 0
            or case["currency"] != case["budget_currency"] or cost > budget):
        return abstain("budget_mismatch")
    if case["opportunity_id"] in case["dismissed"]:
        return abstain("dismissed")
    last = case["last_notification"]
    if last is not None and (last > now or now - last < case["cooldown"]):
        return abstain("cooldown")
    if case["actionable"] is not True:
        return abstain("not_actionable")
    return {"decision": "REMINDER", "reason": "eligible", "evidence": sorted(set(ids)),
            "opportunity_id": case["opportunity_id"], "external_action": "not_executed"}


def evaluate(cases):
    def scores(predictions):
        tp = sum(p and c["expected"] for p, c in zip(predictions, cases))
        fp = sum(p and not c["expected"] for p, c in zip(predictions, cases))
        fn = sum(not p and c["expected"] for p, c in zip(predictions, cases))
        tn = len(cases) - tp - fp - fn
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "false_intervention_rate": fp / (fp + tn) if fp + tn else None}
    if not cases or any(type(c["expected"]) is not bool or type(c["gate_fire"]) is not bool for c in cases):
        raise ValueError("cases require boolean gate_fire and expected labels")
    decisions = [decide(c) for c in cases]
    return {"evaluation": "supplementary_post_gate", "count": len(cases),
            "recorded_gate_baseline": scores([c["gate_fire"] for c in cases]),
            "constrained_policy": scores([d["decision"] == "REMINDER" for d in decisions]),
            "decisions": decisions}


def synthetic_cases():
    base = dict(now=1000, gate_fire=True, evidence=[dict(id="m1", end=900, revoked=False)],
                max_memory_age=200, interest="cinema", allowed_interests=["cinema"],
                blocked_interests=[], available=True, cost_minor=1000, budget_minor=2000,
                currency="USD", budget_currency="USD", opportunity_id="movie",
                dismissed=[], last_notification=None, cooldown=60, actionable=True, expected=True)
    return [base, *[dict(base, expected=False, **patch) for patch in (
        {"cost_minor": 3000}, {"dismissed": ["movie"]}, {"last_notification": 990},
        {"blocked_interests": ["cinema"]}, {"available": False},
        {"evidence": [dict(id="m2", end=1001, revoked=False)]},
        {"evidence": [dict(id="m2", end=900, revoked=True)]},
        {"evidence": [dict(id="m2", end=10, revoked=False)]},
        {"actionable": False}, {"gate_fire": False}, {"evidence": []})]]


class Tests(unittest.TestCase):
    def test_synthetic(self):
        r = evaluate(synthetic_cases())
        self.assertEqual(r["constrained_policy"]["fp"], 0)
        self.assertEqual(r["constrained_policy"]["tp"], 1)
        self.assertEqual(r["recorded_gate_baseline"]["fp"], 10)

    def test_currency(self):
        self.assertEqual(decide(dict(synthetic_cases()[0], currency="EUR"))["decision"], "NO_REMINDER")

    def test_evidence(self):
        self.assertEqual(decide(synthetic_cases()[0])["evidence"], ["m1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        unittest.main(argv=["evaluate"], exit=True)
    print(json.dumps(evaluate(json.loads(args.cases.read_text()) if args.cases else synthetic_cases()), indent=2))
