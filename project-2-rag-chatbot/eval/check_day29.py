"""
Day 29 — Offline check for the find_regressions() exercise.

No API key needed: this only tests your comparison function.

Run from the project-2-rag-chatbot folder:
    python eval/check_day29.py

Keep editing find_regressions() in regression.py until this prints PASS.
"""

import sys
from pathlib import Path

# Make regression.py importable no matter which folder you run this from
sys.path.insert(0, str(Path(__file__).resolve().parent))

from regression import find_regressions

BASE = {"retrieval.mrr": 0.93, "retrieval.hit_rate_at_k": 1.0, "refusals.refusal_rate": 1.0}

# Each case: (what it tests, current scores, tolerance, expected answer)
CASES = [
    ("nothing changed", dict(BASE), 0.02, []),
    ("small wobble inside tolerance", {**BASE, "retrieval.mrr": 0.92}, 0.02, []),
    ("real drop", {**BASE, "retrieval.hit_rate_at_k": 0.89}, 0.02, ["retrieval.hit_rate_at_k"]),
    ("improvement is not a regression", {**BASE, "retrieval.mrr": 0.99}, 0.02, []),
    ("two drops, in baseline order",
     {**BASE, "retrieval.mrr": 0.50, "refusals.refusal_rate": 0.83}, 0.02,
     ["retrieval.mrr", "refusals.refusal_rate"]),
    ("missing metric = no data, skip it",
     {"retrieval.mrr": 0.93, "retrieval.hit_rate_at_k": 1.0}, 0.02, []),
    ("new metric not in baseline, skip it", {**BASE, "answers.judge_correct": 0.10}, 0.02, []),
    ("bigger tolerance forgives the same drop", {**BASE, "retrieval.mrr": 0.89}, 0.05, []),
]


def main():
    failures = 0

    for label, current, tolerance, expected in CASES:
        try:
            got = find_regressions(current, BASE, tolerance)
        except NotImplementedError:
            print("NOT STARTED: find_regressions() still raises NotImplementedError.")
            print("Open eval/regression.py, write the function, delete the raise line.")
            sys.exit(1)

        if got == expected:
            print(f"ok    {label}")
        else:
            print(f"FAIL  {label}: expected {expected}, got {got!r}")
            failures += 1

    print("\nPASS" if failures == 0 else f"\n{failures} check(s) failed. Keep going!")
    sys.exit(0 if failures == 0 else 1)


if __name__ == "__main__":
    main()
