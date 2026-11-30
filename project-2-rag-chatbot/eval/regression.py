"""
Day 29 — Regression check: did my last change make the chatbot worse?

Days 26–28 built three separate evals:
    Day 26  eval_retrieval.py  -> did search find the right chunk?   (hit@1, hit@k, MRR)
    Day 27  eval_answers.py    -> was the final answer correct?      (judge correct, right source)
    Day 28  eval_refusals.py   -> did it refuse out-of-scope asks?   (refusal rate)

Running them one by one and remembering last week's numbers doesn't scale.
A regression check does it for you:
    1. Collect the latest score for every metric from eval/results/
    2. Compare each one with the BASELINE: the scores you last accepted as "good"
    3. Fail loudly if any metric dropped by more than a small tolerance

The tolerance matters because LLM scores wobble between runs even when
nothing changed (gemini-3.6-flash ignores temperature, see Day 27), so
"0.93 -> 0.92" is noise, but "1.00 -> 0.89" is a real problem.

The script exits with code 1 on a regression, so later (Week 10) GitHub
Actions can run it automatically and block a bad change.

Run from the project-2-rag-chatbot folder:
    python eval/regression.py                    # compare latest saved scores with the baseline
    python eval/regression.py --run-retrieval    # re-run the retrieval eval first (embeddings only, cheap)
    python eval/regression.py --update-baseline  # accept the current scores as the new baseline
    python eval/regression.py --tolerance 0.05   # allow bigger wobble (default 0.02 = 2 points)
    python eval/regression.py --run-retrieval --k 1   # "what if we cut k to 1?" -> should FAIL
"""

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_DIR = EVAL_DIR.parent
RESULTS_DIR = EVAL_DIR / "results"
BASELINE_PATH = EVAL_DIR / "baseline.json"

# Every metric we track: (name, which saved files it comes from, key inside that file).
# All of them are "higher is better", which keeps the comparison simple.
# {k} is filled in with --k, so we compare the app's real setting (k=5),
# not an experiment like the Day 26 k=3 run.
METRICS = [
    ("retrieval.hit_rate_at_1", "retrieval_k{k}_*.json", "hit_rate_at_1"),
    ("retrieval.hit_rate_at_k", "retrieval_k{k}_*.json", "hit_rate_at_k"),
    ("retrieval.mrr", "retrieval_k{k}_*.json", "mrr"),
    # Answers come from the --report-all file, which combines all Day 27 batches
    ("answers.judge_correct", "answers_k*_combined_*.json", "judge_correct"),
    ("answers.cited_right_source", "answers_k*_combined_*.json", "cited_right_source"),
    ("refusals.refusal_rate", "refusals_k*_*.json", "refusal_rate"),
]

# Saved files end with a timestamp like 2026-11-25_1237.json
STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{4})\.json$")


# ---------------------------------------------------------------------------
# The core idea: compare two sets of scores
# ---------------------------------------------------------------------------

def find_regressions(current: dict, baseline: dict, tolerance: float) -> list[str]:
    """YOUR TURN (Day 29 exercise): return the names of the metrics that got
    WORSE by more than `tolerance`, in the order they appear in `baseline`.

    current and baseline are dicts of metric name -> score between 0 and 1, e.g.
        baseline = {"retrieval.mrr": 0.93, "refusals.refusal_rate": 1.0}
        current  = {"retrieval.mrr": 0.80, "refusals.refusal_rate": 1.0}
        find_regressions(current, baseline, 0.02)  -> ["retrieval.mrr"]

    Rules:
        - A metric regressed if   current score < baseline score - tolerance
        - Small drops (within tolerance) and improvements are NOT regressions
        - If a metric is in baseline but missing from current (no data yet),
          skip it: we can't say it got worse
        - Metrics only in current (new, not in baseline yet) are skipped too

    Check it with: python eval/check_day29.py"""
    regressions = []

    # Walk the BASELINE (not current), so the result keeps the baseline's
    # order and metrics that are new in `current` are ignored automatically
    for name, base_score in baseline.items():
        # No data for this metric right now (e.g. Day 27 not run yet): we
        # can't say it got worse, so skip it rather than call it a failure
        if name not in current:
            continue

        # The lowest score that still counts as "same as before". Anything
        # below it is a real drop, not normal LLM wobble.
        # e.g. baseline 0.93, tolerance 0.02 -> floor 0.91: 0.92 ok, 0.89 regression
        floor = base_score - tolerance
        if current[name] < floor:
            regressions.append(name)

    return regressions


# ---------------------------------------------------------------------------
# Collecting the scores
# ---------------------------------------------------------------------------

def latest_file(pattern: str) -> Path | None:
    """Newest saved results file matching pattern, judged by the timestamp in
    its name (not the file's modified time, which changes on git checkout).
    Returns None if that eval has never been saved."""
    files = [p for p in RESULTS_DIR.glob(pattern) if STAMP.search(p.name)]
    if not files:
        return None
    # The timestamp is "YYYY-MM-DD_HHMM", so sorting it as text sorts by time
    return max(files, key=lambda p: STAMP.search(p.name).group(1))


def collect_current_scores(k: int) -> tuple[dict, dict]:
    """Read the latest score for every metric in METRICS, using retrieval runs done with k chunks.

    Returns (scores, sources): scores maps metric -> number, sources maps
    metric -> the file it was read from (so the report shows where each
    number came from, and which k it was run with)."""
    scores, sources = {}, {}
    for name, pattern, key in METRICS:
        path = latest_file(pattern.format(k=k))
        if path is None:
            continue  # this eval hasn't been run yet: "no data"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get(key) is not None:
            scores[name] = data[key]
            sources[name] = path.name
    return scores, sources


def load_baseline() -> dict | None:
    """The scores accepted last time, or None if there's no baseline yet."""
    if not BASELINE_PATH.exists():
        return None
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def save_baseline(scores: dict, sources: dict):
    """Accept the current scores as the new "known good" baseline."""
    baseline = {
        "accepted_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "metrics": scores,
        "sources": sources,  # which result files these numbers came from
    }
    BASELINE_PATH.write_text(json.dumps(baseline, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(current: dict, sources: dict, baseline: dict, regressions: list[str]):
    """One row per metric: baseline, now, change, and a status word."""
    base_scores = baseline["metrics"]
    print(f"\nRegression check against baseline from {baseline['accepted_on']}\n")
    print(f"{'Metric':<28} {'Baseline':>8} {'Now':>8} {'Change':>8}  {'Status':<11} From")
    print("-" * 100)

    for name, _, _ in METRICS:
        base = base_scores.get(name)
        now = current.get(name)

        if now is None:
            status = "no data"   # eval never run (e.g. Day 27 combined report)
        elif base is None:
            status = "new"       # has data now, but wasn't in the baseline
        elif name in regressions:
            status = "REGRESSION"
        else:
            status = "ok"

        base_text = "-" if base is None else f"{base:.2f}"
        now_text = "-" if now is None else f"{now:.2f}"
        change_text = "-" if base is None or now is None else f"{now - base:+.2f}"
        print(f"{name:<28} {base_text:>8} {now_text:>8} {change_text:>8}  {status:<11} {sources.get(name, '')}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the latest eval scores with the accepted baseline.")
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="how far a score may drop before it counts as a regression (default 0.02)")
    parser.add_argument("--run-retrieval", action="store_true",
                        help="re-run the retrieval eval first (embedding calls only, no chat quota)")
    parser.add_argument("--k", type=int, default=5,
                        help="which retrieval k to check (app uses 5); try --run-retrieval --k 1 to see a regression")
    parser.add_argument("--update-baseline", action="store_true",
                        help="accept the current scores as the new baseline")
    args = parser.parse_args()

    # Optional: get a fresh retrieval score. We run the Day 26 script as its
    # own process, exactly as you would by hand, so nothing is duplicated here.
    if args.run_retrieval:
        print(f"Running the retrieval eval (k={args.k})...")
        subprocess.run([sys.executable, str(EVAL_DIR / "eval_retrieval.py"), "--k", str(args.k)],
                       cwd=PROJECT_DIR, check=True)

    current, sources = collect_current_scores(args.k)
    if not current:
        print("No saved results in eval/results/ yet. Run the Day 26–28 evals first.")
        sys.exit(1)

    baseline = load_baseline()

    # --update-baseline: accept today's scores (do this only after you've
    # checked a change is really an improvement, or a drop you're OK with)
    if args.update_baseline:
        if baseline:
            dropped = find_regressions(current, baseline["metrics"], args.tolerance)
            if dropped:
                print(f"Note: accepting LOWER scores for {', '.join(dropped)}. Make sure that's on purpose.")
        save_baseline(current, sources)
        print(f"Baseline saved to {BASELINE_PATH.relative_to(PROJECT_DIR)} with {len(current)} metrics.")
        sys.exit(0)

    if baseline is None:
        print("No baseline yet. Accept the current scores first with:\n"
              "    python eval/regression.py --update-baseline")
        sys.exit(1)

    regressions = find_regressions(current, baseline["metrics"], args.tolerance)
    print_report(current, sources, baseline, regressions)

    # Exit code 1 = failed: a CI pipeline treats that as "block this change"
    if regressions:
        print(f"\nFAIL: {len(regressions)} metric(s) dropped by more than {args.tolerance:.2f}: "
              f"{', '.join(regressions)}")
        sys.exit(1)
    print(f"\nPASS: no metric dropped by more than {args.tolerance:.2f}")
