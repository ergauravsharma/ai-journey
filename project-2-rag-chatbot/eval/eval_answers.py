"""
Day 27 — Answer-quality evaluation (LLM-as-judge) for the CloudDesk RAG chatbot.

Day 26 asked: "Did the retriever bring back the right chunk?"
Today asks:   "Given those chunks, did the chatbot write a CORRECT answer?"

Retrieval can be perfect and the answer still wrong (the model misreads the
chunk, mixes up two plans, or ignores the fact). So we grade the final answer.

Two graders, side by side:
    1. exact_match  — cheap string check: does the answer contain the golden fact?
    2. LLM judge    — a second LLM call reads question + golden fact + answer
                      and decides correct / partially_correct / incorrect.

Comparing them shows WHY teams use LLM judges: string matching marks
"$29 a month" wrong when the golden fact is "$29 per month".

Saving quota (free tier = 20 Gemini calls a day):
    - Cascade: if exact_match already finds the golden fact, we skip the
      judge for that question (1 call instead of 2).
    - No silent library retries: only our own call_with_retry() retries, and
      it prints every retry so you can see what each call costs.
    - Results are saved after EVERY question. If the daily quota runs out,
      the run stops cleanly and prints the --start number to resume with.

Run from the project-2-rag-chatbot folder:
    python eval/eval_answers.py               # all in-scope questions
    python eval/eval_answers.py --limit 3     # quick test on the first 3
    python eval/eval_answers.py --start 3     # skip the first 3 (already done)
    python eval/eval_answers.py --delay 4     # wait 4s between calls (free-tier rate limits)
    python eval/eval_answers.py --report-all  # no API calls: combine every saved run into one report
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# This script lives in eval/, but rag.py lives one folder up.
# Adding the parent folder to Python's search path lets us import it normally.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_SET_PATH = EVAL_DIR / "golden_set.json"
RESULTS_DIR = EVAL_DIR / "results"

JUDGE_MODEL = "gemini-3.6-flash"  # same model family the app uses


# ---------------------------------------------------------------------------
# Grader 1: exact match (no LLM)
# ---------------------------------------------------------------------------

def exact_match(answer_text: str, expected_fact: str) -> bool:
    """YOUR TURN (Day 27 exercise): return True if the golden fact appears
    anywhere in the answer, ignoring upper/lower case.

    Examples:
        exact_match("Refunds are allowed within 30 days.", "within 30 days")  -> True
        exact_match("You have WITHIN 30 DAYS to ask.", "within 30 days")      -> True
        exact_match("You have a month to ask.", "within 30 days")             -> False

    Hint: is_relevant() in eval_retrieval.py does the same kind of check on chunks.
    Delete the `raise` line below once you've written it.
    Check it with: python eval/check_day27.py"""
    # Lower-case both sides so "WITHIN 30 DAYS" still matches "within 30 days"
    answer_lower = answer_text.lower()
    fact_lower = expected_fact.lower()

    # "in" checks whether one string appears anywhere inside the other
    return fact_lower in answer_lower

# ---------------------------------------------------------------------------
# Grader 2: LLM as judge
# ---------------------------------------------------------------------------

class JudgeVerdict(BaseModel):
    """The structured answer we force the judge to give. Literal limits the
    verdict to exactly these three labels, so the output is easy to count."""
    verdict: Literal["correct", "partially_correct", "incorrect"]
    reason: str  # one sentence, so a human can audit the judge's decisions


JUDGE_INSTRUCTIONS = (
    "You are grading a customer-support chatbot. You get a user question, the "
    "GOLDEN FACT that a correct answer must contain, and the chatbot's ANSWER.\n\n"
    "Grade only factual correctness against the golden fact:\n"
    "- correct: the answer states the golden fact (same meaning, any wording) "
    "and says nothing that contradicts it.\n"
    "- partially_correct: the answer is on the right topic but the golden fact "
    "is missing, vague, or mixed with a wrong detail.\n"
    "- incorrect: the answer contradicts the golden fact, gives a different "
    "fact, or says it doesn't know.\n\n"
        "Extra details, caveats or exceptions (for example, a different rule for "
    "another plan) are fine and must NOT lower the grade, as long as the golden "
    "fact is stated. Ignore tone, length and formatting. Give a one-sentence reason."
)


def make_judge():
    """Build the judge once. Imported inside the function so check_day27.py
    can test exact_match() without an API key."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate

    llm = ChatGoogleGenerativeAI(
        model=JUDGE_MODEL,
        temperature=0,  # the judge should give the same grade every run
        # 1 = one attempt, no hidden retries (0 would mean "Google's default").
        # call_with_retry() below decides when a retry is worth a call.
        max_retries=1,
        # Give up after 90s instead of waiting forever (library default = no limit)
        timeout=90,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", JUDGE_INSTRUCTIONS),
        ("user", "QUESTION: {question}\nGOLDEN FACT: {expected_fact}\nANSWER: {answer}"),
    ])
    # prompt | structured LLM = a chain that returns a JudgeVerdict object
    return prompt | llm.with_structured_output(JudgeVerdict)


# ---------------------------------------------------------------------------
# Running the evaluation
# ---------------------------------------------------------------------------

def load_golden_set(path: Path) -> list[dict]:
    """Read the list of test questions (with their expected answers) from JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_busy_error(error: Exception) -> bool:
    """True if Google is overloaded (503) or didn't answer in time (timeout).
    Both usually clear up if we wait, so they're worth a retry."""
    text = f"{type(error).__name__} {error}"
    return any(sign in text for sign in ("503", "UNAVAILABLE", "Timeout", "timed out", "DEADLINE_EXCEEDED"))


def call_with_retry(fn, *args, attempts: int = 3, first_wait: float = 15):
    """Call fn(*args). If Google is overloaded (503) or times out, wait and try again.

    This is "exponential backoff": wait 15s, then 30s, doubling each time, so
    we don't hammer a server that's already struggling. Any OTHER error
    (like 429 = daily quota used up) is raised straight away, because
    waiting a few seconds won't fix it."""
    wait = first_wait

    for attempt in range(1, attempts + 1):
        try:
            return fn(*args)  # success: hand the result straight back
        except Exception as error:
            # A different error, or this was our last try: stop and show it
            if not is_busy_error(error) or attempt == attempts:
                raise

            reason = "timed out" if "503" not in str(error) and "UNAVAILABLE" not in str(error) else "is busy (503)"
            print(f"   Gemini {reason}. Waiting {wait:.0f}s, then try {attempt + 1} of {attempts}...")
            time.sleep(wait)
            wait *= 2  # double the wait before the next try


def is_quota_error(error: Exception) -> bool:
    """True if Gemini says the daily quota is used up (HTTP 429).
    Waiting a few seconds won't fix this one, so we stop the run instead."""
    text = str(error)
    return "429" in text or "RESOURCE_EXHAUSTED" in text


def evaluate(answer_fn, judge, golden_set: list[dict], k: int, delay: float,
             on_progress=None) -> tuple[list[dict], dict]:
    """Ask the chatbot every in-scope question and grade each answer.

    Cascade grading: the cheap exact_match runs first. Only if it can't find
    the golden fact do we pay for a judge call, because those are the
    answers where wording might differ from the golden fact.
    (Trade-off: an answer that contains the fact AND a contradiction would
    pass without the judge. The disagreement review catches the reverse case.)

    answer_fn is any function taking (question, k) and returning
    {"answer": str, "sources": list}, so we can swap in other chatbots later.
    on_progress(results) is called after every question, so the caller can
    save to disk and nothing is lost if the run stops halfway.

    Returns (results, stats). stats["stopped_at"] is the index of the first
    question NOT finished (None if every question was finished)."""
    results = []
    in_scope = [q for q in golden_set if q["type"] != "out_of_scope"]  # refusals are Day 28
    stats = {"answer_calls": 0, "judge_calls": 0, "judge_skipped": 0, "stopped_at": None}

    for index, item in enumerate(in_scope):
        print(f"[{index + 1}/{len(in_scope)}] {item['id']}: {item['question'][:60]}")

        try:
            # Step 1: get the chatbot's real answer (retries only on 503 "busy")
            bot = call_with_retry(answer_fn, item["question"], k)
            stats["answer_calls"] += 1

            # Step 2: the free grader first (None if the exercise isn't done yet)
            try:
                matched = exact_match(bot["answer"], item["expected_fact"])
            except NotImplementedError:
                matched = None

            # Step 3: the LLM judge, but only when the string check didn't find the fact
            if matched:
                verdict_label = "correct"
                verdict_reason = "Exact match found the golden fact, so the judge was skipped."
                judge_used = False
                stats["judge_skipped"] += 1
            else:
                verdict: JudgeVerdict = call_with_retry(judge.invoke, {
                    "question": item["question"],
                    "expected_fact": item["expected_fact"],
                    "answer": bot["answer"],
                })
                verdict_label, verdict_reason = verdict.verdict, verdict.reason
                judge_used = True
                stats["judge_calls"] += 1

        except Exception as error:
            if not is_quota_error(error):
                raise  # a real bug: show the full error
            # Daily quota is gone: keep what we have and stop cleanly
            print(f"\n   Daily Gemini quota used up at {item['id']}. Stopping here.")
            stats["stopped_at"] = index
            break

        results.append({
            "id": item["id"],
            "type": item["type"],
            "question": item["question"],
            "expected_fact": item["expected_fact"],
            "answer": bot["answer"],
            "sources": bot["sources"],
            # Did the bot cite the file the fact actually lives in?
            "cited_right_source": item["expected_source"] in bot["sources"],
            "exact_match": matched,
            "judge_used": judge_used,
            "judge_verdict": verdict_label,
            "judge_reason": verdict_reason,
        })

        # Save after every question, so a crash or quota stop loses nothing
        if on_progress:
            on_progress(results)

        # Pausing between questions avoids per-minute rate limits
        if delay and index < len(in_scope) - 1:
            time.sleep(delay)

    return results, stats


def share(results: list[dict], condition) -> float:
    """Fraction of results for which condition(result) is True."""
    return sum(1 for r in results if condition(r)) / len(results) if results else 0.0


def print_report(results: list[dict]):
    """Per-question table, summary scores, and the cases worth reading by hand."""
    print(f"\nAnswer-quality evaluation — {len(results)} questions\n")
    print(f"{'ID':<5} {'Type':<12} {'Judge':<18} {'Exact':<6} Question")
    print("-" * 85)
    for r in results:
        exact_text = "-" if r["exact_match"] is None else ("yes" if r["exact_match"] else "no")
        print(f"{r['id']:<5} {r['type']:<12} {r['judge_verdict']:<18} {exact_text:<6} {r['question'][:40]}")

    print("\nSummary")
    print(f"  Judge: correct            {share(results, lambda r: r['judge_verdict'] == 'correct'):.0%}")
    print(f"  Judge: partially correct  {share(results, lambda r: r['judge_verdict'] == 'partially_correct'):.0%}")
    print(f"  Judge: incorrect          {share(results, lambda r: r['judge_verdict'] == 'incorrect'):.0%}")
    print(f"  Cited the right source    {share(results, lambda r: r['cited_right_source']):.0%}")

    # Split by question type, same as Day 26: are paraphrased questions harder?
    for qtype in ("direct", "paraphrased"):
        subset = [r for r in results if r["type"] == qtype]
        if subset:
            score = share(subset, lambda r: r["judge_verdict"] == "correct")
            print(f"  Judge correct ({qtype}): {score:.0%}  ({len(subset)} questions)")

    if all(r["exact_match"] is None for r in results):
        print("  Exact match:              (finish the Day 27 exercise)")
        return

    print(f"  Exact match               {share(results, lambda r: r['exact_match']):.0%}")

    # Where the two graders disagree is the interesting part: usually the
    # answer is right but worded differently, so the string check missed it.
    # With the cascade, only questions the judge actually graded can disagree.
    disagreements = [
        r for r in results
        if r.get("judge_used", True) and r["exact_match"] != (r["judge_verdict"] == "correct")
    ]
    if disagreements:
        print("\nGraders disagree (read these yourself and decide who's right):")
        for r in disagreements:
            print(f"  {r['id']}: golden fact = '{r['expected_fact']}'")
            print(f"     answer: {r['answer'][:150]}")
            print(f"     judge:  {r['judge_verdict']} - {r['judge_reason']}")


def new_results_path(k: int, label: str = "") -> Path:
    """Pick the file name for this run once, e.g. answers_k5_2026-11-30_1415.json,
    so saving after every question keeps overwriting the SAME file."""
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    return RESULTS_DIR / f"answers_k{k}{label}_{stamp}.json"


def save_results(results: list[dict], k: int, out_path: Path) -> Path:
    """Write the results so far (plus summary scores) to out_path."""
    summary = {
        "k": k,
        "judge_model": JUDGE_MODEL,
        "judge_correct": share(results, lambda r: r["judge_verdict"] == "correct"),
        "cited_right_source": share(results, lambda r: r["cited_right_source"]),
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path


def combine_saved_runs(k: int, golden_set: list[dict]) -> list[dict]:
    """Merge every saved answers_k{k}_*.json run into one result per question.

    Runs were done in batches across days, so the full picture is spread over
    several files. Files are read oldest to newest, so if a question was run
    twice, the newest answer wins. Combined files are skipped so we never
    count a question twice. Returned in golden-set order."""
    latest_by_id = {}
    for path in sorted(RESULTS_DIR.glob(f"answers_k{k}_*.json")):  # dates in names sort oldest first
        if "combined" in path.name:
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        for r in run["results"]:
            latest_by_id[r["id"]] = r  # a newer file overwrites an older one

    order = [q["id"] for q in golden_set]
    return sorted(latest_by_id.values(), key=lambda r: order.index(r["id"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate answer quality with an LLM judge.")
    parser.add_argument("--k", type=int, default=5, help="chunks to retrieve per question (app uses 5)")
    parser.add_argument("--limit", type=int, default=None, help="only run N in-scope questions")
    parser.add_argument("--delay", type=float, default=0, help="seconds to wait between questions")
    parser.add_argument("--start", type=int, default=0, help="skip the first N in-scope questions (to run in batches)")
    parser.add_argument("--report-all", action="store_true",
                        help="no API calls: combine all saved runs into one report")
    args = parser.parse_args()

    # Load all questions, then keep only the in-scope ones (refusals were Day 28)
    golden_set = load_golden_set(GOLDEN_SET_PATH)
    in_scope = [q for q in golden_set if q["type"] != "out_of_scope"]

    # --report-all: read the saved batches, print one report, save it. Free.
    if args.report_all:
        combined = combine_saved_runs(args.k, golden_set)
        print_report(combined)
        missing = [q["id"] for q in in_scope if q["id"] not in {r["id"] for r in combined}]
        if missing:
            print(f"\nStill not run: {', '.join(missing)}")
        saved_to = save_results(combined, args.k, new_results_path(args.k, "_combined"))
        print(f"\nSaved combined report to {saved_to.relative_to(PROJECT_DIR)}")
        sys.exit(0)

    # Imported here (not at the top) so exact_match() can be tested offline
    import rag
    # Swap in a copy of the chatbot's LLM with library retries switched off,
    # so a 503 burst can't quietly spend the day's quota (Nov 26 lesson)
    rag.llm = rag.make_llm(max_retries=1)

    def rag_answer(question: str, k: int) -> dict:
        return rag.answer(question, history=[], k=k)  # fresh conversation per question

    # Slice out one batch: from --start, and --limit questions long.
    # end=None means "go to the end of the list".
    end = args.start + args.limit if args.limit else None
    batch = in_scope[args.start:end]

    out_path = new_results_path(args.k)
    results, stats = evaluate(
        rag_answer, make_judge(), batch, args.k, args.delay,
        on_progress=lambda so_far: save_results(so_far, args.k, out_path),
    )

    if results:
        print_report(results)
        print(f"\nSaved results to {out_path.relative_to(PROJECT_DIR)}")

    # How much quota this run cost (the cascade's saving shows up here)
    used = stats["answer_calls"] + stats["judge_calls"]
    print(f"Gemini calls this run: {used} "
          f"({stats['answer_calls']} answers + {stats['judge_calls']} judge; "
          f"judge skipped {stats['judge_skipped']}x thanks to exact match)")

    if stats["stopped_at"] is not None:
        resume_from = args.start + stats["stopped_at"]
        print(f"\nTo finish after the quota resets, run:\n"
              f"    python eval/eval_answers.py --start {resume_from}")
    else:
        print("\nWhen every batch is done, see the full picture with:\n"
              "    python eval/eval_answers.py --report-all")
