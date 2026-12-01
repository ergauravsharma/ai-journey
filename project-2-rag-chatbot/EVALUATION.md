# Evaluation report: CloudDesk Support Chat (RAG)

How I measured whether the chatbot finds the right information, answers correctly, refuses what it doesn't know, and stays that way after changes.

**Week 6 of the 60-day plan (Days 26–30). Results from 30 Nov 2026.**

## Results at a glance

| Area | Metric | Score | What it means |
|---|---|---|---|
| Retrieval (Day 26) | Hit rate @1 | **89%** (16/18) | The best-matching chunk was the right one |
| | Hit rate @5 | **100%** (18/18) | The right chunk was always somewhere in what the LLM saw |
| | MRR | **0.93** | On average, the right chunk was ranked near the top |
| Answers (Day 27) | LLM judge: correct | **100%** (18/18) | Every answer contained the right fact |
| | Right source cited | **100%** (18/18) | The citation pointed at the document the fact lives in |
| | Exact match | 94% (17/18) | The one miss was wording only (see below) |
| Refusals (Day 28) | Refusal rate | **100%** (6/6) | Every out-of-scope question got "I don't have that information", with no made-up answers |
| Regression gate (Day 29) | All 6 metrics vs baseline | **PASS** | No metric dropped by more than 0.02 |

## The test set (`eval/golden_set.json`)

24 questions written by hand against the 3 source documents:
- **8 direct** questions, worded like the docs ("How long do I have to ask for a refund?")
- **10 paraphrased** questions, worded like real customers ("I bought the yearly plan last week. Can I still get my money back?")
- **6 out of scope**, which the docs can't answer (PayPal, phone number, student discounts…). One is a *near miss*: q21 asks about a Pro-plan uptime guarantee, when the docs only cover Enterprise.

Each in-scope question records the **fact the answer must contain** and the **document it lives in**, so retrieval and answers can both be checked automatically.

## How each part is measured

**Retrieval** (`eval_retrieval.py`): embed the question, take the top k chunks, and record the rank of the first chunk from the right document. Hit rate @k = share found in the top k. MRR = the average of 1/rank. Embedding calls only, so it's cheap to run any time.

**Answers** (`eval_answers.py`): run the real chatbot, then grade each answer two ways.
1. **Exact match:** is the golden fact in the answer, word for word? Free and repeatable, but strict about wording.
2. **LLM judge:** Gemini reads the question, the fact and the answer, and grades it correct, partially correct or incorrect, with a reason.

A **cascade** keeps cost down: the judge is only called when exact match fails. A full run took **16 calls instead of 30** (the free tier allows 20 a day).

**Refusals** (`eval_refusals.py`): ask the 6 out-of-scope questions and check that the bot refuses, and whether it still cited sources.

**Regression gate** (`regression.py`): collect the latest score for all 6 metrics, compare each with the accepted baseline (`eval/baseline.json`), and **exit with code 1** if any dropped by more than 0.02. That's ready to run in CI. The tolerance exists because LLM scores wobble a little between identical runs.

## What the numbers showed

**1. Two direct questions only found their answer at rank 3 (q01, q08).** "How long do I have to ask for a refund?" retrieves the chunk about *how* to request a refund above the one about *within 30 days*. For q08, the Free and Basic plans share one chunk. With k=5 the bot still answers correctly. The Day 29 demo showed the risk: **with k=1, hit@5 drops to 89% and the regression gate fails.** The fix is chunking, not search: split chunks by section heading, so each plan and each rule gets its own chunk.

**2. Exact match is too strict for paraphrased answers (q12).** The golden fact is "uninstall and reinstall", and the bot wrote "uninstall**ing** and reinstall**ing**". Same meaning, but the word-for-word check fails. The judge correctly marked it right. This is exactly why LLM judges are used. The fix belongs in the golden set (shorten the fact to "reinstall"), not the chatbot.

**3. The judge needed checking too.** On the first 3-question run it marked a complete answer "partially correct", because the answer also mentioned true exceptions. I rewrote the judge's instructions so extra correct caveats don't lower the grade. An LLM judge is a model like any other: it needs its own spot checks.

**4. Refusals were solid, including the near miss.** On q21 the bot said the Pro plan's uptime isn't documented, and correctly mentioned the Enterprise 99.9%. The automatic `cited_sources_anyway` flag fired there, but citing the Enterprise source was right: a **false alarm**. Automatic checks point at things to look at; a person decides.

## Engineering lessons from running evals on a free tier

- **Hidden retries spend quota.** The Gemini client in LangChain retries failed calls **6 times by default**, which used up a day's 20 calls during a burst of 503 errors. The eval now sets `max_retries=1` (one attempt; note that `0` means "use Google's default") and does its own visible retries with backoff.
- **No timeout means waiting forever.** The library's default timeout is `None`, and one run hung for 8 minutes when Google didn't answer. Calls now give up after 90 s and are retried like a 503.
- **Save as you go.** Results are written after every question. If the quota runs out, the run stops cleanly and prints the `--start` number to resume from tomorrow. `--report-all` combines the batches.

## Run it

From `project-2-rag-chatbot/`, with the virtual environment active:
```bash
python eval/eval_retrieval.py --k 5          # retrieval (embeddings only)
python eval/eval_answers.py --delay 4        # answers (~16 Gemini calls)
python eval/eval_refusals.py                 # refusals (6 calls)
python eval/eval_answers.py --report-all     # combine answer batches into one report
python eval/regression.py                    # compare everything with the baseline
python eval/regression.py --update-baseline  # accept new scores (only after checking they're right)
```

## What I'd do next

1. **Chunk by section heading** and re-run the eval: the goal is hit@1 = 100% (fixes q01 and q08).
2. **Grow the golden set** to ~50 questions, including multi-turn follow-ups ("what about the Pro plan?"), which today are only tested by hand.
3. **Use a different model family as the judge**, so the judge doesn't share the chatbot's blind spots, and measure how often the judge agrees with my own grading.
4. **Run `regression.py` in GitHub Actions** on every push that changes prompts, chunking or the model (Week 10).
