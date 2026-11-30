# AI Journey — Concepts Log

One concept per entry: **what it is**, **why it matters**, **example**. Review before starting the next day.

---

## Day 1 — Toolchain

**Git workflow**
- *Definition*: Git tracks changes to your code over time. Three core commands move a change from your laptop to GitHub.
- *Why it matters*: gives you version history and lets you undo mistakes, and is how every real software team collaborates.
- *Example*:git add hello.py # stage the file (mark it ready to save)
git commit -m "message" # save a snapshot locally, with a description
git push # upload that snapshot to GitHub


---

## Day 2 — Python refresh

**Virtual environment (venv)**
- *Definition*: an isolated copy of Python + packages, separate from your system-wide Python install.
- *Why it matters*: different projects often need different (conflicting) versions of the same package. A venv keeps them from interfering with each other.
- *Example*:
python -m venv venv # create it (once per project)
venv\Scripts\activate # turn it on (every time you work on the project)

  You know it's active when your terminal prompt shows `(venv)` at the start.

**Type hints**
- *Definition*: annotations that say what type a function expects in and returns, without enforcing it at runtime.
- *Why it matters*: makes code self-documenting and lets your editor/tools catch mistakes before you run the code.
- *Example*:
```python
  def add(a: int, b: int) -> int:
      return a + b
```
  Here, `a` and `b` should be integers, and the function returns an integer. If you pass a string by mistake, your editor will warn you.

**requirements.txt**
- *Definition*: a text file listing your project's packages and exact versions.
- *Why it matters*: anyone (including future-you on a new laptop) can recreate your exact environment with one command.
- *Example*:

pip freeze > requirements.txt # generate it from what's currently installed
pip install -r requirements.txt # recreate the environment elsewhere


---

## Day 3 — LLM access

**Hosted API vs. local model**
- *Definition*: a **hosted** model (e.g., Google Gemini) runs on Google's servers — you send a request over the internet and get a response back. A **local** model (e.g., via Ollama) runs directly on your own laptop's CPU/GPU.
- *Why it matters*: hosted = more powerful, needs internet, costs money past free tier. Local = free, private, works offline, but limited by your hardware.
- *Example*: `call_hosted()` sends a request to `client.models.generate_content(...)` (Google's servers); `call_local()` sends a request to `http://localhost:11434` (your own machine, Ollama's local server).

**.env + .gitignore**
- *Definition*: `.env` is a file holding secret values (like API keys) as `KEY=value` pairs. `.gitignore` tells Git which files to never track.
- *Why it matters*: API keys pushed to a public GitHub repo can be stolen and abused (people scan GitHub for exposed keys within minutes). Keeping `.env` out of Git prevents that.
- *Example*:
.env

GOOGLE_API_KEY=abc123...

.gitignore

.env

  In code: `load_dotenv()` reads `.env` into memory, then `os.environ["GOOGLE_API_KEY"]` retrieves it — the key never appears in your actual script.

---

## Day 4 — Real LLM calls, error handling, retry

**Messages / roles**
- *Definition*: LLM APIs let you separate a **system** instruction (how the AI should behave) from the **user** message (what's being asked).
- *Why it matters*: lets you set consistent behavior (tone, format, constraints) independent of whatever the user asks each time.
- *Example*:
```python
  system_instruction = "You are a concise summarizer."
  # vs. the actual content being summarized:
  contents = text
```

**Temperature**
- *Definition*: a number (usually 0–1+) controlling how random/creative the model's output is.
- *Why it matters*: low temperature = consistent, factual, repeatable answers (good for summaries, classification). High temperature = varied, creative answers (good for brainstorming).
- *Example*: `temperature=0.2` for a summarizer (you want the same article summarized the same way each time) vs. `temperature=0.9` for a brainstorming tool (you want different ideas each run).

**Tokens & max_output_tokens**
- *Definition*: a token is roughly ¾ of a word — the unit models read and write in. `max_output_tokens` caps how many tokens the response can use.
- *Why it matters*: too low a cap can cut off the answer entirely — this bit you on Day 4! Reasoning models (like `gemini-3.6-flash`) use tokens for internal "thinking" before the visible answer, so they need a bigger budget than non-reasoning models.
- *Example*: you set `max_output_tokens=300`, but the model spent 288 tokens "thinking" and only had 12 left for the real answer → truncated output. Raising it to `1024` fixed it.

**Retry logic**
- *Definition*: wrapping an API call in a loop that catches failures and tries again a few times before giving up.
- *Why it matters*: networks blip, APIs rate-limit, servers hiccup — production code shouldn't crash on the first failure.
- *Example*:
```python
  for attempt in range(1, max_retries + 1):
      try:
          return call_the_api()
      except Exception as e:
          if attempt == max_retries:
              raise
          time.sleep(2 * attempt)  # wait a bit longer each retry
```

---

## Day 5 — Structured output

**Structured output (JSON + pydantic validation)**
- *Definition*: instead of asking the model for free-form text, you define an exact schema (using pydantic) and ask the model to return data matching that shape. The SDK validates the response against your schema automatically.
- *Why it matters*: free-form text is fine for a human to read, but breaks any code that needs to *use* the output (e.g., store it in a database, feed it to another function). Structured output makes LLM responses reliable enough to plug into real systems.
- *Example*:
```python
  class Summary(BaseModel):
      title: str
      bullets: list[str]
      sentiment: str

  response = client.models.generate_content(
      ...,
      config=types.GenerateContentConfig(
          response_mime_type="application/json",
          response_schema=Summary,
      ),
  )
  result = response.parsed  # already a validated Summary object, not raw text
```
  If the model's output didn't match the schema (wrong types, missing fields), pydantic would raise a validation error instead of your code silently breaking later.

---

## Day 6 — Prompting basics

**Principle 1: Write clear instructions**
- *Definition*: separate instructions from content using delimiters (triple quotes `"""`, backslashes, angle brackets `< >`, XML tags), and ask for structured output (JSON, HTML) when the response needs to be parsed by code.
- *Why it matters*: prevents the model from confusing your instructions with the input text, and makes output usable by downstream code instead of just human-readable.
- *Example*: `Summarize the text between the triple quotes below: """<text>"""` — unambiguous about what's instruction vs. content.

**Principle 2: Give the model time to think**
- *Definition*: break complex tasks into steps and ask the model to reason through them, rather than demanding an immediate final answer.
- *Why it matters*: reduces rushed or wrong answers, especially on multi-step problems like math or analysis.
- *Example*: "A store had 120 apples, sold 45% Monday, sold 30 more Tuesday. Think step by step before giving the final answer." → model worked through 120 → 54 sold → 66 left → 30 sold → 36 final, instead of guessing a number directly.

**Iterative prompt development**
- *Definition*: write a first-draft prompt → check the result → identify what's wrong (length, tone, format, missing info) → refine → repeat.
- *Why it matters*: the first prompt rarely gives the ideal output — treating prompting as an iterative process (like debugging code) gets much better results than expecting perfection on the first try.
- *Example*: common fixes include clarifying instructions, giving more "thinking room," or adding an example (few-shot) to steer the format/tone.

---

## Day 7 — Prompting patterns

**Chain-of-thought**
- *Definition*: instructing the model to reason through intermediate steps before producing a final answer, rather than jumping straight to the output.
- *Why it matters*: forces more careful reasoning, which improves accuracy on anything requiring analysis, not just simple lookup.
- *Example*: "First, identify the main topic and key points. Then produce the JSON summary." — vs. just "Summarize this as JSON," which skips the reasoning step.

**Role prompting**
- *Definition*: assigning the model a persona or expertise level in the system instruction, shaping its tone and judgment.
- *Why it matters*: "You are an expert news editor" produces more careful, professional output than a generic instruction — the model calibrates its behavior to the assigned role.
- *Example*: `"You are an expert news editor with 15 years of experience..."` vs. plain `"You are a summarizer."`

**Delimiters for multi-part prompts**
- *Definition*: using triple quotes, XML tags, etc. to clearly mark where instructions end and content begins.
- *Why it matters*: prevents the model from confusing your instructions with the text it's processing — especially important as prompts get longer/more complex.
- *Example*: `contents=f'"""{text}"""'` — wraps the raw article text so it's unambiguous what's "the content to summarize" vs "the instruction."

---

## Day 8 — Classification + schema validation

**Enums for fixed categories**
- *Definition*: a Python `Enum` restricts a field to an exact, predefined set of values — the model (and pydantic) can't produce anything outside that set.
- *Why it matters*: classification tasks need a closed set of labels (e.g., billing/technical/general/complaint) — free text would let the model invent inconsistent category names.
- *Example*:
```python
  class Category(str, Enum):
      BILLING = "billing"
      TECHNICAL = "technical"
```

**Handling validation errors separately from API errors**
- *Definition*: catching `ValidationError` (bad/unexpected shape from the model) as a distinct case from general exceptions (network issues, API failures).
- *Why it matters*: these are different failure modes needing different handling — a validation error might mean you need a better prompt, while a network error just needs a retry.
- *Example*: `except ValidationError as e:` before the general `except Exception as e:`.

**Confidence scores as a review signal**
- *Definition*: asking the model to self-report how certain it is, alongside its answer.
- *Why it matters*: in production, low-confidence classifications can be routed to a human for review instead of auto-processed — this is how real triage systems avoid silently mishandling ambiguous cases.
- *Example*: an ambiguous refund complaint got confidence 0.92, notably lower than clear-cut tickets (0.98) — a useful threshold to flag for review.

---

## Day 9 — Function/tool calling

**Tool calling**
- *Definition*: describing a real function to the model (name, purpose, parameters) so it can decide, on its own, when to call it — the model itself never executes the function; it just tells your code what to call and with what arguments.
- *Why it matters*: LLMs are unreliable at things like precise math, live data lookups, or actions in the real world (sending an email, querying a database). Tool calling lets the model delegate those to code you control and trust.
- *Example*: asked "347 × 892 − 1500?", the model returned `function_call: calculate({'expression': '347 * 892 - 1500'})` instead of guessing the answer itself — your real `calculate()` function computed it, and the model's final response used that actual result.

**The tool-calling flow (4 steps)**
1. Send the prompt + tool description to the model.
2. Model responds with a `function_call` (name + arguments) instead of a direct answer, if it decides a tool is needed.
3. Your code runs the real function.
4. You send the function's result back to the model, which produces a final natural-language answer incorporating it.
- *Why it matters*: this exact loop — model decides → your code executes → model responds — is the foundation of every "agent" from Week 7 onward. An agent is essentially this loop repeated with multiple tools available.

---

## Day 10 — Triage core
*(to fill in once we finish today)*

---
## Day 10 — Triage core + real-world API limits

**Combining classification + generation in one schema**
- *Definition*: a single pydantic schema can mix fixed-category fields (category, priority, sentiment as Enums) with free-text generative fields (draft_reply) in one response.
- *Why it matters*: real applications often need both — structured data for routing/logging, and natural text for the human-facing output — and getting both in one call is more efficient than two separate requests.

**Differentiating error types for retry strategy**
- *Definition*: not all API failures are the same — rate limits (429), server overload (503), and daily quota exhaustion all need different handling.
- *Why it matters*: a 503 is worth retrying with backoff (the server will recover). A daily quota error (429 with "PerDay" in the quota ID) will NOT resolve no matter how many times or how long you retry — you have to wait for the reset window or switch models/providers. Recognizing this distinction prevents wasted retries and wasted time.
- *Example*: today's run showed both — a `PerMinute` 429 that transient backoff could theoretically fix, and later a `PerDay` 429 that no retry within the same session could resolve.



## Day 12 — Streamlit UI

**Streamlit basics: inputs, outputs, layout**
- *Definition*: Streamlit turns a plain Python script into a web app — no HTML/CSS/JS needed. Widgets like `st.text_area()` and `st.button()` handle input; `st.write()`, `st.metric()`, `st.columns()` handle output and layout.
- *Why it matters*: this is what turns a script only you can run into something anyone can open in a browser and use — the difference between a personal tool and a shareable portfolio piece.
- *Example*:
```python
  ticket_text = st.text_area("Ticket text")   # input
  if st.button("Triage Ticket"):              # only runs on click, not every keystroke
      result = triage(ticket_text)            # reuse existing logic
      col1, col2, col3 = st.columns(3)        # layout
      col1.metric("Category", result.category.value)  # output
```
  Running it: `streamlit run app.py` — auto-opens a browser tab at `localhost:8501`, and the app reloads live as you edit the file.

  ## Day 13 — Polish: error handling, guardrails, example inputs

**Graceful error handling in a UI**
- *Definition*: wrapping risky operations (like an API call) in `try/except` inside the UI layer, so failures show a user-friendly message instead of crashing the app or exposing a raw traceback.
- *Why it matters*: real users will hit real failures (bad API key, network issue, rate limit) — a crashed app or a scary stack trace looks broken and unprofessional; a calm error message looks intentional.
- *Example*: tested by temporarily breaking the API key — confirmed the app showed "Something went wrong... Please try again" instead of an unhandled exception, with technical details available but de-emphasized underneath.

**Input guardrails**
- *Definition*: validating user input before sending it to the model — checking for empty input, excessive length, etc.
- *Why it matters*: prevents wasted API calls (and quota) on obviously invalid input, and gives immediate feedback instead of a confusing delay or error.
- *Example*: empty ticket text → warning shown immediately, no API call made at all.

**Example inputs via `st.session_state`**
- *Definition*: pre-filled example buttons that populate the input field when clicked, using Streamlit's session state to control widget values.
- *Why it matters*: lowers the barrier for someone trying your app for the first time — they can see it work before writing their own input, which matters a lot for a portfolio demo.

## Day 14 — Deploy (Streamlit Community Cloud)

**Deploying with secrets management**
- *Definition*: Streamlit Community Cloud deploys directly from a GitHub repo, auto-redeploying on every push to `main`. Secrets (like API keys) are stored separately in the platform's encrypted secrets manager (`st.secrets`), never in your code or `.env` (which stays local-only, gitignored).
- *Why it matters*: this is how real deployed apps handle secrets — the deployment platform, not your codebase, holds the sensitive credentials.
- *Example*: `get_api_key()` checks `st.secrets["GOOGLE_API_KEY"]` first (works on Streamlit Cloud), falling back to `os.environ["GOOGLE_API_KEY"]` (works locally via `.env`) — one function, works in both environments.


## Day 16 — Embeddings & vector search (RAG foundations)

**Embeddings**
- *Definition*: a way of converting text into a list of numbers (a vector) that captures its meaning — similar meanings produce similar vectors, regardless of exact word overlap.
- *Why it matters*: this is what makes RAG (Retrieval-Augmented Generation) possible — you can search a document set by *meaning*, not just exact keyword matching.
- *Example*: `"The cat sat on the mat"` and `"A feline rested on the rug"` share almost no words but scored 0.77 similarity — much higher than either sentence compared to an unrelated one about pizza (0.59-0.62).

**Cosine similarity**
- *Definition*: a formula measuring how close two vectors are in "meaning space" — ranges from -1 (opposite) to 1 (identical), with 0 meaning unrelated.
- *Why it matters*: this is the actual math behind "find the most relevant document chunk" in a RAG system — you embed the user's question, embed every chunk, and rank chunks by cosine similarity to the question.
- *Example*: `cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))` — in practice, real-world similarity scores are rarely dramatic (0.9 vs 0.1); what matters is *relative ranking* between candidates, not the absolute number.

## Day 17 — Chunking

**Chunking**
- *Definition*: splitting a long document into smaller pieces (chunks) before embedding it, because one vector for a whole document blurs its meaning and embedding models have input limits.
- *Why it matters*: retrieval finds the most relevant chunk for a question, so chunk quality directly limits answer quality. Too big and one chunk mixes several topics; too small and chunks lose the context that makes them findable.
- *Example*: with `chunk_size=150`, the sentence about Pro plan pricing was split in two, and the second half ("a 4-hour response time, and advanced reporting.") no longer mentioned the Pro plan. With `chunk_size=300`, it stayed whole.

**Chunk overlap**
- *Definition*: repeating a small amount of text (e.g. 30-50 characters) from the end of one chunk at the start of the next.
- *Why it matters*: when a long paragraph is split at a word boundary, overlap carries context across the cut so neither chunk starts mid-thought with nothing to anchor it.
- *Example*: refund chunk 6 ended "...follow the terms written in the" and chunk 7 began "the terms written in the signed agreement..." — the repeated words are the overlap.

**Recursive splitting**
- *Definition*: a splitter that tries the biggest natural boundary first (paragraphs), then lines, then words, then single characters, only moving down when a piece is still too big.
- *Why it matters*: chunks end at natural boundaries whenever possible. But it has no sentence-level step, so a long paragraph can still be cut mid-sentence, which is why overlap is needed.
- *Example*: at `chunk_size=300`, every paragraph fit in one chunk and nothing was cut. At `chunk_size=150`, long paragraphs were split at word boundaries.

**Keeping the source with each chunk**
- *Definition*: storing the filename and chunk position alongside each chunk's text.
- *Why it matters*: on Day 22 the chatbot will cite which document an answer came from, which is only possible if every chunk remembers its source.

## Day 18 — Vector store

**Vector store**
- *Definition*: a database built to hold embeddings and, given a new embedding, quickly find the most similar ones — the storage and search engine version of Day 16's manual cosine similarity loop.
- *Why it matters*: a real document set can have thousands of chunks. Comparing a question's embedding against every one by hand doesn't scale; a vector store is built to do that lookup efficiently.
- *Example*: `Chroma.from_texts(texts=texts, embedding=embeddings, metadatas=metadatas, persist_directory=...)` embeds every chunk and saves both the vectors and their metadata (source, chunk_id) to disk in
## Day 19 — Retrieval

**Retrieval**
- *Definition*: embedding a question with the same model used for the chunks, then asking the vector store for the top-k chunks whose embeddings are closest to the question's embedding.
- *Why it matters*: this is the "R" in RAG. It's what finds the relevant context to hand to the LLM before it answers.
- *Example*: `vector_store.similarity_search(question, k=3)` — embeds the question internally, then returns the 3 closest stored chunks by the same cosine similarity idea from Day 16.

**top-k isn't always ranked by "contains the answer"**
- *Definition*: the top-ranked chunk is the one whose embedding is semantically closest to the question, not necessarily the one that literally contains the fact being asked for.
- *Why it matters*: a question like "how long do I have to request a refund" retrieved a chunk about *how* to request a refund as its top result, ranked above the chunk containing the actual "30 days" answer, because it shared more wording with the question. This is a common, real failure mode, not a bug, and it's the reason RAG systems retrieve several chunks rather than just one and let the LLM read all of them.
- *Example*: `top-k=3` on the refund question returned the correct chunk in position 3, not position 1. A second question ("three failed login attempts") had the correct chunk in position 1. Same code, same settings, different outcome, because it depends on how closely the question's wording matches the chunk's wording, not just whether the chunk has the fact.

## Day 20 — Assembling the pipeline in a notebook

**Jupyter notebooks for exploratory work**
- *Definition*: a `.ipynb` file made of cells that run independently and keep their output visible, rather than a `.py` script that runs top to bottom and prints to a terminal.
- *Why it matters*: notebooks are the standard format for exploring data and pipelines step by step, since you can rerun one cell (like Cell 5's question) without re-running the slow or costly cells above it (like Cell 4's index load, or a from-scratch embed).
- *Example*: `ingest_retrieve.ipynb` reused `load_documents`, `chunk_documents`, and the Chroma index-loading code from Days 17-19 as imports, then ran load → chunk → open index → retrieve as five separate cells, each showing its own output, confirming the same ranking behavior seen on Day 19.

## Day 21 — RAG chain (retrieve → prompt → generate)

**The full RAG chain**
- *Definition*: retrieve the top-k relevant chunks for a question, insert them into a prompt as context, then have the LLM generate an answer grounded in that context.
- *Why it matters*: this is the point where retrieval becomes useful to an actual user. Up through Day 20, a human still had to read the chunks and find the answer themselves.
- *Example*: `rag.py`'s `answer()` does retrieve (`vector_store.similarity_search`) → format (`format_context`) → generate (`chain.invoke`), reusing Day 18's index and Day 19's retrieval logic rather than rewriting them.

**"Only use the context" grounding instruction**
- *Definition*: explicitly telling the model to answer only from the

## Day 22 — Citations

**Why "list every retrieved source" is wrong**
- *Definition*: naively listing the source of every retrieved chunk as a citation, regardless of whether the LLM actually used that chunk to write the answer.
- *Why it matters*: at k=5, some retrieved chunks are irrelevant filler, included only because the search always returns k results. Citing them alongside the real sources misleads the user into thinking they were relevant.
- *Example*: a question about login lockouts cited both `troubleshooting.txt` (correct, actually used) and `refund_policy.txt` (wrong, an unrelated chunk that happened to be in the top 5).

**Why a similarity-score threshold is also wrong**
- *Definition*: trying to fix the above by only citing chunks whose similarity score clears some cutoff (e.g. distance ≤ 0.6).
- *Why it matters*: similarity score measures how close a chunk is to the question's wording, not whether the LLM chose to use it. A threshold tuned to exclude one irrelevant chunk can just as easily exclude a chunk that genuinely was used, because there's no real relationship between "distance score" and "did the model cite this."
- *Example*: a 0.6 cutoff correctly dropped `refund_policy.txt` from the login question, but also incorrectly dropped `troubleshooting.txt` from the Basic-vs-Pro question, even though its 25MB/100MB detail appeared in the final answer.

**The fix: ask the model which sources it actually used**
- *Definition*: using structured output to have the LLM report, alongside its answer, which source filenames it actually drew on, rather than inferring usage from any retrieval-side signal.
- *Why it matters*: the LLM is the only party that actually knows what it used to write the answer. Retrieval distance is a proxy, and proxies fail. Asking directly removed both failure modes seen above, in the same two test cases, with no tuning needed.
- *Example*:
```python
  class GroundedAnswer(BaseModel):
      answer: str
      sources_used: list[str]

  structured_llm = llm.with_structured_output(GroundedAnswer)
```
  combined with a prompt instruction: "list ONLY the source filenames you actually drew on to write the answer, not every source that was provided to you."

  ## Day 23 — Multi-turn memory and the "only from context" guardrail

**Testing the guardrail honestly, before trusting it**
- *Definition*: actually running out-of-scope questions against the RAG chain, rather than assuming the "answer ONLY from context" instruction in the prompt is being followed just because it's written.
- *Why it matters*: retrieval always returns k chunks regardless of relevance, so the LLM has *something* in its context even for an unrelated question. Whether it stays grounded despite that is a separate thing from whether the instruction exists, and needs to be tested, not assumed.
- *Example*: both "What's the capital of France?" (obviously off-topic) and "Does CloudDesk support two-factor authentication?" (sounds in-domain, but genuinely uncovered) correctly returned "I don't have that information" with an empty sources list.

**Multi-turn memory**
- *Definition*: passing a running list of prior question/answer pairs into the prompt as conversation history, so the model can resolve references like "it," "that plan," or "which one" that only make sense in light of earlier turns.
- *Why it matters*: a real chatbot gets follow-up questions, not just one-off isolated queries. Without history, "What about the Pro plan?" has no clear meaning on its own.
- *Example*: "Which one has more storage?" correctly resolved to Basic vs Pro and answered 500GB vs 50GB, using only the prior two turns' history, no new information in the question itself to indicate what was being compared.

**Retrieval uses the current question only, not the history**
- *Definition*: the vector search step embeds and searches using just the latest question's wording; only the generation step (after retrieval) sees the full conversation history.
- *Why it matters*: this worked because each follow-up question still contained enough specific wording ("Pro plan," "storage") to retrieve the right chunks on its own. A vaguer follow-up with no distinctive wording could retrieve irrelevant chunks even though a human reading the full conversation would know exactly what was meant, a real limitation of this simple design, not something today's testing hit, but worth knowing about.

## Day 24 — Streamlit chat UI

**st.chat_message and st.chat_input**
- *Definition*: Streamlit's dedicated chat components. `st.chat_message("user" | "assistant")` renders a styled message bubble; `st.chat_input(...)` renders a fixed input box at the bottom of the page and returns the typed text only on the turn it's submitted.
- *Why it matters*: these replace the text-area-and-button pattern from Project 1 with something that actually looks and behaves like a chat app, without writing any custom HTML or CSS.

**st.session_state for persisting history across turns**
- *Definition*: a dict-like object that survives Streamlit's reruns within one browser session. Streamlit reruns the entire script top to bottom on every interaction, so without session_state, the history list from Day 23 would reset every time.
- *Why it matters*: this is what lets the chat remember earlier turns, both for redrawing old messages on screen, and for passing real history into `answer()` so multi-turn references like "which one" keep working, exactly as tested in Day 23, now inside a real UI instead of a standalone script.
- *Example*: `if "history" not in st.session_state: st.session_state.history = []` initializes it once; every new turn appends to it with `st.session_state.history.append(...)`, same shape as Day 23's `test_memory.py` loop.

**Guardrail held up inside a real multi-turn session**
- *Definition*: re-verifying that the "answer only from context" behavior from Day 23 still works once real conversation history has built up, not just as an isolated first question.
- *Why it matters*: an off-topic question ("What's the weather like today?") asked after three genuine CloudDesk turns still correctly declined, confirming the guardrail isn't fragile to context from an ongoing conversation.

## Day 26 — Retrieval evaluation

**Golden set**
- *Definition*: a fixed list of test questions, each with the fact the answer must contain and the document that fact lives in (`eval/golden_set.json`). Mix of direct, paraphrased and out-of-scope questions.
- *Why it matters*: without one, "the chatbot seems fine" is a feeling. With one, every change gets the same exam and a score you can compare.

**Hit rate @k**
- *Definition*: the share of questions where the right document appears anywhere in the top k retrieved chunks.
- *Why it matters*: if the right chunk never reaches the LLM, no prompt can save the answer. Result: hit@1 89%, hit@3 100%.

**MRR (mean reciprocal rank)**
- *Definition*: for each question, score 1/rank of the first correct chunk (rank 1 = 1.0, rank 3 = 0.33, not found = 0), then average.
- *Why it matters*: hit rate only asks "was it there?"; MRR also rewards putting it near the top. Result: 0.93.
- *Example*: q01 and q08 found the right chunk only at rank 3, because Free and Basic share one chunk and the "request a refund" chunk outranks "within 30 days". That's a chunking issue, not a search issue.

**Comparing k=3 vs k=5**
- *Definition*: running the same eval with different settings to choose one with evidence.
- *Why it matters*: both scored the same, so I kept k=5, the app's setting.

## Day 27 — Answer evaluation (LLM-as-judge)

**Exact match vs LLM judge**
- *Definition*: exact match checks whether the golden fact appears word for word in the answer; an LLM judge reads the answer and grades it correct / partially correct / incorrect, with a reason.
- *Why it matters*: exact match is free and repeatable but marks "$29 a month" wrong when the fact says "$29 per month". The judge understands meaning but costs a call and can make mistakes itself.

**Judging the judge**
- *Definition*: checking the judge's grades by hand and fixing its instructions when it's wrong.
- *Why it matters*: on the 3-question test the judge marked a complete answer "partially correct" because it mentioned true exceptions. Fixed by telling it extra correct caveats must not lower the grade.
- *Note*: gemini-3.6-flash ignores temperature, so the judge isn't fully repeatable. That's why Day 29 uses a tolerance.

**Cascade grading**
- *Definition*: run the cheap check first, and only pay for the expensive one when the cheap one can't decide (judge only when exact match fails).
- *Why it matters*: on a 20-calls-a-day free tier it roughly halves the cost of an eval run.

**Retries cost quota**
- *Definition*: every retried API call counts against the daily limit, including retries the library makes silently.
- *Why it matters*: LangChain's Gemini client retries 6 times by default, which used up the Nov 26 quota during a burst of 503 errors. The fix is `max_retries=1` (one attempt; note that 0 means "Google's default") plus my own visible retries, saving after every question, and stopping cleanly on 429 with a `--start` to resume.

## Day 28 — Refusal evaluation

**Out-of-scope questions**
- *Definition*: questions the documents can't answer (PayPal? phone number? student discounts?), where the right behaviour is to say so, not to guess.
- *Why it matters*: a confident made-up answer is worse than "I don't know" in support. A hallucinated refund rule becomes a real complaint. Result: 6/6 refused, no hallucinations.

**Near-miss questions**
- *Definition*: out-of-scope questions that sound close to real content (q21: uptime guarantee for the *Pro* plan, when only Enterprise's 99.9% is documented).
- *Why it matters*: they test whether the bot stretches a nearby fact into a false answer. q21 was a good partial refusal: it said Pro isn't covered and mentioned the real Enterprise figure.

**False alarms in automatic checks**
- *Definition*: a check that flags something that isn't actually a problem.
- *Why it matters*: the `cited_sources_anyway` flag fired on q21, but citing the Enterprise source there was correct. Automatic checks point at things to look at; a person still decides.

## Day 29 — Regression check

**Regression**
- *Definition*: something that used to work getting worse after a change (a new prompt, chunk size, k, model).
- *Why it matters*: changes that improve one thing often quietly break another. `eval/regression.py` collects the latest retrieval, answer and refusal scores and compares them with the accepted ones.

**Baseline**
- *Definition*: the scores I last accepted as "good", saved in `eval/baseline.json`. Updated on purpose with `--update-baseline` only after checking that a change is really better (or a drop I accept).
- *Why it matters*: "is 0.89 good?" has no answer on its own; "0.89, down from 1.00 last week" does.

**Tolerance**
- *Definition*: how far a score may drop before it counts as a regression (default 0.02).
- *Why it matters*: LLM scores wobble between runs even when nothing changed (the judge ignores temperature), so 0.93 → 0.92 is noise but 1.00 → 0.89 is real.
- *Example*: `find_regressions()` flags a metric only if `current < baseline - tolerance`, skips metrics with no data yet, and ignores new ones that aren't in the baseline.

**Exit codes as a gate**
- *Definition*: the script exits with code 1 when anything regressed, and 0 when all is fine.
- *Why it matters*: CI tools treat exit code 1 as "failed". In Week 10, GitHub Actions can run this on every push and block a change that makes the chatbot worse.
- *Example*: `python eval/regression.py --run-retrieval --k 1` asks "what if we fetched only 1 chunk?". hit@k and MRR drop, and it FAILS.

