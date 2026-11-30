import os
import sys
from dotenv import load_dotenv
from load_index import load_index  # Day 18: opens the saved Chroma index, no re-embedding
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def make_llm(max_retries: int = 6, timeout: float = 90) -> ChatGoogleGenerativeAI:
    """Build the LLM that reads the retrieved chunks and writes the final answer.

    max_retries is how many times the library itself re-sends a failed call
    (6 is LangChain's default). The eval scripts pass max_retries=1 so the
    library makes ONE attempt and never retries silently: every retry counts
    against the free-tier daily quota. Note: 1 means "no retries"; 0 would
    mean "use Google's default", a quirk of the Google SDK.

    timeout: give up on one call after this many seconds. The library's
    default is None = wait FOREVER, which froze the Day 27 run on 30 Nov
    when Google never answered."""
    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0.1,  # low temperature: we want answers grounded in the chunks, not creative ones
        max_output_tokens=1024,
        max_retries=max_retries,
        timeout=timeout,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )


# The app (app.py) uses this one, with the library's normal retries
llm = make_llm()

# The prompt template: {context} will hold the retrieved chunks, {question} the user's question.
# Telling the model to only use the context is what keeps it from making things up.
prompt = ChatPromptTemplate.from_messages([
    ("system",
    "You are a support assistant for CloudDesk. Answer the user's question using ONLY the "
    "context below. If the answer isn't in the context, say you don't have that information "
    "rather than guessing.\n\nEach piece of context is labeled with its source filename. "
    "After answering, list ONLY the source filenames you actually drew on to write the "
    "answer, not every source that was provided to you.\n\nUse the conversation history "
    "below to understand references like 'it' or 'that plan,' but still answer only from "
    "the context, not from anything said earlier in the conversation.\n\n"
    "Conversation history:\n{history}\n\nContext:\n{context}"),
    ("user", "{question}"),
])

class GroundedAnswer(BaseModel):
    answer: str
    sources_used: list[str]  # filenames the LLM actually drew on to write the answer


def format_context(chunks: list) -> str:
    """Join retrieved chunks into one block of text, labeled by source, for the prompt."""
    parts = []
    for doc in chunks:
        parts.append(f"[Source: {doc.metadata['source']}]\n{doc.page_content}")
    return "\n\n".join(parts)


def answer(question: str, history: list[dict] | None = None, k: int = 5) -> dict:
    """Retrieve relevant chunks for a question, generate an answer using conversation
    history to resolve references, and return it with the sources actually used."""

    if history is None:
        history = []

    # Step 1: retrieve. We search using the question alone, not the history, since
    # mixing in old questions would drift the embedding away from what's actually
    # being asked right now
    vector_store = load_index()
    chunks = vector_store.similarity_search(question, k=k)

    # Step 2: build the prompt's context from those chunks
    context = format_context(chunks)

    # Step 3: format the history as plain text for the prompt
    history_text = "\n".join(
        f"User: {turn['question']}\nAssistant: {turn['answer']}" for turn in history
    ) or "(no previous turns)"

    # Step 4: generate
    structured_llm = llm.with_structured_output(GroundedAnswer)
    chain = prompt | structured_llm
    result: GroundedAnswer = chain.invoke({
        "context": context,
        "question": question,
        "history": history_text,
    })

    return {"answer": result.answer, "sources": result.sources_used}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python rag.py <question>")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    result = answer(question)

    print(f'Question: "{question}"\n')
    print(f"Answer: {result['answer']}\n")
    print(f"Sources: {', '.join(result['sources'])}")