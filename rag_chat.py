#   utils/rag_chat.py
#
#   Job: answer a user's question using BOTH the uploaded documents
#   (via FAISS retrieval) AND the LLM's own general knowledge — and be
#   upfront about which one the answer actually relied on.
#
#   Strategy:
#     1. Retrieve the top-k chunks for the question.
#     2. Look at how close the best match is (FAISS L2 distance).
#        - Well below the threshold  -> strong document match
#        - Anything retrieved at all -> pass it to the LLM as context anyway
#        - No index / nothing close  -> tell the LLM there's no document context
#     3. Prompt the LLM to answer using the document context where it's
#        relevant, and to explicitly fall back on its own knowledge to
#        fill gaps or answer things the documents don't cover — and to
#        say so rather than blend it in silently.
#     4. We tag the response ourselves (Document / General knowledge /
#        Combined) based on the retrieval distance, so the UI badge is
#        reliable even if the model's own wording varies.

import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from utils.vector_store import retrieve_with_scores

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", 4))
RELEVANCE_DISTANCE_THRESHOLD = float(os.getenv("RELEVANCE_DISTANCE_THRESHOLD", 1.1))

SYSTEM_PROMPT = (
    "You are a research assistant answering questions about documents the "
    "user has uploaded.\n\n"
    "You will be given CONTEXT pulled from those documents (it may be empty "
    "or only loosely related). Use it as your primary source when it "
    "actually answers the question. When the context is missing, incomplete, "
    "or unrelated, answer using your own general knowledge instead — and say "
    "plainly that you're doing so (e.g. 'The documents don't cover this, but "
    "in general...'). Never pretend general knowledge came from the documents.\n\n"
    "Be concise and direct. If you're combining both sources, make clear "
    "which part of your answer comes from where."
)


def get_llm():
    return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.3)


def _classify_source(retrieved):
    """
    Decide the badge for this answer based on retrieval distances alone
    (not the model's wording, which can be inconsistent).
    """
    if not retrieved:
        return "general"

    best_distance = min(score for _, _, score in retrieved)
    if best_distance <= RELEVANCE_DISTANCE_THRESHOLD:
        # At least one chunk is a strong match. Still call it "combined" if
        # the rest of the retrieved set is weak, since the model likely
        # leaned on general knowledge to round out the answer.
        strong_matches = [s for _, _, s in retrieved if s <= RELEVANCE_DISTANCE_THRESHOLD]
        if len(strong_matches) >= 2:
            return "document"
        return "combined"

    return "general"


def _format_context(retrieved):
    if not retrieved:
        return "(No documents have been uploaded, or nothing relevant was found.)"

    blocks = []
    for i, (text, metadata, score) in enumerate(retrieved):
        source = metadata.get("source", "unknown document")
        page = metadata.get("page", "?")
        blocks.append(
            "[" + str(i + 1) + "] From \"" + source + "\", page " + str(page) + ":\n" + text
        )
    return "\n\n".join(blocks)


def _format_history(chat_history, max_turns=4):
    """Keep only the last few turns so the prompt doesn't grow unbounded."""
    if not chat_history:
        return ""
    recent = chat_history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append("User: " + turn["question"])
        lines.append("Assistant: " + turn["answer"])
    return "\n".join(lines)


def answer_question(store, question, chat_history=None):
    """
    store: a loaded FAISS vector store, or None if nothing's been uploaded yet
    question: the user's current question
    chat_history: list of {"question": ..., "answer": ...} from this session

    Returns: {"answer": str, "source_tag": "document"|"general"|"combined", "sources": [...]}
    """
    retrieved = retrieve_with_scores(store, question, k=RETRIEVAL_K) if store else []
    source_tag = _classify_source(retrieved)

    context_block = _format_context(retrieved)
    history_block = _format_history(chat_history)

    prompt = (
        "CONTEXT FROM UPLOADED DOCUMENTS:\n" + context_block + "\n\n"
    )
    if history_block:
        prompt += "RECENT CONVERSATION:\n" + history_block + "\n\n"
    prompt += "QUESTION:\n" + question

    llm = get_llm()
    response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])

    # Only surface sources in the UI when they were actually relevant
    sources = []
    if source_tag in ("document", "combined"):
        seen = set()
        for _, metadata, score in retrieved:
            if score <= RELEVANCE_DISTANCE_THRESHOLD:
                key = (metadata.get("source"), metadata.get("page"))
                if key not in seen:
                    seen.add(key)
                    sources.append({"source": metadata.get("source"), "page": metadata.get("page")})

    return {
        "answer": response.content,
        "source_tag": source_tag,
        "sources": sources,
    }
