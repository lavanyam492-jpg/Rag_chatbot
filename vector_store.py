#   utils/vector_store.py
#
#   Job: embed document chunks with a local Ollama embedding model and
#   store them in FAISS (a local, file-based vector index — no cloud
#   account or server needed). Each chat session gets its own index
#   directory so different users' uploads never mix.

import os
from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
FAISS_INDEX_DIR = os.getenv("FAISS_INDEX_DIR", "faiss_index")


def get_embeddings():
    """One shared embeddings client, pointed at the local Ollama server."""
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def _index_path(session_id):
    return os.path.join(FAISS_INDEX_DIR, session_id)


def index_exists(session_id):
    path = _index_path(session_id)
    return os.path.exists(os.path.join(path, "index.faiss"))


def build_or_update_index(session_id, texts, metadatas):
    """
    Embed new chunks and either create a fresh FAISS index for this
    session, or merge them into the existing one — so a user can
    upload several PDFs across multiple requests and query all of them.
    """
    embeddings = get_embeddings()
    path = _index_path(session_id)

    if index_exists(session_id):
        store = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
        store.add_texts(texts, metadatas=metadatas)
    else:
        store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

    os.makedirs(path, exist_ok=True)
    store.save_local(path)
    return store


def load_index(session_id):
    """Reopen a session's FAISS index from disk. Returns None if it doesn't exist yet."""
    if not index_exists(session_id):
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(_index_path(session_id), embeddings, allow_dangerous_deserialization=True)


def retrieve_with_scores(store, query, k=4):
    """
    Return the top-k (chunk_text, metadata, distance) matches.
    FAISS returns L2 DISTANCE, not similarity — lower means closer/more relevant.
    """
    results = store.similarity_search_with_score(query, k=k)
    return [(doc.page_content, doc.metadata, float(score)) for doc, score in results]
