# RAG Chatbot — Chat with your PDFs (+ general knowledge)

Upload PDFs and ask questions in a chat interface. Answers are grounded in
your documents when possible, and fall back on the LLM's own general
knowledge when the documents don't cover something — with every answer
tagged so you know which source it came from. Runs entirely on your own
machine via Ollama, no cloud API key required.

## How it works

```
Upload PDF(s) → extract text per page → chunk with source/page metadata
→ embed chunks (Ollama) → store/merge into FAISS index (per session)

Ask question → retrieve top-k relevant chunks + distance scores
→ classify as document-grounded / general / combined based on how close
  the best match is → prompt local LLM with context + recent chat history
→ return answer + source badge + cited pages
```

| Layer            | Tool                                   |
|-------------------|-----------------------------------------|
| LLM               | Ollama (runs on your machine)          |
| Orchestration     | LangChain                              |
| Vector database   | FAISS (local, file-based index)        |
| Embeddings        | Ollama embedding model (`nomic-embed-text`) |
| Web app           | Flask + Jinja2 + vanilla CSS/JS (AJAX chat, no page reloads) |

## About API keys — you don't need one

Same as the quiz generator: this uses **Ollama** for both the chat model
and the embeddings, so everything runs locally. `.env` only holds local
config — server URL, model names, and a couple of tuning knobs:

- `OLLAMA_BASE_URL` — your local Ollama server address
- `OLLAMA_MODEL` — chat model used to answer questions
- `OLLAMA_EMBED_MODEL` — embedding model used to build the FAISS index
- `RETRIEVAL_K` — how many chunks to retrieve per question
- `RELEVANCE_DISTANCE_THRESHOLD` — cutoff for "this chunk is actually relevant" (tune if the document/general badge feels off)
- `FLASK_SECRET_KEY` — random string for session cookies, not a real secret

## Setup

1. **Install Ollama**: https://ollama.com/download

2. **Pull the models used here:**
   ```bash
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

3. **Start Ollama** (if not already running as a service):
   ```bash
   ollama serve
   ```

4. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Copy the env file:**
   ```bash
   cp .env.example .env
   ```

6. **Run the app:**
   ```bash
   python app.py
   ```
   Then open http://localhost:5001

## Project structure

```
rag_chatbot/
├── app.py                     # Flask routes: upload, ask (AJAX), reset
├── requirements.txt
├── .env.example
├── utils/
│   ├── document_loader.py     # PDF → per-page text → chunks with source/page metadata
│   ├── vector_store.py        # FAISS build/merge/load, similarity search with distance scores
│   └── rag_chat.py            # Retrieval + prompt blending doc context and general knowledge
├── templates/
│   └── index.html             # single-page chat UI with upload sidebar
├── static/
│   └── style.css
├── uploads/                   # temp storage, files deleted after processing
└── faiss_index/               # one subfolder per browser session
```

## How the "document vs. general knowledge" tagging works

Every answer is tagged based on **FAISS retrieval distance**, not on
trusting the model to self-report:

- **📄 Document** — multiple retrieved chunks were closely relevant.
- **🔗 Combined** — one relevant chunk was found, but the model likely
  needed its own knowledge to round out the answer.
- **🧠 General knowledge** — nothing relevant was retrieved (no documents
  uploaded, or the question is outside what was uploaded).

This keeps the badge honest even if the model's wording is inconsistent.
If you notice answers mis-tagged, adjust `RELEVANCE_DISTANCE_THRESHOLD`
in `.env` — lower it to be stricter about what counts as "relevant."

## Notes & things to tune

- **Sessions are cookie-based**; each browser gets its own FAISS index
  under `faiss_index/<session_id>/`. Clearing cookies starts fresh.
- **Chat history** is kept in memory (`CHAT_HISTORY` dict) and lost on
  server restart — swap in a real DB for persistence.
- **Scanned PDFs** (images, no text layer) won't extract text; you'd need
  an OCR step (e.g. `pytesseract`) added to `document_loader.py` for those.
- For multi-user production deployments, move `CHAT_HISTORY` and
  `UPLOADED_FILES` out of process memory and into a database/cache.
