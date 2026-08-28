#   app.py — RAG Chatbot: chat with your PDFs, backed by your own knowledge too
#
#   Flow:
#     1. User uploads one or more PDFs.
#     2. document_loader.py extracts + chunks each PDF, tagging chunks
#        with source filename + page number.
#     3. vector_store.py embeds chunks (Ollama) and stores/merges them
#        into this session's FAISS index on disk.
#     4. User asks a question via the chat box (AJAX, no page reload).
#     5. rag_chat.py retrieves relevant chunks, prompts the local LLM
#        to answer from them AND its own knowledge as needed, and tags
#        the answer as document / general / combined.
#
#   Each browser session gets its own FAISS index directory, so
#   different users' documents never mix.

import os
import uuid
from flask import Flask, render_template, request, jsonify, session
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from utils.document_loader import chunk_document
from utils.vector_store import build_or_update_index, load_index, index_exists
from utils.rag_chat import answer_question

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Per-session chat history and uploaded-file list, kept server-side.
# Fine for a demo / single-machine app; swap for a real DB for multi-worker deployments.
CHAT_HISTORY = {}     # {session_id: [{"question": ..., "answer": ...}, ...]}
UPLOADED_FILES = {}   # {session_id: ["file1.pdf", "file2.pdf"]}


def get_session_id():
    """Every browser session gets a stable id, used as its FAISS index folder name."""
    if "session_id" not in session:
        session["session_id"] = uuid.uuid4().hex[:16]
    return session["session_id"]


@app.route("/", methods=["GET"])
def index():
    session_id = get_session_id()
    history = CHAT_HISTORY.get(session_id, [])
    files = UPLOADED_FILES.get(session_id, [])
    return render_template("index.html", history=history, files=files)


@app.route("/upload", methods=["POST"])
def upload():
    session_id = get_session_id()
    uploaded_files = request.files.getlist("documents")

    if not uploaded_files or uploaded_files[0].filename == "":
        return jsonify({"ok": False, "error": "No files were selected."}), 400

    processed = []
    errors = []

    for f in uploaded_files:
        if not f.filename.lower().endswith(".pdf"):
            errors.append(f.filename + ": only PDF files are supported.")
            continue

        filename = secure_filename(f.filename)
        save_path = os.path.join(UPLOAD_DIR, uuid.uuid4().hex[:8] + "_" + filename)
        f.save(save_path)

        try:
            texts, metadatas = chunk_document(save_path, filename)
            build_or_update_index(session_id, texts, metadatas)
            processed.append(filename)
        except Exception as e:
            errors.append(filename + ": " + str(e))
        finally:
            if os.path.exists(save_path):
                os.remove(save_path)

    if processed:
        UPLOADED_FILES.setdefault(session_id, [])
        UPLOADED_FILES[session_id].extend(processed)

    return jsonify({"ok": True, "processed": processed, "errors": errors, "files": UPLOADED_FILES.get(session_id, [])})


@app.route("/ask", methods=["POST"])
def ask():
    session_id = get_session_id()
    question = (request.json or {}).get("question", "").strip()

    if not question:
        return jsonify({"ok": False, "error": "Please type a question."}), 400

    store = load_index(session_id) if index_exists(session_id) else None
    history = CHAT_HISTORY.get(session_id, [])

    try:
        result = answer_question(store, question, chat_history=history)
    except Exception as e:
        return jsonify({"ok": False, "error": "Could not generate an answer: " + str(e)}), 500

    CHAT_HISTORY.setdefault(session_id, [])
    CHAT_HISTORY[session_id].append({"question": question, "answer": result["answer"]})

    return jsonify({
        "ok": True,
        "answer": result["answer"],
        "source_tag": result["source_tag"],
        "sources": result["sources"],
    })


@app.route("/reset", methods=["POST"])
def reset():
    """Clear this session's chat history (keeps the uploaded document index)."""
    session_id = get_session_id()
    CHAT_HISTORY[session_id] = []
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
