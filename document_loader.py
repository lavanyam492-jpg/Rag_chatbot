#   utils/document_loader.py
#
#   Job: take an uploaded PDF, pull out its text, and split it into
#   overlapping chunks — each chunk tagged with its source filename
#   and page number so answers can later cite where they came from.

from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def extract_pages(file_path):
    """Return a list of (page_number, page_text) tuples for a PDF."""
    reader = PdfReader(file_path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def chunk_document(file_path, filename, chunk_size=1000, chunk_overlap=150):
    """
    Extract + split a PDF into chunks, each carrying metadata about
    where it came from. Returns two parallel lists — texts and their
    matching metadata dicts — the format LangChain's vector stores expect.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    pages = extract_pages(file_path)
    if not pages:
        raise ValueError(filename + " has no extractable text (it may be a scanned image PDF).")

    texts = []
    metadatas = []

    for page_number, page_text in pages:
        for chunk in splitter.split_text(page_text):
            chunk = chunk.strip()
            if len(chunk) < 40:
                continue
            texts.append(chunk)
            metadatas.append({"source": filename, "page": page_number})

    if not texts:
        raise ValueError("No usable text chunks extracted from " + filename)

    return texts, metadatas
