from pathlib import Path

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
import os


DOCUMENT_DIR = Path("data/documents")
EXTENSIONS = {".txt", ".pdf", ".docx"}
CHUNK_SIZE = int(os.environ.get("RAGX_CHUNK_SIZE", 150))
CHUNK_OVERLAP = int(os.environ.get("RAGX_CHUNK_OVERLAP", 30))


def load_corpus_chunks(document_dir=DOCUMENT_DIR):
    """Load and chunk every supported document in the folder (one config for all scripts)."""
    document_dir = Path(document_dir)
    paths = sorted(p for p in document_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise SystemExit(f"No documents found in {document_dir}")

    loader = DocumentLoader()
    documents = []
    for path in paths:
        documents.extend(loader.load(str(path)))

    print(f"Loaded {len(paths)} files -> {len(documents)} documents")
    chunker = DocumentChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return chunker.split(documents)