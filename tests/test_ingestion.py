
from pathlib import Path

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker


SAMPLE_DOCUMENT = Path("data/documents/employee_policy.txt")


def test_document_loader_loads_text_file():
    loader = DocumentLoader()

    documents = loader.load(str(SAMPLE_DOCUMENT))

    assert len(documents) > 0
    assert "annual paid leave" in documents[0].text.lower()
    assert documents[0].metadata["file_type"] == "txt"


def test_chunker_generates_chunks():
    loader = DocumentLoader()
    documents = loader.load(str(SAMPLE_DOCUMENT))

    chunker = DocumentChunker(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = chunker.split(documents)

    assert len(chunks) > 0
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.chunk_id for chunk in chunks)


def test_chunk_metadata_contains_index():
    loader = DocumentLoader()
    documents = loader.load(str(SAMPLE_DOCUMENT))

    chunker = DocumentChunker(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = chunker.split(documents)

    assert all("chunk_index" in chunk.metadata for chunk in chunks)
 