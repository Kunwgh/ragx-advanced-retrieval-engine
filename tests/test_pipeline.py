
from pathlib import Path

import numpy as np
import pytest

from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
from src.embeddings.embedding_model import EmbeddingEngine


@pytest.fixture(scope="module")
def pipeline_result():
    loader = DocumentLoader()

    documents = loader.load(
        "data/documents/employee_policy.txt"
    )

    chunker = DocumentChunker(
        chunk_size=150,
        chunk_overlap=30
    )

    chunks = chunker.split(documents)

    engine = EmbeddingEngine()

    texts = [chunk.text for chunk in chunks]
    embeddings = engine.embed_documents(texts)

    return documents, chunks, embeddings


def test_pipeline_loads_documents(pipeline_result):
    documents, _, _ = pipeline_result

    assert len(documents) > 0


def test_pipeline_generates_embeddings(pipeline_result):
    _, chunks, embeddings = pipeline_result

    assert len(chunks) == embeddings.shape[0]
    assert embeddings.shape[1] == 384


def test_pipeline_vectors_are_normalized(pipeline_result):
    _, _, embeddings = pipeline_result

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_pipeline_preserves_source_metadata(pipeline_result):
    _, chunks, _ = pipeline_result

    assert all(
        chunk.metadata.get("source")
        for chunk in chunks
    )
