
import numpy as np
import pytest

from src.embeddings.embedding_model import EmbeddingEngine


@pytest.fixture(scope="module")
def engine():
    return EmbeddingEngine()


def test_embedding_dimension(engine):
    assert engine.dimension == 384


def test_embedding_shape(engine):
    sentences = [
        "How can I apply for annual leave?",
        "What is the process for requesting vacation?"
    ]

    embeddings = engine.embed_documents(sentences)

    assert embeddings.shape == (2, 384)


def test_embeddings_are_normalized(engine):
    embedding = engine.embed_text(
        "How can I request annual leave?"
    )

    norm = np.linalg.norm(embedding)

    assert norm == pytest.approx(1.0, abs=1e-5)


def test_semantically_similar_sentences(engine):
    sentences = [
        "How can I apply for annual leave?",
        "What is the process for requesting vacation?",
        "What is the price of an iPhone?"
    ]

    embeddings = engine.embed_documents(sentences)

    related_similarity = engine.similarity(
        embeddings[0], embeddings[1]
    )

    unrelated_similarity = engine.similarity(
        embeddings[0], embeddings[2]
    )

    assert related_similarity > unrelated_similarity
