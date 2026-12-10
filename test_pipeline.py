
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker
from src.embeddings.embedding_model import EmbeddingEngine


# Step 1: Load documents
loader = DocumentLoader()

documents = loader.load(
    "data/documents/employee_policy.txt"
)


# Step 2: Generate chunks
chunker = DocumentChunker(
    chunk_size=150,
    chunk_overlap=30
)

chunks = chunker.split(documents)


# Step 3: Initialize embedding engine
engine = EmbeddingEngine()


# Step 4: Extract chunk text
chunk_texts = [chunk.text for chunk in chunks]


# Step 5: Generate embeddings
vectors = engine.embed_documents(chunk_texts)


# Step 6: Verify the results
print("\nPIPELINE RESULTS")
print("================")

print("Documents:", len(documents))
print("Chunks:", len(chunks))
print("Vectors:", vectors.shape)

for chunk, vector in zip(chunks, vectors):

    print("\nChunk ID:", chunk.chunk_id[:16])
    print("Source:", chunk.metadata["source"])
    print("Vector dimensions:", len(vector))
    print("Vector norm:", round(float(vector @ vector) ** 0.5, 4))
