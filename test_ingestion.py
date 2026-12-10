
from src.ingestion.document_loader import DocumentLoader
from src.ingestion.chunking import DocumentChunker


# 1. Load document
loader = DocumentLoader()

documents = loader.load(
    "data/documents/employee_policy.txt"
)

print("\nDOCUMENT INGESTION")
print("==================")

print(f"Documents loaded: {len(documents)}")

for document in documents:
    print("Metadata:", document.metadata)
    print("Extracted text:", document.text)


# 2. Split into chunks
chunker = DocumentChunker(
    chunk_size=150,
    chunk_overlap=30
)

chunks = chunker.split(documents)

print("\nCHUNKING RESULTS")
print("================")

print(f"Total chunks: {len(chunks)}")

for chunk in chunks:

    print("\nChunk ID:", chunk.chunk_id[:16])
    print("Metadata:", chunk.metadata)
    print("Content:", chunk.text)
    print("-" * 50)
