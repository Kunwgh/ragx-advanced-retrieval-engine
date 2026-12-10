
import numpy as np

from src.embeddings.embedding_model import EmbeddingEngine


engine = EmbeddingEngine()

sentences = [
    "How can I apply for annual leave?",
    "What is the process for requesting vacation?",
    "What is the price of an iPhone?"
]

# Generate embeddings
embeddings = engine.embed_documents(sentences)

print("\nEMBEDDING RESULTS")
print("=================")

print("Number of sentences:", len(sentences))
print("Embedding matrix shape:", embeddings.shape)
print("Vector dimensions:", engine.dimension)

# Display a sample vector
print("\nFirst embedding:")
print(embeddings[0][:10])

# Calculate similarities
similarity_1 = engine.similarity(
    embeddings[0],
    embeddings[1]
)

similarity_2 = engine.similarity(
    embeddings[0],
    embeddings[2]
)

print("\nSIMILARITY RESULTS")
print("==================")

print(
    "Annual leave vs Vacation:",
    round(similarity_1, 4)
)

print(
    "Annual leave vs iPhone:",
    round(similarity_2, 4)
)
