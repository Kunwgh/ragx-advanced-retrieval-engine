
import hashlib
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.document_loader import DocumentRecord


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict


class DocumentChunker:

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 120
    ):

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be >= 0 and smaller than chunk_size"
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len
        )

    def split(
        self,
        documents: list[DocumentRecord]
    ) -> list[ChunkRecord]:

        chunks = []

        for document in documents:

            split_documents = self.splitter.create_documents(
                texts=[document.text],
                metadatas=[document.metadata]
            )

            for index, split_document in enumerate(split_documents):

                text = split_document.page_content

                metadata = {
                    **split_document.metadata,
                    "chunk_index": index,
                    "chunk_size": len(text)
                }

                identity = (
                    f"{metadata['source']}:"
                    f"{metadata.get('page')}:"
                    f"{index}:"
                    f"{text}"
                )

                chunk_id = hashlib.sha256(
                    identity.encode("utf-8")
                ).hexdigest()

                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=text,
                        metadata=metadata
                    )
                )

        return chunks
