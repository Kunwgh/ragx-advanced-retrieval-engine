
from pathlib import Path
from dataclasses import dataclass
from typing import List

from pypdf import PdfReader
from docx import Document as DocxDocument


@dataclass
class DocumentRecord:
    text: str
    metadata: dict


class DocumentLoader:

    SUPPORTED_FORMATS = {".pdf", ".docx", ".txt"}

    def load(self, file_path: str) -> List[DocumentRecord]:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {extension}"
            )

        if extension == ".pdf":
            return self._load_pdf(path)

        elif extension == ".docx":
            return self._load_docx(path)

        elif extension == ".txt":
            return self._load_txt(path)

    def _load_pdf(self, path: Path) -> List[DocumentRecord]:

        reader = PdfReader(str(path))
        records = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if not text.strip():
                continue

            records.append(
                DocumentRecord(
                    text=text.strip(),
                    metadata={
                        "source": path.name,
                        "page": page_number,
                        "file_type": "pdf"
                    }
                )
            )

        return records

    def _load_docx(self, path: Path) -> List[DocumentRecord]:

        document = DocxDocument(str(path))

        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        # Also extract content from tables.
        tables = []

        for table in document.tables:
            for row in table.rows:
                tables.append(
                    " | ".join(cell.text.strip() for cell in row.cells)
                )

        text = "\n".join(paragraphs + tables)

        return [
            DocumentRecord(
                text=text,
                metadata={
                    "source": path.name,
                    "page": None,
                    "file_type": "docx"
                }
            )
        ] if text.strip() else []

    def _load_txt(self, path: Path) -> List[DocumentRecord]:

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        if not text.strip():
            return []

        return [
            DocumentRecord(
                text=text.strip(),
                metadata={
                    "source": path.name,
                    "page": None,
                    "file_type": "txt"
                }
            )
        ]
