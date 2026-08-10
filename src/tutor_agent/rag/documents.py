from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".docx", ".md", ".txt", ".xlsx", ".xlsm"}


class DocumentExtractionError(ValueError):
    pass


@dataclass(frozen=True)
class SourceSection:
    text: str
    location: str


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    location: str
    index: int


def extract_sections(path: Path) -> list[SourceSection]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DocumentExtractionError(f"Unsupported file type '{suffix}'. Supported: {supported}")

    if suffix in {".md", ".txt"}:
        return _extract_text(path)
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    return _extract_excel(path)


def content_hash(sections: list[SourceSection]) -> str:
    content = "\n".join(f"{section.location}\n{section.text}" for section in sections)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def chunk_sections(
    sections: list[SourceSection], *, chunk_size: int, overlap: int
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for section in sections:
        normalized = _normalize(section.text)
        if not normalized:
            continue
        start = 0
        while start < len(normalized):
            end = min(start + chunk_size, len(normalized))
            if end < len(normalized):
                breakpoint = normalized.rfind("\n", start + chunk_size // 2, end)
                if breakpoint == -1:
                    breakpoint = normalized.rfind("。", start + chunk_size // 2, end)
                if breakpoint == -1:
                    breakpoint = normalized.rfind(". ", start + chunk_size // 2, end)
                if breakpoint > start:
                    end = breakpoint + 1
            text = normalized[start:end].strip()
            if text:
                chunks.append(
                    DocumentChunk(text=text, location=section.location, index=len(chunks))
                )
            if end >= len(normalized):
                break
            start = max(end - overlap, start + 1)
    return chunks


def _extract_text(path: Path) -> list[SourceSection]:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            text = path.read_text(encoding=encoding)
            return [SourceSection(text=text, location="Text")]
        except UnicodeDecodeError:
            continue
    raise DocumentExtractionError(f"Unable to decode '{path.name}' as text.")


def _extract_pdf(path: Path) -> list[SourceSection]:
    try:
        reader = PdfReader(str(path))
        sections = [
            SourceSection(text=page.extract_text() or "", location=f"Page {number}")
            for number, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read PDF '{path.name}': {exc}") from exc
    return [section for section in sections if section.text.strip()]


def _extract_docx(path: Path) -> list[SourceSection]:
    try:
        document = Document(str(path))
        text = "\n".join(
            paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
        )
        for table_index, table in enumerate(document.tables, start=1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            text += f"\nTable {table_index}\n" + "\n".join(rows)
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read DOCX '{path.name}': {exc}") from exc
    return [SourceSection(text=text, location="Document")]


def _extract_excel(path: Path) -> list[SourceSection]:
    try:
        workbook = load_workbook(path, read_only=True, data_only=True)
        sections: list[SourceSection] = []
        for worksheet in workbook.worksheets:
            rows = []
            for row in worksheet.iter_rows(values_only=True):
                values = [
                    str(value).strip() for value in row if value is not None and str(value).strip()
                ]
                if values:
                    rows.append(" | ".join(values))
            if rows:
                sections.append(
                    SourceSection(text="\n".join(rows), location=f"Sheet: {worksheet.title}")
                )
        workbook.close()
        return sections
    except Exception as exc:
        raise DocumentExtractionError(f"Could not read Excel file '{path.name}': {exc}") from exc


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
