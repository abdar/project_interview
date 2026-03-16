from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
import re


@dataclass
class Document:
    doc_id: str
    content: str
    metadata: dict


class DocumentLoader:
    def __init__(self, base_dir: Path, chunk_size: int = 1200, overlap: int = 150) -> None:
        self.base_dir = Path(base_dir)
        self.chunk_size = max(200, chunk_size)
        self.overlap = max(0, min(overlap, self.chunk_size - 1))

    def load_documents(self, extensions: Iterable[str] = (".md", ".txt")) -> List[Document]:
        documents: List[Document] = []
        for file_path in sorted(self.base_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in extensions:
                continue

            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue

            if file_path.suffix.lower() == ".md":
                text = _normalize_markdown(text)

            chunks = _chunk_text(text, self.chunk_size, self.overlap)
            rel_path = file_path.relative_to(self.base_dir)
            category = rel_path.parts[0] if len(rel_path.parts) > 1 else "unknown"

            for idx, chunk in enumerate(chunks):
                doc_id = f"{rel_path.as_posix()}::chunk{idx}"
                metadata = {
                    "filename": file_path.name,
                    "category": category,
                    "source_path": str(rel_path.as_posix()),
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                }
                documents.append(Document(doc_id=doc_id, content=chunk, metadata=metadata))

        return documents


def _chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = " ".join(text.split())
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)

    return chunks


def _normalize_markdown(text: str) -> str:
    lines = text.splitlines()
    output_lines: List[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        next_line = lines[index + 1] if index + 1 < len(lines) else ""

        if _looks_like_table_header(line, next_line):
            table_text, next_index = _consume_table(lines, index)
            output_lines.append(table_text)
            index = next_index
            continue

        output_lines.append(line)
        index += 1

    return "\n".join(output_lines)


def _looks_like_table_header(line: str, divider_line: str) -> bool:
    if "|" not in line or "|" not in divider_line:
        return False

    divider_cells = [cell.strip() for cell in divider_line.strip("|").split("|")]
    if not divider_cells:
        return False

    return all(re.fullmatch(r":?-{3,}:?", cell) for cell in divider_cells)


def _consume_table(lines: List[str], start_index: int) -> tuple[str, int]:
    header_line = lines[start_index]
    divider_line = lines[start_index + 1]
    headers = _parse_table_row(header_line)

    rows: List[List[str]] = []
    index = start_index + 2
    while index < len(lines):
        row_line = lines[index].strip()
        if "|" not in row_line or not row_line:
            break
        if _looks_like_table_header(row_line, divider_line):
            break
        rows.append(_parse_table_row(row_line))
        index += 1

    table_lines: List[str] = ["Table:"]
    table_lines.append("Columns: " + ", ".join(headers))
    for row in rows:
        padded = row + [""] * (len(headers) - len(row))
        pairs = [f"{header}={value}" for header, value in zip(headers, padded)]
        table_lines.append("Row: " + "; ".join(pairs))

    return "\n".join(table_lines), index


def _parse_table_row(line: str) -> List[str]:
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    return [cell for cell in cells if cell]
