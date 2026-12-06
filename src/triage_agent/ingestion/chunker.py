import re
from pathlib import Path

from triage_agent.schemas import DocumentChunk, RawDocument

RAW_CORPUS_PATH = Path("data/raw/corpus.jsonl")
FIXED_OUT_PATH = Path("data/processed/chunks_fixed.jsonl")
STRUCTURED_OUT_PATH = Path("data/processed/chunks_structured.jsonl")


def load_raw_documents(path: Path) -> list[RawDocument]:
    """Read RawDocument records line-by-line from a JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return [RawDocument.model_validate_json(line) for line in f if line.strip()]


def save_chunks(chunks: list[DocumentChunk], path: Path) -> None:
    """Write DocumentChunk records line-by-line to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.model_dump_json() + "\n")


def fixed_chunker(
    doc: RawDocument,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Baseline: fixed-window character slicing with overlap."""
    full_text = f"{doc.title}\n\n{doc.body}".strip()
    step = chunk_size - overlap
    chunks: list[DocumentChunk] = []

    for idx, start in enumerate(range(0, len(full_text), step)):
        piece = full_text[start : start + chunk_size].strip()
        if not piece:
            continue

        chunks.append(
            DocumentChunk(
                chunk_id=f"{doc.doc_id}_fixed_{idx}",
                doc_id=doc.doc_id,
                source_type=doc.source_type,
                title=doc.title,
                section_header="",
                labels=doc.labels,
                url=doc.url,
                text=piece,
                char_count=len(piece),
            )
        )
        if start + chunk_size >= len(full_text):
            break

    return chunks


def _split_markdown_sections(body: str) -> list[tuple[str, str]]:
    """Split Markdown text into (section_header, section_body) pairs, ignoring code fences."""
    sections: list[tuple[str, str]] = []
    current_header = ""
    current_lines: list[str] = []
    in_code_block = False

    for line in body.splitlines():
        if line.lstrip().startswith("```"):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        heading_match = None if in_code_block else re.match(r"^#{1,3}\s+(.+)$", line)
        if heading_match:
            section_text = "\n".join(current_lines).strip()
            if section_text:
                sections.append((current_header, section_text))
            current_header = heading_match.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)

    tail_text = "\n".join(current_lines).strip()
    if tail_text:
        sections.append((current_header, tail_text))

    return sections or [("", body.strip())]

def _merge_small_sections(
    sections: list[tuple[str, str]],
    max_chars: int = 1000,
    min_section_chars: int = 300,
) -> list[tuple[str, str]]:
    """Merge tiny adjacent sections (like GitHub issue template metadata) into fuller chunks."""
    if not sections:
        return []

    merged: list[tuple[str, str]] = [sections[0]]
    for header, body in sections[1:]:
        prev_header, prev_body = merged[-1]
        formatted_next = f"### {header}\n{body}" if header else body
        combined = f"{prev_body}\n\n{formatted_next}"

        if (len(prev_body) < min_section_chars or len(body) < min_section_chars) and len(
            combined
        ) <= max_chars:
            merged[-1] = (prev_header or header, combined)
        else:
            merged.append((header, body))

    return merged

def _split_text_recursively(
    text: str,
    max_chars: int,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Break text into atomic pieces each <= max_chars using prioritized separators."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    if not separators:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    sep = separators[0]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_text_recursively(text, max_chars, separators[1:])

    atomic: list[str] = []
    for idx, part in enumerate(parts):
        piece = f"{part}." if sep == ". " and idx < len(parts) - 1 else part
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= max_chars:
            atomic.append(piece)
        else:
            atomic.extend(_split_text_recursively(piece, max_chars, separators[1:]))
    return atomic


def _pack_with_overlap(pieces: list[str], max_chars: int, overlap: int) -> list[str]:
    """Pack atomic pieces up to max_chars while preserving clean word-boundary overlap."""
    packed: list[str] = []
    current = ""

    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 1 + len(piece) <= max_chars:
            current = f"{current}\n{piece}"
        else:
            packed.append(current.strip())
            tail = current[-overlap:] if overlap > 0 else ""
            first_space = tail.find(" ")
            if first_space != -1:
                tail = tail[first_space + 1 :]
            tail = tail.strip()

            if tail and len(tail) + 1 + len(piece) <= max_chars:
                current = f"{tail}\n{piece}"
            else:
                current = piece

    if current.strip():
        packed.append(current.strip())

    return packed


def markdown_recursive_chunker(
    doc: RawDocument,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[DocumentChunk]:
    """Improved: structure-aware Markdown header + recursive separator chunker."""
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    raw_sections = _split_markdown_sections(doc.body)
    sections = _merge_small_sections(raw_sections, max_chars=max_chars - 150)

    for section_header, section_body in sections:
        prefix = f"[{doc.source_type.upper()}] {doc.title}"
        if section_header:
            prefix = f"{prefix} | Section: {section_header}"

        # Reserve space for the context prefix so total length stays within max_chars
        body_budget = max(300, max_chars - len(prefix) - 2)
        atomic_pieces = _split_text_recursively(section_body, body_budget)
        packed_pieces = _pack_with_overlap(atomic_pieces, body_budget, overlap)

        for piece in packed_pieces:
            full_text = f"{prefix}\n\n{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}_struct_{chunk_idx}",
                    doc_id=doc.doc_id,
                    source_type=doc.source_type,
                    title=doc.title,
                    section_header=section_header,
                    labels=doc.labels,
                    url=doc.url,
                    text=full_text,
                    char_count=len(full_text),
                )
            )
            chunk_idx += 1

    return chunks


def main() -> None:
    docs = load_raw_documents(RAW_CORPUS_PATH)

    fixed_chunks: list[DocumentChunk] = []
    structured_chunks: list[DocumentChunk] = []

    for doc in docs:
        fixed_chunks.extend(fixed_chunker(doc))
        structured_chunks.extend(markdown_recursive_chunker(doc))

    save_chunks(fixed_chunks, FIXED_OUT_PATH)
    save_chunks(structured_chunks, STRUCTURED_OUT_PATH)

    print(f"Loaded {len(docs)} raw documents.")
    print(f"Saved {len(fixed_chunks)} fixed chunks -> {FIXED_OUT_PATH}")
    print(f"Saved {len(structured_chunks)} structured chunks -> {STRUCTURED_OUT_PATH}")


if __name__ == "__main__":
    main()