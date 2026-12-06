import random
import statistics
from pathlib import Path

from triage_agent.schemas import DocumentChunk, RawDocument

RAW_PATH = Path("data/raw/corpus.jsonl")
FIXED_PATH = Path("data/processed/chunks_fixed.jsonl")
STRUCTURED_PATH = Path("data/processed/chunks_structured.jsonl")


def load_chunks(path: Path) -> list[DocumentChunk]:
    with path.open("r", encoding="utf-8") as f:
        return [DocumentChunk.model_validate_json(line) for line in f if line.strip()]


def summarize(name: str, chunks: list[DocumentChunk]) -> None:
    lengths = [c.char_count for c in chunks]
    print(f"\n=== {name} ===")
    print(f"Total chunks : {len(chunks)}")
    print(f"Min chars    : {min(lengths)}")
    print(f"Median chars : {int(statistics.median(lengths))}")
    print(f"Mean chars   : {int(statistics.mean(lengths))}")
    print(f"Max chars    : {max(lengths)}")

    rng = random.Random(42)
    samples = rng.sample(chunks, k=min(2, len(chunks)))
    for i, sample in enumerate(samples, start=1):
        print(f"\n--- {name} Sample {i} ({sample.chunk_id}) ---")
        print(f"Source: {sample.source_type} | Header: {sample.section_header or '(none)'}")
        print(sample.text[:450] + ("..." if len(sample.text) > 450 else ""))


def main() -> None:
    with RAW_PATH.open("r", encoding="utf-8") as f:
        docs = [RawDocument.model_validate_json(line) for line in f if line.strip()]

    issues = sum(1 for d in docs if d.source_type == "issue")
    tutorials = sum(1 for d in docs if d.source_type == "doc")
    print(f"Raw Corpus -> Total: {len(docs)} | Issues: {issues} | Docs: {tutorials}")

    fixed = load_chunks(FIXED_PATH)
    structured = load_chunks(STRUCTURED_PATH)

    summarize("Fixed Baseline Chunker", fixed)
    summarize("Markdown Recursive Chunker", structured)


if __name__ == "__main__":
    main()