"""Exercise 3 - Structure-based chunking using headings and paragraphs.

1. Split the document into sections at Markdown headings (# and ##).
2. Split each section into paragraphs (blank lines).
3. Merge neighbouring paragraphs of the SAME section while they fit in
   max_chars. A chunk never crosses a heading, and each chunk keeps its
   heading path as metadata. (Structure chunking does not use overlap.)

    python structure_chunking.py --max-chars 600
"""
import argparse
import json
import re
from pathlib import Path

DOC = Path(__file__).parent / "data" / "sample_document.txt"
HEADING = re.compile(r"^(#{1,6}) (.+)$", re.MULTILINE)


def paragraphs_with_offsets(text, start, end):
    """Yield (start, end) of each non-empty paragraph in text[start:end]."""
    for m in re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", text[start:end], re.DOTALL):
        yield start + m.start(), start + m.end()


def structure_chunks(text, max_chars=600):
    headings = list(HEADING.finditer(text))
    chunks, path = [], {}
    for i, h in enumerate(headings):
        level, title = len(h.group(1)), h.group(2).strip()
        path = {k: v for k, v in path.items() if k < level}
        path[level] = title
        heading_path = " > ".join(path[k] for k in sorted(path))
        body_end = headings[i + 1].start() if i + 1 < len(headings) else len(text)

        group = []  # paragraphs waiting to be merged: list of (start, end)
        for p_start, p_end in paragraphs_with_offsets(text, h.end(), body_end):
            if group and p_end - group[0][0] > max_chars:
                chunks.append(_make(text, group, heading_path))
                group = []
            group.append((p_start, p_end))
        if group:
            chunks.append(_make(text, group, heading_path))
    return chunks


def _make(text, group, heading_path):
    start, end = group[0][0], group[-1][1]
    return {"text": text[start:end], "start": start, "end": end, "chars": end - start,
            "heading": heading_path, "paragraphs": len(group)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-chars", type=int, default=600)
    args = p.parse_args()

    text = DOC.read_text(encoding="utf-8")
    chunks = structure_chunks(text, args.max_chars)

    print(f"Document: {len(text)} characters, {len(HEADING.findall(text))} headings")
    print(f"max_chars {args.max_chars} -> {len(chunks)} chunks\n")
    for i, c in enumerate(chunks):
        print(f"[{i:02d}] {c['chars']:4d} chars, {c['paragraphs']} para | {c['heading']}")

    out = Path(__file__).parent / "output" / "structure.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "strategy": "structure", "unit": "characters",
        "params": {"max_chars": args.max_chars}, "chunks": chunks,
    }, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
