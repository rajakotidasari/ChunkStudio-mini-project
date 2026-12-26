"""Exercise 2 - Recursive chunking with LangChain RecursiveCharacterTextSplitter.

The splitter tries the separators in order: paragraph break, line break,
space, and finally single characters. It only falls back to a finer
separator when a piece is still longer than chunk_size. Small pieces are
merged back together up to chunk_size, keeping up to `overlap` characters
from the end of the previous chunk.

    python recursive_chunking.py --chunk-size 500 --overlap 80
"""
import argparse
import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

DOC = Path(__file__).parent / "data" / "sample_document.txt"
SEPARATORS = ["\n\n", "\n", " ", ""]


def recursive_chunks(text, chunk_size=500, overlap=80):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, separators=SEPARATORS)
    chunks, cursor = [], 0
    for piece in splitter.split_text(text):
        start = text.find(piece, cursor)      # locate the chunk in the original text
        cursor = start + 1
        chunks.append({"text": piece, "start": start, "end": start + len(piece),
                       "chars": len(piece)})
    return chunks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--overlap", type=int, default=80)
    args = p.parse_args()

    text = DOC.read_text(encoding="utf-8")
    chunks = recursive_chunks(text, args.chunk_size, args.overlap)

    print(f"Document: {len(text)} characters")
    print(f"chunk_size {args.chunk_size} chars, overlap {args.overlap} -> {len(chunks)} chunks\n")
    for i, c in enumerate(chunks):
        shared = 0
        if i and c["start"] < chunks[i - 1]["end"]:
            shared = chunks[i - 1]["end"] - c["start"]
        preview = " ".join(c["text"].split())
        print(f"[{i:02d}] chars {c['start']:5d}-{c['end']:5d} ({c['chars']:3d}, "
              f"overlap {shared:2d}) | {preview[:55]}...")

    out = Path(__file__).parent / "output" / "recursive.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "strategy": "recursive", "unit": "characters", "separators": SEPARATORS,
        "params": {"chunk_size": args.chunk_size, "overlap": args.overlap},
        "chunks": chunks,
    }, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
