"""Exercise 1 - Fixed-size token chunking (sliding window).

The text is tokenized with the all-MiniLM-L6-v2 tokenizer. A window of
`chunk_size` tokens slides over the token list, moving forward by
`chunk_size - overlap` tokens each step.

    python fixed_size.py --chunk-size 100 --overlap 20
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DOC = Path(__file__).parent / "data" / "sample_document.txt"


def tokenize(text):
    """Return the tokens plus the character span (start, end) of each token."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return tokenizer.convert_ids_to_tokens(enc["input_ids"]), enc["offset_mapping"]


def fixed_size_chunks(text, offsets, chunk_size=100, overlap=20):
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError("Need chunk_size >= 1 and 0 <= overlap < chunk_size.")
    step = chunk_size - overlap
    chunks = []
    for first in range(0, len(offsets), step):
        last = min(first + chunk_size, len(offsets)) - 1
        start, end = offsets[first][0], offsets[last][1]
        chunks.append({"text": text[start:end], "start": start, "end": end,
                       "first_token": first, "tokens": last - first + 1})
        if last == len(offsets) - 1:
            break
    return chunks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--overlap", type=int, default=20)
    args = p.parse_args()

    text = DOC.read_text(encoding="utf-8")
    tokens, offsets = tokenize(text)
    chunks = fixed_size_chunks(text, offsets, args.chunk_size, args.overlap)

    print(f"Document: {len(text)} characters -> {len(tokens)} tokens")
    print(f"First 12 tokens: {tokens[:12]}")
    print(f"Window {args.chunk_size} tokens, overlap {args.overlap} -> {len(chunks)} chunks\n")
    for i, c in enumerate(chunks):
        preview = " ".join(c["text"].split())
        print(f"[{i:02d}] tokens {c['first_token']:4d}-{c['first_token'] + c['tokens'] - 1:4d} "
              f"({c['tokens']:3d}) | {preview[:60]}...{preview[-25:]}")

    out = Path(__file__).parent / "output" / "fixed_size.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "strategy": "fixed_size", "unit": "tokens", "model": MODEL,
        "params": {"chunk_size": args.chunk_size, "overlap": args.overlap},
        "token_count": len(tokens), "tokens": tokens,
        "offsets": [list(o) for o in offsets], "chunks": chunks,
    }, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
