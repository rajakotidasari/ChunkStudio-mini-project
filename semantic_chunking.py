"""Exercise 4 - Semantic chunking with sentence embeddings.

1. Split the body text into sentences (headings are skipped).
2. Embed every sentence with all-MiniLM-L6-v2 (384-d, unit length).
3. Compute the cosine similarity between each sentence and the next one.
4. Where similarity drops below a threshold, the topic has probably
   changed: start a new chunk there.

The threshold defaults to the 20th percentile of all neighbour similarities,
so roughly the 20% sharpest drops become boundaries.

    python semantic_chunking.py                 # percentile threshold
    python semantic_chunking.py --threshold 0.2 # fixed threshold
"""
import argparse
import json
import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DOC = Path(__file__).parent / "data" / "sample_document.txt"


def split_sentences(text):
    """Sentences with character offsets. Heading lines (# ...) are skipped."""
    sentences = []
    for line in re.finditer(r"[^\n]+", text):
        if line.group().lstrip().startswith("#"):
            continue
        for s in re.finditer(r"[^.!?]+[.!?]+(?=\s|$)|[^.!?]+$", line.group()):
            if s.group().strip():
                lead = len(s.group()) - len(s.group().lstrip())
                start = line.start() + s.start() + lead
                sentences.append({"text": s.group().strip(), "start": start,
                                  "end": start + len(s.group().strip())})
    return sentences


def neighbour_similarities(model, sentences):
    vecs = model.encode([s["text"] for s in sentences], normalize_embeddings=True)
    # Vectors have length 1, so the dot product IS the cosine similarity.
    return [float(np.dot(vecs[i], vecs[i + 1])) for i in range(len(vecs) - 1)]


def semantic_chunks(text, sentences, sims, threshold):
    boundaries = [i + 1 for i, s in enumerate(sims) if s < threshold]  # new chunk starts here
    chunks, begin = [], 0
    for b in boundaries + [len(sentences)]:
        group = sentences[begin:b]
        start, end = group[0]["start"], group[-1]["end"]
        chunks.append({"text": " ".join(s["text"] for s in group), "start": start,
                       "end": end, "first_sentence": begin, "sentences": len(group),
                       "chars": len(" ".join(s["text"] for s in group))})
        begin = b
    return chunks, boundaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--percentile", type=float, default=20)
    args = p.parse_args()

    text = DOC.read_text(encoding="utf-8")
    sentences = split_sentences(text)
    sims = neighbour_similarities(SentenceTransformer(MODEL), sentences)
    threshold = (args.threshold if args.threshold is not None
                 else float(np.percentile(sims, args.percentile)))
    chunks, boundaries = semantic_chunks(text, sentences, sims, threshold)

    print(f"{len(sentences)} sentences, {len(sims)} neighbour similarities")
    print(f"similarity min {min(sims):.3f} / mean {np.mean(sims):.3f} / max {max(sims):.3f}")
    print(f"threshold {threshold:.3f} -> {len(boundaries)} boundaries -> {len(chunks)} chunks\n")
    for i, s in enumerate(sims):
        cut = "  <-- boundary" if s < threshold else ""
        print(f"  s{i:02d}->s{i + 1:02d}  {s:6.3f}{cut}")
    print()
    for i, c in enumerate(chunks):
        print(f"[{i:02d}] {c['sentences']} sentences | {c['text'][:70]}...")

    out = Path(__file__).parent / "output" / "semantic.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "strategy": "semantic", "model": MODEL, "unit": "sentences",
        "params": {"threshold": threshold, "percentile": args.percentile
                   if args.threshold is None else None},
        "sentences": sentences, "similarities": sims, "boundaries": boundaries,
        "chunks": chunks,
    }, indent=1), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
