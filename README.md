# ✂️ ChunkStudio – Interactive Document Chunking Visualizer

ChunkStudio shows how RAG systems split documents into chunks before embedding them. Four small Python exercises chunk the same sample document with four strategies. A standalone HTML page, [chunking.html](chunking.html), animates the results, lets you change the parameters and explains what happens.

> The sample document is **synthetic**. Helios Labs is a fictional company.

## What's inside

| File | Purpose |
|---|---|
| [chunking.html](chunking.html) | Standalone interactive visualizer: no server, no build step, no external libraries. Works on GitHub Pages. |
| [fixed_size.py](fixed_size.py) | Exercise 1: fixed-size **token** windows using the all-MiniLM-L6-v2 tokenizer |
| [recursive_chunking.py](recursive_chunking.py) | Exercise 2: LangChain `RecursiveCharacterTextSplitter` |
| [structure_chunking.py](structure_chunking.py) | Exercise 3: split at Markdown headings, merge paragraphs within a section |
| [semantic_chunking.py](semantic_chunking.py) | Exercise 4: sentence embeddings, neighbour cosine similarity, threshold boundaries |
| [build_html.py](build_html.py) | Embeds the actual Python outputs and source code into `chunking.html` |
| [data/sample_document.txt](data/sample_document.txt) | Shared sample document: 4,610 characters, 914 tokens, 9 headings |

## Setup (Windows PowerShell)

```powershell
cd ChunkStudio
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Run the four exercises (each prints its chunks and writes output/<name>.json)
python fixed_size.py --chunk-size 100 --overlap 20
python recursive_chunking.py --chunk-size 500 --overlap 80
python structure_chunking.py --max-chars 600
python semantic_chunking.py            # or: --threshold 0.2

# Embed the results in the HTML page
python build_html.py

# Open the visualizer
start chunking.html
```

`chunking.html` already contains the results, so you can open it straight away without running anything. The Python steps are only needed to regenerate them.

**GitHub Pages:** push the folder, enable Pages for the branch, and open `https://<user>.github.io/<repo>/chunking.html`.

## The visualizer

- **Strategy selector** for fixed-size, recursive, structure-based and semantic chunking
- **Chunk size, overlap and similarity-threshold sliders** (each strategy shows only the controls it supports)
- **Play / pause / step / replay / show all**: chunks appear one at a time
- **Document map (SVG):** where each chunk sits in the document, on alternating rows so overlaps are visible, with an animated sliding-window frame
- **Document preview** with colour-coded chunks, striped **overlap** regions, and ✂ markers at semantic boundaries
- **Chunk cards** with size, overlap and shared text highlighted; hovering a card highlights the chunk in the document
- **Statistics:** chunk count, average/min/max size, duplication factor, and (for semantic) how many boundaries land on a real heading
- **Live warnings** for chunks that are too small, too large, over the 256-token model limit, or heavily overlapping, plus "Show me" presets for each pitfall
- Explanations of tokenization, sliding windows, overlap, natural and semantic boundaries; an engineering analysis of each strategy; and the full Python source

### Browser simulation vs. actual Python results

Every view is labelled with where its numbers come from:

| Mode / strategy | What the browser does |
|---|---|
| **Actual Python result** (any strategy) | Shows the precomputed output of the Python script at its default settings. Sliders are locked. |
| Fixed-size: simulation mode | Runs the same sliding-window algorithm over the **real tokenizer offsets** exported by Python |
| Recursive: simulation mode | JavaScript port of LangChain's `RecursiveCharacterTextSplitter` |
| Structure: simulation mode | JavaScript port of `structure_chunking.py` |
| Semantic: simulation mode | Uses the **real similarity scores** from Python; only the threshold is applied in the browser |

**Parity check:** I compared the JavaScript implementations in the browser with the Python code at 15 settings: recursive at 500/80, 80/10, 200/0, 400/300, 1000/150 and 2000/100; structure at 100, 300, 600, 1000 and 2000 characters; fixed-size at 100/20, 20/4 and 300/30; and semantic at its default threshold. All 15 produced **identical chunk boundaries**. Testing also caught one discrepancy, which is now fixed: the threshold slider used to round Python's threshold of 0.1578 up to 0.160, which added an extra boundary.

## Actual Python results (default settings)

| Strategy | Parameters | Chunks | Sizes |
|---|---|---|---|
| Fixed-size tokens | 100 tokens, 20 overlap | 12 | 100 tokens each, last one 34 |
| Recursive (LangChain) | 500 chars, 80 overlap | 16 | 208–483 chars |
| Structure-based | max 600 chars | 10 | 137–582 chars |
| Semantic | threshold 0.158 (20th percentile) | 11 | 1–13 sentences |

Observations from the actual output:

- **Fixed-size cuts through words.** One chunk begins with `d problem`, because the tokenizer split "unplanned" into word-pieces and the window started on the last one.
- **Recursive overlap isn't guaranteed.** Even with overlap set to 80, 8 of the 15 neighbouring pairs share no text. LangChain only repeats text when it merges small pieces, and whole paragraphs that fit on their own are never repeated. The other 7 pairs share 14–26 characters.
- **Structure chunks follow the outline.** No chunk crosses a heading. The one section longer than 600 characters (Responding to Incidents) is split into two chunks at its paragraph break.
- **Semantic boundaries are only partly aligned with topics.** The 49 sentences give 48 neighbour similarities, ranging from 0.028 to 0.557 (mean 0.268). At the 20th-percentile threshold (0.158) there are 10 boundaries: **4 of the 8 real section changes** were detected, 2 boundaries fall on paragraph breaks, and 4 fall mid-paragraph. One chunk spans 13 sentences across three sections, because the similarity at two section changes stayed above the threshold (0.235 and 0.332).

## Engineering analysis

No strategy is universally best. The visualizer covers each in more depth.

| | Fixed-size tokens | Recursive | Structure-based | Semantic |
|---|---|---|---|---|
| **Algorithm** | Sliding window of N tokens, step N − overlap | Split on the coarsest separator present, recurse on oversized pieces, merge up to size with overlap | Split at headings, then paragraphs; merge within a section | Embed sentences; cut where neighbour similarity < threshold |
| **Advantages** | Simple, fast, exact token budget | Respects natural boundaries plus a size limit; a solid default | Matches the author's structure; heading path as metadata | Finds topic shifts without headings |
| **Disadvantages** | Cuts sentences and words; ignores layout | Character-based by default; can mix two sections | Needs clean structure; uneven sizes | Slower (one embedding per sentence); threshold tuning; uneven sizes |
| **Suitable documents** | Transcripts, logs, OCR text | General prose, wikis, emails | Policies, manuals, Markdown/HTML docs | Long unstructured text with topic changes |
| **RAG use cases** | Baselines, huge corpora, strict token budgets | General-purpose pipelines | Documentation search with section citations | Quality-focused pipelines, usually with a max-size cap |

## Limitations

- One short sample document. Strategy behaviour depends heavily on the corpus, so the results shouldn't be generalized.
- Sentence splitting in the semantic exercise is a simple regular expression.
- Structure detection only understands Markdown `#` headings.
- This project compares chunking only. It deliberately doesn't measure retrieval quality and uses no vector database.

## License

Provided for educational and portfolio purposes.
