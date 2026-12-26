"""Embed the actual Python results into chunking.html so it works standalone.

Run the four exercises first (they write output/*.json), then:

    python build_html.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPTS = ["fixed_size.py", "recursive_chunking.py", "structure_chunking.py", "semantic_chunking.py"]
OUTPUTS = {"fixed": "fixed_size.json", "recursive": "recursive.json",
           "structure": "structure.json", "semantic": "semantic.json"}


def main():
    data = {"document": (ROOT / "data" / "sample_document.txt").read_text(encoding="utf-8")}
    for key, name in OUTPUTS.items():
        path = ROOT / "output" / name
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run the four Python exercises first.")
        data[key] = json.loads(path.read_text(encoding="utf-8"))
    data["sources"] = {s: (ROOT / s).read_text(encoding="utf-8") for s in SCRIPTS}

    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html_path = ROOT / "chunking.html"
    html = html_path.read_text(encoding="utf-8")
    pattern = re.compile(r'(<script id="chunk-data" type="application/json">).*?(</script>)', re.DOTALL)
    if not pattern.search(html):
        raise SystemExit("Data placeholder not found in chunking.html")
    html = pattern.sub(lambda m: m.group(1) + payload + m.group(2), html, count=1)
    html_path.write_text(html, encoding="utf-8")
    print(f"Embedded {len(payload) / 1024:.1f} KB of Python results into {html_path.name}")


if __name__ == "__main__":
    main()
