"""Build the QRD 2027 paper PDF from paper/qrd2027.html.

Citations are written as [@key, @key]; references as <p data-key="key">. This numbers the references in order of first
citation, writes paper/qrd2027_built.html and prints it to paper/qrd2027.pdf with headless Chrome.

    python paper/make_figures.py   # only when results change (needs PYTHONPATH=src)
    python paper/build.py
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC, BUILT, PDF = HERE / "qrd2027.html", HERE / "qrd2027_built.html", HERE / "qrd2027.pdf"
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium"]


def main() -> None:
    s = SRC.read_text(encoding="utf-8")
    head, refs = s.split("<h2>References</h2>")
    entries = dict(re.findall(r'<p data-key="(\w+)">(.*?)</p>', refs, flags=re.S))
    order: list[str] = []
    for group in re.findall(r"\[(@[^\]]+)\]", head):
        for k in re.findall(r"@(\w+)", group):
            if k not in entries:
                sys.exit(f"unknown citation key: {k}")
            if k not in order:
                order.append(k)
    unused = sorted(set(entries) - set(order))
    if unused:
        sys.exit(f"references never cited: {unused}")
    num = {k: i + 1 for i, k in enumerate(order)}

    def cite(m: re.Match) -> str:
        ns = sorted(num[k] for k in re.findall(r"@(\w+)", m.group(1)))
        return "[" + ", ".join(map(str, ns)) + "]"

    head = re.sub(r"\[(@[^\]]+)\]", cite, head)
    body = "\n".join(f"<p>[{num[k]}] {entries[k]}</p>" for k in order)
    tail = refs[refs.index("</div>"):]  # closes the refs div and everything after it
    start = refs[: refs.index('<div class="refs">') + len('<div class="refs">')]
    BUILT.write_text(head + "<h2>References</h2>" + start + "\n" + body + "\n" + tail, encoding="utf-8")

    exe = next((c for c in CHROME if Path(c).exists() or shutil.which(c)), None)
    if exe is None:
        sys.exit("Chrome or Edge not found; open qrd2027_built.html in a browser and print to PDF.")
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={PDF}", BUILT.as_uri()], check=True, capture_output=True)
    print(f"{len(order)} references; wrote {PDF}")


if __name__ == "__main__":
    main()
