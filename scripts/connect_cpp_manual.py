"""Give the standalone C++ pages the navigation and reader of the built manual."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil

TRACKER = re.compile(
    r'<script\b[^>]*src="https://antics-api\.turtletech\.us/antics\.js"[^>]*></script>'
)
READER = re.compile(
    r'<script\b[^>]*src="https://snapper\.turtletech\.us/sembr\.js"[^>]*></script>'
)
SERVICES = re.compile(r'<nav\b[^>]*aria-label="Site services"[^>]*>.*?</nav>', re.S)
ATTRIBUTION = re.compile(
    r'(<div class="doxyyoda-attrib" role="contentinfo">\s*'
    r'<span class="doxyyoda-attrib__item">.*?</span>\s*</span>).*?(</div>)',
    re.S,
)


def install(root: Path, source: Path | None = None) -> int:
    index = (root / "index.html").read_text(encoding="utf-8")
    scripts = []
    for pattern in (TRACKER, READER):
        (script,) = pattern.findall(index)
        scripts.append(script)
    if 'data-errors="true"' not in scripts[0] or 'data-token="' not in scripts[0]:
        raise ValueError("The manual needs its registered Antics tracker")
    (nav,) = SERVICES.findall(index)
    api = root / "api-cpp"
    if source is not None:
        shutil.copytree(source, api, dirs_exist_ok=True)
        fonts = root.parent / "doxyYoda" / "fonts"
        if fonts.is_dir():
            shutil.copytree(fonts, api / "fonts", dirs_exist_ok=True)

    count = 0
    for page in api.rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        if not ATTRIBUTION.search(text):
            # Doxygen also emits a search crawler's link list.
            if "doxyyoda-attrib" in text or page == api / "index.html":
                raise ValueError(f"Unexpected Doxygen footer in {page}")
            continue
        prefix = "../" * len(page.relative_to(root).parent.parts)
        links = re.sub(
            r'\b(href|src)="(?![a-z]+:|/|#)', rf'\1="{prefix}', nav, flags=re.I
        )
        head_marker = "<!-- manual services -->"
        text = re.sub(
            r"<!-- manual services -->.*?<!-- end services -->\n?", "", text, flags=re.S
        )
        for pattern in (TRACKER, READER):
            text = pattern.sub("", text)
        css = f'<link rel="stylesheet" href="{prefix}_static/reading.css">'
        head = "\n".join([head_marker, css, *scripts, "<!-- end services -->"])
        text = text.replace(css, "").replace("</head>", head + "\n</head>", 1)
        text = text.replace(
            '<div id="doc-content">', '<div id="doc-content" class="content">', 1
        )
        text = ATTRIBUTION.sub(
            lambda m: m[1] + "\n" + links + "\n" + m[2], text, count=1
        )
        page.write_text(text, encoding="utf-8")
        count += 1
    if not count:
        raise ValueError(f"No C++ manual pages under {api}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--from-dir", type=Path)
    args = parser.parse_args()
    print(f"Connected {install(args.root, args.from_dir)} C++ reference pages")
