"""Verify pinned figure assets, paired previews, interactive viewers, and built HTML links."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

# Skip literal examples, including documentation about writing the manual.
LITERAL = {"code", "pre", "script", "style", "svg", "math", "noscript"}
MARKUP = re.compile(
    r"#\+(?:begin|end|options|caption|attr|name|title|include|author|toc|html|property)"
    r"|(?:\bcite:\[|\[cite:@|:cite:\x60)|@@(?:rst|html|md):|(?:^|\s)\.\. [a-z][\w:-]*::"
    r"|:(?:py:)?(?:ref|doc|meth|data|attr|mod|class|func|download|term|exc|obj|const|code|command|math):[\x60\u2018]"
    r"|\[\[(?:https?:|file:|#)|\]\[[^]]{1,100}\]\]|(?:^|\s)\*{2}[^ *][^*]{1,120}\*{2}"
    r"|(?<!\w)=[A-Za-z][A-Za-z0-9._()/:-]+=($|[\s.,)?:])|(?:^|\s)~[A-Za-z][\w./()_-]+~"
    r"|(?<!\\)\[.{1,140}\]\((?:https?://|[^ ]+\.html|[^ ]+\.org|[^ ]+\.md)|\x60\x60\x60",
    re.IGNORECASE,
)


class Document(HTMLParser):
    def __init__(self, path: Path, *, check_markup: bool = True):
        super().__init__()
        self.ids: set[str] = set()
        self.names: set[str] = set()
        self.links: set[str] = set()
        self.media_links: set[str] = set()
        self.preview_links: set[str] = set()
        self.schemes: set[str] = set()
        self.media_issues: list[str] = []
        self.page_issues: list[str] = []
        self.depth = 0
        self.check_markup = check_markup
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in LITERAL:
            self.depth += 1
        if key := values.get("id"):
            if key in self.ids:
                self.page_issues.append(
                    f"line {self.getpos()[0]}: duplicate id {key!r}"
                )
            self.ids.add(key)
        if tag == "a" and values.get("name"):
            self.names.add(values["name"])
        if tag in {"source", "video"} and "data-scheme" in values:
            scheme = values["data-scheme"]
            attr = "srcset" if tag == "source" else "data-preview"
            preview = values.get(attr) or ""
            if scheme not in {"light", "dark"} or not preview.endswith(
                f"-{scheme}.png"
            ):
                self.media_issues.append(
                    f"line {self.getpos()[0]}: invalid {attr} {preview!r}"
                )
            else:
                self.links.add(preview)
                self.media_links.add(preview)
                self.preview_links.add(preview)
                self.schemes.add(scheme)
            media = f"(prefers-color-scheme: {scheme})"
            if tag == "source" and values.get("media") != media:
                self.media_issues.append(
                    f"line {self.getpos()[0]}: wrong preview media query"
                )
        for attr in ("src", "poster"):
            if values.get(attr):
                self.links.add(values[attr])
                self.media_links.add(values[attr])
        if values.get("href"):
            self.links.add(values["href"])

    def handle_endtag(self, tag):
        if tag in LITERAL:
            self.depth -= 1

    def handle_data(self, data):
        if self.check_markup and not self.depth and (match := MARKUP.search(data)):
            excerpt = data[match.start() : match.end() + 50].strip().splitlines()[0]
            self.page_issues.append(
                f"line {self.getpos()[0]}: exposed markup {excerpt!r}"
            )


def local_target(root: Path, page: Path, path: str) -> Path:
    if not path:
        return page
    target = (
        root / path.lstrip("/") if path.startswith("/") else page.parent / path
    ).resolve()
    if target.is_dir():
        return target / "index.html"
    return target


def read_pin_entries(pin: Path) -> dict[str, str]:
    rows = [
        line.strip()
        for line in pin.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    ]
    return {name: digest for digest, name in (row.split() for row in rows)}


def check_links(
    root: str | Path, *, pin: Path | None = None, full: bool = False
) -> None:
    root = Path(root).resolve()
    if not (root / "index.html").is_file():
        message = f"Missing home page in {root}"
        raise SystemExit(message)

    documents: dict[Path, Document] = {}
    for path in root.rglob("*.html"):
        rel = path.relative_to(root)
        skip_markup = bool(rel.parts and rel.parts[0] in {"api", "api-cpp"})
        documents[path] = Document(path, check_markup=not skip_markup)

    errors: set[str] = set()
    used_media_files: set[Path] = set()
    used_preview_files: set[Path] = set()

    viewer_names: set[str] = set()
    pin_entries: dict[str, str] = {}
    if pin is not None and pin.is_file():
        pin_entries = read_pin_entries(pin)
        viewer_names = {
            Path(name).name
            for name in pin_entries
            if "/interactive/" in f"/{name}" and name.endswith(".html")
        }

    for page, document in documents.items():
        name = page.relative_to(root)
        if name.parts and name.parts[0] == "api-cpp":
            continue

        # Media and <picture> preview checks apply to every Sphinx HTML page.
        errors.update(f"{name}: {issue}" for issue in document.media_issues)
        for href in document.media_links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = local_target(root, page, unquote(url.path))
            if not target.is_relative_to(root) or not target.is_file():
                errors.add(f"{name}: missing media file for {href}")
            else:
                used_media_files.add(target)
                if href in document.preview_links:
                    used_preview_files.add(target)

        # Full link, anchor, duplicate-id, and exposed-markup audit runs on every
        # figure-bearing page and interactive viewer (and everywhere under --full).
        strict_page = (
            full
            or bool(document.schemes)
            or (len(name.parts) == 1 and name.parts[0] in viewer_names)
        )
        if not strict_page:
            continue

        errors.update(f"{name}: {issue}" for issue in document.page_issues)
        for href in document.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = local_target(root, page, unquote(url.path))
            fragment = unquote(url.fragment)
            if not target.is_relative_to(root) or not target.is_file():
                errors.add(f"{name}: missing file for {href}")
            elif (
                fragment
                and target in documents
                and fragment not in documents[target].ids
                and fragment not in documents[target].names
            ):
                errors.add(f"{name}: missing anchor for {href}")

    if not any("dark" in doc.schemes for doc in documents.values()):
        errors.add("No dark previews found in the manual")

    # Cross-check built files against docs/figures.pin by SHA-256 so Sphinx's
    # numbered duplicate filenames (height-web1.png, ...) are verified exactly.
    if pin_entries:
        media_digests = {
            hashlib.sha256(p.read_bytes()).hexdigest(): p for p in used_media_files
        }
        preview_digests = {
            hashlib.sha256(p.read_bytes()).hexdigest(): p for p in used_preview_files
        }
        for rel_name, expected in pin_entries.items():
            if "/interactive/" in f"/{rel_name}" and rel_name.endswith(".html"):
                viewer = root / Path(rel_name).name
                if not viewer.is_file():
                    errors.add(
                        f"Missing interactive viewer in build root: {viewer.name}"
                    )
                elif hashlib.sha256(viewer.read_bytes()).hexdigest() != expected:
                    errors.add(f"SHA-256 mismatch for interactive viewer {viewer.name}")
            elif rel_name.endswith(("-dark.png", "-light.png")):
                if expected not in preview_digests:
                    errors.add(
                        f"Pinned preview {rel_name} not wired in any <source data-scheme>"
                    )
            elif rel_name.endswith(".png"):
                if expected not in media_digests:
                    errors.add(f"Pinned figure {rel_name} not referenced in built HTML")

    if errors:
        raise SystemExit("\n".join(sorted(errors)))
    sys.stdout.write(
        f"Verified {len(pin_entries)} pinned figure assets, paired dark previews, "
        f"and {len(documents)} built HTML pages.\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Built Sphinx HTML directory")
    parser.add_argument(
        "--pin",
        type=Path,
        default=Path(__file__).with_name("figures.pin"),
        help="Path to figures.pin manifest",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also enforce markup, duplicate-id, and all local link checks on every page",
    )
    args = parser.parse_args()
    check_links(args.root, pin=args.pin, full=args.full)
