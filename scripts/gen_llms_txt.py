#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Generate and validate llms.txt and llms-full.txt for the Sphinx HTML site.

Follows the https://llmstxt.org/ specification:
- An H1 project heading first (`# GPRidge`).
- A concise `>` blockquote summary immediately below.
- Body paragraphs and fenced code blocks (overview, install, quickstart,
  citation) with no H2 headings prior to the link-list sections.
- H2 sections (`## Getting started`, `## Tutorials`, `## How-to guides`,
  `## Explanation`, `## Reference`, `## Optional`) containing Markdown link
  lists `- [Title](URL): description`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docutils import nodes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from project_version import project_version  # noqa: E402

LINK_ITEM_RE = re.compile(r"^- \[([^\]]+)\]\((https?://[^)]+)\)(?:: (.+))?$")
GENERATED_PREFIXES = ("api/", "autoapi/")


def load_citation() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))


def readme_org_section_code(heading: str) -> str:
    text = (ROOT / "README.org").read_text(encoding="utf-8")
    pattern = re.compile(
        rf"^\* {re.escape(heading)}\s*\n(.*?)(?=^\* |\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        raise RuntimeError(f"README.org has no '* {heading}' section")
    block = re.search(
        r"^[ \t]*#\+begin_src[ \t]+bash[^\n]*\n(.*?)^[ \t]*#\+end_src",
        match.group(1),
        re.MULTILINE | re.DOTALL,
    )
    if not block:
        raise RuntimeError(f"README.org '* {heading}' has no bash block")
    return block.group(1).strip()


_MONTHS = {
    "01": "Jan",
    "02": "Feb",
    "03": "Mar",
    "04": "Apr",
    "05": "May",
    "06": "Jun",
    "07": "Jul",
    "08": "Aug",
    "09": "Sep",
    "10": "Oct",
    "11": "Nov",
    "12": "Dec",
}


def arxiv_label(pref: dict) -> str:
    """arXiv:2611.20591 (v1, 16 Nov 2026) from the preferred-citation fields."""
    arxiv_id = str(pref["url"]).rstrip("/").rsplit("/", 1)[-1]
    version = str(pref["version"]).lstrip("vV")
    year, month, day = str(pref["date-published"]).split("-")
    return f"arXiv:{arxiv_id} (v{version}, {int(day)} {_MONTHS[month]} {year})"


def preprint_bibtex() -> str:
    text = (ROOT / "docs/source/references.bib").read_text(encoding="utf-8")
    match = re.search(
        r"@misc\{goswami2026gpridge,.*?\n\}",
        text,
        re.DOTALL,
    )
    if match is None:
        raise RuntimeError(
            "docs/source/references.bib has no @misc{goswami2026gpridge} entry"
        )
    return match.group(0).strip()


def format_preferred_citation(cff: dict) -> str:
    pref = cff["preferred-citation"]
    authors = ", ".join(
        f"{a['given-names']} {a['family-names']}" for a in pref["authors"]
    )
    title = pref["title"]
    url = pref["url"]
    doi = pref["doi"]
    return f'{authors}, "{title}", {arxiv_label(pref)}, {url} (DOI: {doi}).'


def collapse_ws(text: str) -> str:
    return " ".join(text.split())


def first_sentence(text: str, max_len: int = 180) -> str:
    clean = collapse_ws(text)
    if not clean:
        return ""
    match = re.match(r"^(.+?[.!?])(?:\s|$)", clean)
    sentence = match.group(1) if match else clean
    if len(sentence) > max_len:
        sentence = sentence[: max_len - 3].rstrip(" ,;:") + "..."
    return sentence


def doctree_summary(doctree: nodes.document, title: str) -> str:
    for para in doctree.findall(nodes.paragraph):
        # Skip field-list or author/status metadata lines.
        if isinstance(para.parent, (nodes.field_body, nodes.caption, nodes.footnote)):
            continue
        text = collapse_ws(para.astext())
        if not text or text == title or text.startswith("Status:"):
            continue
        return first_sentence(text)
    return ""


def _render_table(table: nodes.table) -> str:
    rows: list[list[str]] = []
    for row in table.findall(nodes.row):
        cells = [
            collapse_ws(entry.astext()).replace("|", "\\|")
            for entry in row.findall(nodes.entry)
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    padded = [r + [""] * (width - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _render_nodes(children, depth: int = 2) -> list[str]:
    chunks: list[str] = []
    for node in children:
        if isinstance(node, nodes.title):
            continue
        if isinstance(node, nodes.section):
            sec_titles = [c for c in node.children if isinstance(c, nodes.title)]
            heading = collapse_ws(sec_titles[0].astext()) if sec_titles else ""
            hashes = "#" * min(depth, 6)
            if heading:
                chunks.append(f"{hashes} {heading}")
            chunks.extend(_render_nodes(node.children, depth + 1))
        elif isinstance(node, nodes.paragraph):
            text = collapse_ws(node.astext())
            if text:
                chunks.append(text)
        elif isinstance(node, nodes.literal_block):
            lang = node.get("language", "") or ""
            if lang in ("default", "none"):
                lang = ""
            code = node.astext().rstrip("\n")
            chunks.append(f"```{lang}\n{code}\n```")
        elif isinstance(node, nodes.bullet_list):
            items = []
            for item in node.children:
                text = collapse_ws(item.astext())
                if text:
                    items.append(f"- {text}")
            if items:
                chunks.append("\n".join(items))
        elif isinstance(node, nodes.enumerated_list):
            items = []
            for idx, item in enumerate(node.children, 1):
                text = collapse_ws(item.astext())
                if text:
                    items.append(f"{idx}. {text}")
            if items:
                chunks.append("\n".join(items))
        elif isinstance(node, nodes.definition_list):
            items = []
            for item in node.children:
                terms = [collapse_ws(t.astext()) for t in item.findall(nodes.term)]
                defs = [collapse_ws(d.astext()) for d in item.findall(nodes.definition)]
                if terms and defs:
                    items.append(f"- **{terms[0]}**: {defs[0]}")
            if items:
                chunks.append("\n".join(items))
        elif isinstance(node, nodes.table):
            rendered = _render_table(node)
            if rendered:
                chunks.append(rendered)
        elif isinstance(node, (nodes.note, nodes.warning, nodes.tip, nodes.important)):
            text = collapse_ws(node.astext())
            if text:
                chunks.append(f"> {text}")
        elif isinstance(node, nodes.compound):
            # Skip raw toctree wrappers; recurse into other compounds.
            if "toctree-wrapper" not in node.get("classes", []):
                chunks.extend(_render_nodes(node.children, depth))
    return chunks


def doctree_to_markdown(doctree: nodes.document, title: str, url: str) -> str:
    root_sections = [c for c in doctree.children if isinstance(c, nodes.section)]
    body_nodes = (
        root_sections[0].children if len(root_sections) == 1 else doctree.children
    )
    chunks = [f"# {title}", f"URL: {url}"]
    chunks.extend(_render_nodes(body_nodes, depth=2))
    return "\n\n".join(chunks)


def build_header_blocks(base_url: str, version: str, cff: dict) -> list[str]:
    summary = collapse_ws(cff["abstract"])
    repo = cff["repository-code"]
    install_code = readme_org_section_code("Install")
    quickstart_code = readme_org_section_code("A first search")
    citation_line = format_preferred_citation(cff)
    label = arxiv_label(cff["preferred-citation"])
    bib = preprint_bibtex()
    if label not in bib:
        raise RuntimeError(f"references.bib preprint entry must contain {label!r}")
    return [
        "# GPRidge",
        f"> {summary}",
        (
            f"Version {version} | License: {cff['license']} | "
            f"Repository: {repo} | "
            f"Full documentation text: {base_url}llms-full.txt"
        ),
        (
            "**Install** (Linux x86-64 from source with pixi, Meson, and Rust >= 1.88):\n\n"
            f"```bash\n{install_code}\n```"
        ),
        (
            "**Quickstart** (GP-NEB band between relaxed Lennard-Jones pentamer endpoints):\n\n"
            f"```bash\n{quickstart_code}\n```"
        ),
        f"**Citation**: {citation_line}",
        f"**BibTeX**:\n\n```bibtex\n{bib}\n```",
        (
            "**C ABI 1.12** entry points: `gpr_model_predict_hessian_action_checked`, "
            "`gpr_model_prediction_supported` and "
            "`gpr_model_prediction_supported_checked`. A buffer shorter than the "
            "call needs returns `GPR_ERR_INVALID_ARG` and leaves its output untouched."
        ),
        (
            "**Wall-clock limit**: `gprn` and `gprd` enforce `--max-wall-seconds` "
            "during surrogate, hyperparameter, dimer and IRC work and before oracle "
            "calls. Expiry returns the best measured state, reports the stop reason "
            "`wall-clock limit` and prints `wall-clock limit reached`."
        ),
    ]


def _collect_index_sections(app) -> list[tuple[str, list[str]]]:
    """Collect categorized docnames from the root index toctrees."""
    index_doctree = app.env.get_doctree(app.config.master_doc)
    groups: dict[str, list[str]] = {
        "Getting started": [],
        "Tutorials": [],
        "How-to guides": [],
        "Explanation": [],
        "Reference": [],
        "Optional": [],
    }
    for toctree in index_doctree.findall(lambda n: n.__class__.__name__ == "toctree"):
        caption = toctree.get("caption") or ""
        entries = [doc for _, doc in toctree.get("entries", [])]
        if caption == "Getting started":
            groups["Getting started"].extend(entries)
        elif caption == "Tutorials":
            groups["Tutorials"].extend(entries)
        elif caption.startswith("How-to"):
            groups["How-to guides"].extend(entries)
        elif caption == "Explanation":
            groups["Explanation"].extend(entries)
        elif caption in ("Reference", "Project"):
            groups["Reference"].extend(entries)
        else:
            groups["Optional"].extend(entries)

    # Expand nested prose pages (excluding api/* and autoapi/*) into Optional
    # if not already listed in primary sections, so llms.txt and llms-full.txt
    # stay synchronized with every page in the site.
    listed = {doc for docs in groups.values() for doc in docs}
    listed.add(app.config.master_doc)
    for doc in sorted(app.env.found_docs):
        if doc in listed or doc.startswith(GENERATED_PREFIXES):
            continue
        groups["Optional"].append(doc)

    return [(name, docs) for name, docs in groups.items() if docs]


def generate_from_sphinx(app) -> tuple[Path, Path]:
    base_url = app.config.html_baseurl.rstrip("/") + "/"
    version = project_version()
    cff = load_citation()
    outdir = Path(app.outdir)

    header_blocks = build_header_blocks(base_url, version, cff)
    sections = _collect_index_sections(app)

    SUMMARY_OVERRIDES = {
        "api/index": "Generated C++ API reference from Doxygen and doxyrest.",
        "autoapi/index": "Generated Python API reference for gpr_optim.",
    }

    llms_lines: list[str] = ["\n\n".join(header_blocks), ""]
    full_parts: list[str] = ["\n\n".join(header_blocks)]

    # Include the root overview page first in llms-full.txt.
    master_doc = app.config.master_doc
    if master_doc in app.env.found_docs:
        master_tree = app.env.get_doctree(master_doc)
        master_title = (
            app.env.titles[master_doc].astext()
            if master_doc in app.env.titles
            else "GPRidge"
        )
        master_uri = base_url + app.builder.get_target_uri(master_doc)
        full_parts.append(doctree_to_markdown(master_tree, master_title, master_uri))

    for section_name, docnames in sections:
        items: list[str] = []
        for docname in docnames:
            if docname not in app.env.found_docs:
                continue
            doctree = app.env.get_doctree(docname)
            title = (
                collapse_ws(app.env.titles[docname].astext())
                if docname in app.env.titles
                else docname
            )
            uri = base_url + app.builder.get_target_uri(docname)
            desc = SUMMARY_OVERRIDES.get(docname) or doctree_summary(doctree, title)
            if desc:
                items.append(f"- [{title}]({uri}): {desc}")
            else:
                items.append(f"- [{title}]({uri})")

            if not docname.startswith(GENERATED_PREFIXES):
                full_parts.append(doctree_to_markdown(doctree, title, uri))

        if items:
            llms_lines.append(f"## {section_name}\n\n" + "\n".join(items) + "\n")

    llms_path = outdir / "llms.txt"
    llms_full_path = outdir / "llms-full.txt"
    llms_path.write_text("\n".join(llms_lines).rstrip() + "\n", encoding="utf-8")
    llms_full_path.write_text(
        "\n\n---\n\n".join(full_parts).rstrip() + "\n", encoding="utf-8"
    )
    errors = validate_outputs(outdir, base_url)
    if errors:
        raise RuntimeError("llms.txt validation failed:\n" + "\n".join(errors))
    return llms_path, llms_full_path


def validate_outputs(
    outdir: Path, base_url: str = "https://theochemui.github.io/gpridge/"
) -> list[str]:
    errors: list[str] = []
    base_url = base_url.rstrip("/") + "/"
    llms_path = outdir / "llms.txt"
    full_path = outdir / "llms-full.txt"

    if not llms_path.is_file():
        return [f"missing {llms_path}"]
    if not full_path.is_file():
        return [f"missing {full_path}"]

    text = llms_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("# "):
        errors.append("llms.txt must start with an H1 heading ('# ...')")

    non_empty = [line for line in lines[1:] if line.strip()]
    if not non_empty or not non_empty[0].startswith("> "):
        errors.append("llms.txt must have a '> ' blockquote summary after H1")

    for required in (
        "arXiv:2611.20591",
        "arXiv:2611.20591 (v1, 16 Nov 2026)",
        "@misc{goswami2026gpridge",
        "gpr_model_predict_hessian_action_checked",
        "gpr_model_prediction_supported",
        "gpr_model_prediction_supported_checked",
        "wall-clock limit",
        "wall-clock limit reached",
        "Install",
        "Quickstart",
        "llms-full.txt",
    ):
        if required not in text:
            errors.append(f"llms.txt missing required content: {required!r}")

    in_code = False
    current_h2: str | None = None
    seen_sections: list[str] = []
    link_count = 0
    for lineno, line in enumerate(lines, 1):
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.startswith("## "):
            current_h2 = line[3:].strip()
            seen_sections.append(current_h2)
            continue
        if line.startswith("### "):
            errors.append(f"llms.txt:{lineno}: H3 heading not allowed in llms.txt")
            continue
        if current_h2 is not None and line.strip():
            match = LINK_ITEM_RE.match(line)
            if not match:
                errors.append(
                    f"llms.txt:{lineno}: H2 section {current_h2!r} must contain only '- [Title](URL): desc' items, got {line!r}"
                )
                continue
            link_count += 1
            url = match.group(2)
            if url.startswith(base_url):
                rel = url[len(base_url) :]
                if not rel or rel.endswith("/"):
                    rel = rel + "index.html"
                target = outdir / rel
                if not target.is_file():
                    errors.append(
                        f"llms.txt:{lineno}: broken local URL {url} (missing {target})"
                    )

    for expected_section in (
        "Getting started",
        "Tutorials",
        "How-to guides",
        "Explanation",
        "Reference",
    ):
        if expected_section not in seen_sections:
            errors.append(f"llms.txt missing section '## {expected_section}'")

    if link_count < 20:
        errors.append(f"llms.txt has too few page links ({link_count})")

    full_text = full_path.read_text(encoding="utf-8")
    if not full_text.startswith("# GPRidge\n"):
        errors.append("llms-full.txt must start with '# GPRidge'")
    required_sections = [
        "arXiv:2611.20591 (v1, 16 Nov 2026)",
        "gpr_model_predict_hessian_action_checked",
        "gpr_model_prediction_supported_checked",
        "wall-clock limit reached",
        "Install GPRidge",
        "Command-line reference",
    ]
    quickstart = ROOT / "docs/orgmode/getting-started/quickstart.org"
    title = re.search(
        r"^#\+TITLE:\s*(.+)$",
        quickstart.read_text(encoding="utf-8"),
        flags=re.MULTILINE | re.IGNORECASE,
    )
    if title is None:
        errors.append("quickstart.org must declare its page title")
    else:
        required_sections.append("# " + collapse_ws(title.group(1)))
    for required in required_sections:
        if required not in full_text:
            errors.append(f"llms-full.txt missing expected section: {required!r}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--validate",
        metavar="OUTDIR",
        required=True,
        help="validate OUTDIR/llms.txt and OUTDIR/llms-full.txt",
    )
    parser.add_argument(
        "--base-url",
        default="https://theochemui.github.io/gpridge/",
        help="expected site base URL",
    )
    args = parser.parse_args()
    errors = validate_outputs(Path(args.validate), args.base_url)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"llms.txt and llms-full.txt in {args.validate} conform to llmstxt.org")
    return 0


if __name__ == "__main__":
    sys.exit(main())
