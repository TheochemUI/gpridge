#!/usr/bin/env python3
"""Check the redrawn figures, the document that shows them and their records.

Run it after remake_figures.py. Each check prints one line, every PDF gets
a line of what the checks found in it, and the exit status is 1 when any
check fails.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from pypdf.generic import (
    ContentStream,
    IndirectObject,
    NumberObject,
    FloatObject,
    StreamObject,
)

import palette
from fetch_records import ensure_records, manifest

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
RECORDS = HERE / "records"
GENERATED = HERE / "generated"
TABLE = palette.load()
COLOURS = palette.derive(TABLE)
WIDTH = palette.number(TABLE, "figure_width_in") * 72
DEPTH = palette.number(TABLE, "figure_depth_max_pt")
TYPE_FLOOR = palette.number(TABLE, "type_floor_pt")
FONT = re.compile(r"/[A-Z]{6}\+AtkinsonHyperlegible-(Regular|Bold)")
BLACK = {
    b"g": (0.0,),
    b"G": (0.0,),
    b"rg": (0.0, 0.0, 0.0),
    b"RG": (0.0, 0.0, 0.0),
    b"k": (0.0, 0.0, 0.0, 1.0),
    b"K": (0.0, 0.0, 0.0, 1.0),
}
GENERAL = {b"sc", b"SC", b"scn", b"SCN"}
GREY = {b"g", b"G", *GENERAL}
RGB = {b"rg", b"RG", *GENERAL}
CMYK = {b"k", b"K", *GENERAL}
SHOW = {b"Tj", b"TJ", b"'", b'"'}
LATEX = {"AA", "DeclareSIUnit"}
UNLISTED = {
    RECORDS / "MANIFEST.sha256",
    RECORDS / "PROVENANCE.tsv",
    RECORDS / "SOURCE.txt",
}
ATOMS = {
    "reaction_geometries.pdf",
    "reaction_hard_geometries.pdf",
    "reaction_gallery_baker.pdf",
    "reaction_gallery_birkholz.pdf",
    "pt_structures.pdf",
}
ENERGY = {"band-landscape.pdf"}
RATIO = {
    "method_savings.pdf",
    "reaction_costs_baker.pdf",
    "reaction_costs_birkholz.pdf",
}
# One step of an 8-bit channel in every channel, the rounding of an image pixel.
COLOUR_TOLERANCE = math.sqrt(3)


def numeric(operands) -> tuple[float, ...] | None:
    if not all(isinstance(v, (NumberObject, FloatObject)) for v in operands):
        return None
    return tuple(float(v) for v in operands)


def matrix(operands) -> np.ndarray:
    a, b, c, d, e, f = (float(v) for v in operands)
    return np.array([[a, b, 0.0], [c, d, 0.0], [e, f, 1.0]])


def key(ref, obj) -> tuple:
    return (
        (ref.idnum, ref.generation)
        if isinstance(ref, IndirectObject)
        else ("direct", id(obj))
    )


class Figure:
    """One figure PDF: its page, fonts, content streams, colours and drawn type sizes."""

    def __init__(self, path: Path):
        self.name = path.name
        self.reader = PdfReader(str(path))
        self.pages = len(self.reader.pages)
        page = self.reader.pages[0]
        self.box = [float(v) for v in page.mediabox]
        self.rotate = int(page.get("/Rotate", 0))
        self.fonts: dict[str, object] = {}
        self.black: list[str] = []
        self.cmyk: list[str] = []
        self.colours: set[tuple[float, float, float]] = set()
        self.pixels: list[np.ndarray] = []
        self.sizes: set[float] = set()
        self.skewed: list[str] = []
        self.parsed: dict[tuple, list] = {}
        self.streams = {"page": 0, "form": 0, "pattern": 0}
        resources = page["/Resources"].get_object()
        self.sweep(resources)
        self.draw(("page",), page.get_contents(), resources, np.eye(3), "page")
        self.text = page.extract_text()

    def operations(self, ident: tuple, stream, kind: str) -> list:
        if ident not in self.parsed:
            self.parsed[ident] = ContentStream(stream, self.reader).operations
            self.streams[kind] += 1
            for operands, op in self.parsed[ident]:
                values = numeric(operands)
                if values is None:
                    continue
                if BLACK.get(op) == values or (
                    op in GENERAL and values in BLACK.values()
                ):
                    self.black.append(
                        f"{kind} {' '.join(f'{v:g}' for v in values)} {op.decode()}"
                    )
                if op in GREY and len(values) == 1:
                    self.colours.add(values * 3)
                elif op in RGB and len(values) == 3:
                    self.colours.add(values)
                elif op in CMYK and len(values) == 4:
                    self.cmyk.append(
                        f"{kind} {' '.join(f'{v:g}' for v in values)} {op.decode()}"
                    )
        return self.parsed[ident]

    def sweep(self, resources) -> None:
        """Read every font, pattern and Form XObject a resource dictionary names."""
        if resources is None:
            return
        resources = resources.get_object()
        for ref in resources.get("/Font", {}).values():
            font = ref.get_object()
            self.fonts[str(font["/BaseFont"])] = font
        for ref in resources.get("/Pattern", {}).values():
            pattern = ref.get_object()
            ident = key(ref, pattern)
            if isinstance(pattern, StreamObject) and ident not in self.parsed:
                self.sweep(pattern.get("/Resources"))
                self.operations(ident, pattern, "pattern")
        for ref in resources.get("/XObject", {}).values():
            xobject = ref.get_object()
            ident = key(ref, xobject)
            if ident in self.parsed:
                continue
            if xobject.get("/Subtype") == "/Form":
                self.sweep(xobject.get("/Resources"))
                self.operations(ident, xobject, "form")
            elif xobject.get("/Subtype") == "/Image":
                self.parsed[ident] = []
                image = np.asarray(
                    xobject.decode_as_image().convert("RGB"), dtype=float
                )
                self.pixels.append(np.unique(image.reshape(-1, 3), axis=0))

    def draw(self, ident: tuple, stream, resources, ctm: np.ndarray, kind: str) -> None:
        """Follow the graphics state through a stream to find the size of every drawn glyph run."""
        resources = resources.get_object() if resources is not None else {}
        stack = []
        text = np.eye(3)
        size = None
        for operands, op in self.operations(ident, stream, kind):
            if op == b"q":
                stack.append(ctm)
            elif op == b"Q":
                ctm = stack.pop()
            elif op == b"cm":
                ctm = matrix(operands) @ ctm
            elif op == b"BT":
                text = np.eye(3)
            elif op == b"Tm":
                text = matrix(operands)
            elif op == b"Tf":
                size = float(operands[1])
            elif op in SHOW:
                linear = (text @ ctm)[:2, :2]
                scale = math.sqrt(abs(np.linalg.det(linear)))
                if not np.allclose(linear @ linear.T, scale**2 * np.eye(2), atol=1e-6):
                    self.skewed.append(f"{linear.round(4).tolist()}")
                self.sizes.add(round(size * scale, 3))
            elif op == b"Do":
                ref = resources["/XObject"].raw_get(operands[0])
                xobject = ref.get_object()
                if xobject.get("/Subtype") == "/Form":
                    form = matrix(xobject.get("/Matrix", [1, 0, 0, 1, 0, 0]))
                    inner = xobject.get("/Resources", resources)
                    self.draw(key(ref, xobject), xobject, inner, form @ ctm, "form")


def scales() -> list[tuple[str, str, float, float]]:
    """Each colour scale as a line from white towards its end, with the blend range it uses."""
    ramp = float(TABLE["wiberg_ramp_start"])
    return [
        ("Wiberg scale", COLOURS["ink"], ramp, 1.0),
        ("energy scale", COLOURS["energy"], COLOURS["energy_start"], 1.0),
        ("ratio scale", COLOURS["favour"], 0.0, 1.0),
        ("ratio scale", COLOURS["against"], 0.0, 1.0),
    ]


def role(colour: np.ndarray) -> str:
    """The meaning of one colour, in 8-bit channels, under the palette rules."""
    exact = {"ink": COLOURS["ink"], "white": palette.WHITE}
    exact.update({f"method {k}": v for k, v in COLOURS["methods"].items()})
    exact.update(
        {f"element {k}": v for k, v in COLOURS["elements"].items() if k != "H"}
    )
    for name, value in exact.items():
        if np.linalg.norm(colour - palette.rgb(value)) <= COLOUR_TOLERANCE:
            return name
    white = palette.rgb(palette.WHITE)
    for name, end, low, high in scales():
        direction = palette.rgb(end) - white
        t = float(np.dot(colour - white, direction) / np.dot(direction, direction))
        if (
            np.linalg.norm(white + t * direction - colour) <= COLOUR_TOLERANCE
            and low - 0.005 <= t <= high + 0.005
        ):
            return name
    return f"unassigned {palette.hex_of(colour)}"


def colour_roles(figure: Figure) -> set[str]:
    found = [np.array(c) * 255 for c in figure.colours]
    for pixels in figure.pixels:
        found.extend(pixels)
    return {role(c) for c in found}


def check_figures(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    drawn = sorted(figures)
    listed = json.loads((GENERATED / "manifest.json").read_text())["figures"]
    tex = (HERE / "figures.tex").read_text()
    includes = re.findall(r"\\includegraphics(\[[^]]*\])?\{([^}]+)\}", tex)
    included = [name for _options, name in includes]
    if drawn != sorted(listed):
        problems.append(f"figures/ holds {drawn}, the manifest lists {sorted(listed)}")
    if sorted(included) != drawn:
        problems.append(f"figures.tex includes {sorted(included)}")
    problems += [
        f"{name} has the options {options}" for options, name in includes if options
    ]
    missing = (HERE / "MISSING_DATA.md").read_text()
    claim = re.search(
        r"The manuscript includes (\d+) figure files, and (\d+) of them are redrawn here\.",
        missing,
    )
    section = missing.split("## Manuscript figures that are not redrawn", 1)[1].split(
        "\n## ", 1
    )[0]
    absent = re.findall(r"^- `([^`]+\.pdf)`", section, re.M)
    if claim is None:
        problems.append("MISSING_DATA.md does not state the figure count")
        total = 0
    else:
        total, redrawn = (int(v) for v in claim.groups())
        if redrawn != len(drawn) or total != len(drawn) + len(absent):
            problems.append(
                f"MISSING_DATA.md claims {redrawn} of {total} with {len(absent)} named"
            )
    if set(absent) & set(drawn):
        problems.append(
            f"MISSING_DATA.md names drawn figures {sorted(set(absent) & set(drawn))}"
        )
    summary = (
        f"{len(drawn)} PDFs, all in the manifest and each included once at natural size; "
        f"MISSING_DATA.md names the other {len(absent)} of {total}"
    )
    return problems, summary


def check_pages(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    for name, figure in figures.items():
        x0, y0, x1, y1 = figure.box
        if figure.pages != 1 or figure.rotate or (x0, y0) != (0, 0):
            problems.append(
                f"{name}: {figure.pages} pages, rotation {figure.rotate}, origin {x0, y0}"
            )
        if not math.isclose(x1, WIDTH, abs_tol=1e-3) or y1 > DEPTH + 1e-3:
            problems.append(f"{name}: {x1:.2f} by {y1:.2f} pt")
    depths = [f.box[3] for f in figures.values()]
    return (
        problems,
        f"one page each, {WIDTH:g} pt wide, {min(depths):.1f} to {max(depths):.1f} pt deep (at most {DEPTH:g})",
    )


def check_fonts(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    for name, figure in figures.items():
        if not figure.fonts:
            problems.append(f"{name}: no font")
        for base, font in figure.fonts.items():
            if not FONT.fullmatch(base):
                problems.append(f"{name}: font {base}")
                continue
            if (
                font.get("/Subtype") != "/Type0"
                or font.get("/Encoding") != "/Identity-H"
                or "/ToUnicode" not in font
            ):
                problems.append(
                    f"{name}: {base} is not an Identity-H Type0 font with a ToUnicode map"
                )
            cid = font["/DescendantFonts"][0].get_object()
            program = cid["/FontDescriptor"].get_object().get("/FontFile2")
            if (
                cid.get("/Subtype") != "/CIDFontType2"
                or program is None
                or not program.get_object().get_data()
            ):
                problems.append(f"{name}: {base} is not an embedded TrueType program")
    count = sum(len(f.fonts) for f in figures.values())
    return (
        problems,
        f"{count} fonts in {len(figures)} PDFs, each an embedded TrueType subset of Atkinson Hyperlegible Regular or Bold",
    )


def check_black(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = [
        f"{name}: {op}" for name, figure in figures.items() for op in figure.black
    ]
    counts = {
        kind: sum(f.streams[kind] for f in figures.values())
        for kind in ("page", "form", "pattern")
    }
    scanned = ", ".join(f"{v} {k}" for k, v in counts.items())
    return (
        problems,
        f"no black colour operator in {sum(counts.values())} content streams ({scanned})",
    )


def check_type(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    for name, figure in figures.items():
        problems += [
            f"{name}: text matrix {m} is not a rotation" for m in figure.skewed
        ]
        problems += [
            f"{name}: type of {s:g} pt"
            for s in sorted(figure.sizes)
            if s < TYPE_FLOOR - 1e-6
        ]
    sizes = sorted({s for f in figures.values() for s in f.sizes})
    return (
        problems,
        f"drawn type sizes {', '.join(f'{s:g}' for s in sizes)} pt, none below {TYPE_FLOOR:g} pt, every text matrix a rotation",
    )


def check_colours(
    figures: dict[str, Figure], roles: dict[str, set[str]]
) -> tuple[list[str], str]:
    problems = [
        f"{name}: CMYK colour {op}"
        for name, figure in figures.items()
        for op in figure.cmyk
    ]
    for name, found in roles.items():
        problems += [
            f"{name}: {r}" for r in sorted(found) if r.startswith("unassigned")
        ]
        methods = {r for r in found if r.startswith("method ")}
        atoms = {r for r in found if r.startswith("element ") or r == "Wiberg scale"}
        if name in ATOMS and methods:
            problems.append(f"{name} draws atoms and uses {sorted(methods)}")
        if name not in ATOMS and atoms:
            problems.append(f"{name} draws no atoms and uses {sorted(atoms)}")
        if ("energy scale" in found) != (name in ENERGY):
            problems.append(f"{name}: the energy scale belongs to {sorted(ENERGY)}")
        if ("ratio scale" in found) != (name in RATIO):
            problems.append(f"{name}: the ratio colours belong to {sorted(RATIO)}")
    summary = (
        "every vector colour and image pixel is ink, white, a method, an element or a point of one scale; "
        "elements and the Wiberg scale only where atoms are drawn, methods never there, "
        "the energy scale only on the band landscape and the ratio colours only on the ratio figures"
    )
    return problems, summary


def macros() -> dict[str, str]:
    text = (GENERATED / "macros.tex").read_text()
    return dict(re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", text, re.M))


def resolve(expr: str, defined: dict[str, str]) -> int:
    expr = expr.strip()
    plain = re.fullmatch(r"\\num\{(\d+)\}", expr)
    if plain:
        return int(plain.group(1))
    name = re.fullmatch(r"\\(\w+)", expr)
    if name and name.group(1) in defined:
        return resolve(defined[name.group(1)], defined)
    raise ValueError(f"{expr} is not a count")


def check_samples(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    defined = macros()
    tex = (HERE / "figures.tex").read_text()
    captions = dict(
        re.findall(
            r"\\includegraphics\{([^}]+)\}\s*\\caption\{(.*?)\}\s*\\end\{figure\}",
            tex,
            re.S,
        )
    )
    if sorted(captions) != sorted(figures):
        problems.append(f"captions for {sorted(captions)}")
    stated = 0
    for name, figure in figures.items():
        claimed = {
            resolve(v, defined)
            for v in re.findall(
                r"\\\(n = (\\num\{\d+\}|\\\w+)\\\)", captions.get(name, "")
            )
        }
        printed = {int(v) for v in re.findall(r"n = (\d+)", figure.text)}
        if claimed != printed:
            problems.append(
                f"{name}: the caption gives n = {sorted(claimed)}, the figure prints {sorted(printed)}"
            )
        stated += bool(claimed)
    return (
        problems,
        f"{stated} figures print n, and each printed n is the n of its caption",
    )


def check_macros() -> tuple[list[str], str]:
    defined = macros()
    tex = (HERE / "figures.tex").read_text()
    used = set(re.findall(r"\\([A-Z]\w*)", tex)) - LATEX
    problems = [
        f"\\{name} is used but not defined" for name in sorted(used - defined.keys())
    ]
    return (
        problems,
        f"the {len(used)} capitalized macros of figures.tex are defined in generated/macros.tex",
    )


def check_frontier(figures: dict[str, Figure]) -> tuple[list[str], str]:
    problems = []
    record = json.loads(
        (RECORDS / "comparisons" / "method_comparisons.json").read_text()
    )
    boards = sorted(record["cost_frontiers"])
    joined = False
    for board in boards:
        points = record["cost_frontiers"][board]["points"]
        for p in points:
            cost = (p["mean_search_calls"], p["mean_search_wall_s"])
            dominated = any(
                (q["mean_search_calls"], q["mean_search_wall_s"]) != cost
                and q["mean_search_calls"] <= cost[0]
                and q["mean_search_wall_s"] <= cost[1]
                for q in points
            )
            if dominated == bool(p["nondominated"]):
                problems.append(
                    f"{board} {p['method']}: the record's nondominated flag disagrees with its costs"
                )
        joined |= sum(bool(p["nondominated"]) for p in points) > 1
    text = " ".join(figures["method_cost_frontiers.pdf"].text.split())
    if ("joined by a dashed line" in text) != joined:
        problems.append(
            "the frontier legend names a dashed line where the record joins no methods, or the reverse"
        )
    return (
        problems,
        f"the nondominated flags on {' and '.join(boards)} follow from the mean calls and times, and the frontier legend matches them",
    )


def check_provenance() -> tuple[list[str], str]:
    problems = []
    with (RECORDS / "PROVENANCE.tsv").open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    listed = set()
    for row in rows:
        path = RECORDS / row["path"]
        listed.add(path)
        if not row["origin"] or not row["source"]:
            problems.append(f"{row['path']}: no origin or source")
        if not path.is_file():
            problems.append(f"{row['path']} is listed and absent")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            problems.append(f"{row['path']} does not match its digest")
    pinned = manifest(RECORDS / "MANIFEST.sha256")
    for row in rows:
        if pinned.get(row["path"]) != row["sha256"]:
            problems.append(
                f"{row['path']}: MANIFEST.sha256 and PROVENANCE.tsv disagree"
            )
    unlisted = set(pinned) - {row["path"] for row in rows}
    problems += [
        f"{name} is pinned and not in PROVENANCE.tsv" for name in sorted(unlisted)
    ]
    present = {p for p in RECORDS.rglob("*") if p.is_file()} - UNLISTED
    problems += [
        f"{p.relative_to(RECORDS)} is not listed" for p in sorted(present - listed)
    ]
    return (
        problems,
        f"{len(rows)} record files match their SHA-256 digests, and every file under records/ is listed",
    )


def main() -> int:
    ensure_records(RECORDS)
    figures = {path.name: Figure(path) for path in sorted(FIGURES.glob("*.pdf"))}
    roles = {name: colour_roles(figure) for name, figure in figures.items()}
    checks = {
        "figures": check_figures(figures),
        "pages": check_pages(figures),
        "fonts": check_fonts(figures),
        "black": check_black(figures),
        "type": check_type(figures),
        "colours": check_colours(figures, roles),
        "samples": check_samples(figures),
        "macros": check_macros(),
        "frontier": check_frontier(figures),
        "provenance": check_provenance(),
    }
    failed = 0
    for name, (problems, summary) in checks.items():
        print(f"{'ok' if not problems else 'FAIL':4} {name}: {summary}")
        for problem in problems:
            print(f"     {problem}")
        failed += bool(problems)
    for name, figure in figures.items():
        fonts = ", ".join(sorted(base.split("+", 1)[1] for base in figure.fonts))
        sizes = ", ".join(f"{s:g}" for s in sorted(figure.sizes))
        streams = sum(figure.streams.values())
        print(
            f"pdf  {name}: {figure.box[2]:g} by {figure.box[3]:.1f} pt; fonts {fonts}; "
            f"{streams} content streams; type {sizes} pt; colours {', '.join(sorted(roles[name]))}"
        )
    print(f"{len(checks) - failed} of {len(checks)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
