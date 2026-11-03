"""Colour and layout constants for the JCIM figures.

Every number the figures use is a row of CONSTANTS.tsv, which states its
basis. The colours are derived here from the Ruhi palette by the rules in
that table, and ``derive`` raises if a derived value differs from the
recorded one or if any pair breaks the distance and contrast floors.
"""

from __future__ import annotations

import csv
import functools
import itertools
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE / "CONSTANTS.tsv"

WHITE = "#FFFFFF"
METHOD_ORDER = (
    "gpridge",
    "cineb",
    "ocineb",
    "catlearn",
    "mlfsm",
    "dimer",
    "sella",
    "plain",
)
ELEMENT_ORDER = ("C", "O", "N", "S", "P", "F", "Cl", "Br", "Si", "Mg", "Pt")


def load(path: Path = TABLE) -> dict[str, str]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    names = [row["name"] for row in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"{path} repeats a name")
    for row in rows:
        if not row["basis"].strip():
            raise ValueError(f"{row['name']} has no basis in {path}")
    return {row["name"]: row["value"] for row in rows}


def number(table: dict[str, str], name: str) -> float:
    return float(table[name])


def rgb(value: str) -> np.ndarray:
    value = value.lstrip("#")
    return np.array([int(value[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)


def hex_of(channels) -> str:
    return "#{:02X}{:02X}{:02X}".format(*(int(round(float(c))) for c in channels))


def mix(left: str, right: str, fraction: float) -> str:
    return hex_of((1 - fraction) * rgb(left) + fraction * rgb(right))


def scale(start: str, end: str, entries: int) -> list[str]:
    """The entries of a colour scale from ``start`` to ``end``, as its lookup table holds them."""
    return [mix(start, end, t) for t in np.linspace(0.0, 1.0, entries)]


def linear(value: str) -> np.ndarray:
    c = rgb(value) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


@functools.cache
def lab(value: str) -> np.ndarray:
    """CIELAB under D65 from sRGB (IEC 61966-2-1), read-only as it is shared."""
    r, g, b = linear(value)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    def f(t: float) -> float:
        return (
            float(np.cbrt(t)) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29
        )

    fx, fy, fz = f(x), f(y), f(z)
    out = np.array([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)])
    out.flags.writeable = False
    return out


def delta_e(left: str, right: str) -> float:
    return float(np.linalg.norm(lab(left) - lab(right)))


def luminance(value: str) -> float:
    r, g, b = linear(value)
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def contrast(left: str, right: str = WHITE) -> float:
    """WCAG 2.1 contrast ratio."""
    a, b = luminance(left), luminance(right)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def chroma(value: str) -> float:
    return float(math.hypot(*lab(value)[1:]))


def nearest_gap(value: str, others) -> float:
    others = list(others)
    return min((delta_e(value, other) for other in others), default=math.inf)


def blend_grid(table: dict[str, str]) -> float:
    """Coarsest 1/(10 2^k) blend step whose neighbouring blends sit below the floor."""
    floor = number(table, "delta_e_floor")
    bases = ruhi_bases(table)
    for step in (0.1, 0.05, 0.025, 0.0125):
        count = round(1 / step)
        widest = max(
            delta_e(
                mix(bases[a], bases[b], i * step),
                mix(bases[a], bases[b], (i + 1) * step),
            )
            for a, b in itertools.combinations(bases, 2)
            for i in range(count)
        )
        if widest < floor:
            return step
    raise ValueError("no blend grid meets the floor")


def ruhi_bases(table: dict[str, str]) -> dict[str, str]:
    return {
        name: table[f"ruhi_{name}"]
        for name in ("coral", "sunshine", "teal", "sky", "magenta")
    }


def candidates(bases: dict[str, str], step: float) -> list[str]:
    count = round(1 / step)
    found = list(dict.fromkeys(bases.values()))
    for a, b in itertools.combinations(bases, 2):
        for i in range(1, count):
            found.append(mix(bases[a], bases[b], i * step))
    return list(dict.fromkeys(found))


def stone_floor(table: dict[str, str]) -> float:
    """Largest per-axis ND(50, s) of Stone, Szafir and Setlur (2014), Table 3."""
    size = number(table, "mark_visual_angle_deg")
    per_axis = [
        number(table, f"stone_c_{axis}") + number(table, f"stone_k_{axis}") / size
        for axis in ("l", "a", "b")
    ]
    return max(per_axis)


def derive(table: dict[str, str], *, strict: bool = True) -> dict:
    """Colours from the CONSTANTS.tsv rules, checked against the recorded values."""
    floor = number(table, "delta_e_floor")
    if math.ceil(stone_floor(table)) != floor:
        raise ValueError(
            f"delta_e_floor {floor} is not the rounded Stone bound {stone_floor(table):.2f}"
        )
    step = blend_grid(table)
    if not math.isclose(step, number(table, "blend_step")):
        raise ValueError(f"blend_step should be {step}")
    graphics = number(table, "contrast_graphics")
    text = number(table, "contrast_text")
    ruhi = ruhi_bases(table)

    fractions = [i * step for i in range(1, round(1 / step))]
    ink_fraction = min(
        fractions, key=lambda f: chroma(mix(ruhi["teal"], ruhi["magenta"], f))
    )
    ink = mix(ruhi["teal"], ruhi["magenta"], ink_fraction)
    if contrast(ink) < text:
        raise ValueError("ink fails the text contrast")

    ramp_start = first_visible(ink, step, graphics)
    ramp = scale(
        mix(WHITE, ink, ramp_start), ink, int(number(table, "colour_scale_entries"))
    )
    bases = dict(ruhi, white=WHITE, ink=ink)
    pool = candidates(bases, step)

    methods = {"gpridge": ruhi["teal"]}
    for name in METHOD_ORDER[1:]:
        reference = table[f"manuscript_{name}"]
        allowed = [
            c
            for c in pool
            if contrast(c) >= graphics
            and delta_e(c, ink) >= floor
            and nearest_gap(c, ramp) >= floor
            and nearest_gap(c, methods.values()) >= floor
        ]
        methods[name] = min(allowed, key=lambda c: (delta_e(c, reference), c))

    elements = {"H": WHITE}
    for name in ELEMENT_ORDER:
        reference = table[f"jmol_{name}"]
        allowed = [
            c
            for c in pool
            if contrast(c, ink) >= graphics
            and delta_e(c, ink) >= floor
            and nearest_gap(c, ramp) >= floor
            and nearest_gap(c, methods.values()) >= floor
            and nearest_gap(c, elements.values()) >= floor
        ]
        elements[name] = min(allowed, key=lambda c: (delta_e(c, reference), c))

    identity = [ink, *methods.values(), *elements.values()]
    dark = [
        c for c in pool if contrast(c) >= text and nearest_gap(c, identity) >= floor
    ]
    if not dark:
        raise ValueError("no heat-map end clears the identity colours")
    favour = max(dark, key=lambda c: (nearest_gap(c, identity), c))
    against = max(dark, key=lambda c: (delta_e(c, favour), c))
    energy = max(
        (c for c in dark if nearest_gap(c, [favour, against]) >= floor),
        key=lambda c: (nearest_gap(c, [*identity, favour, against]), c),
    )

    energy_start = first_visible(energy, step, graphics)
    favour_reach = darkest_under(favour, ink, step, text)
    against_reach = darkest_under(against, ink, step, text)

    derived = {
        "colour_ink": ink,
        "ink_blend_fraction": f"{ink_fraction:.2f}",
        "wiberg_ramp_start": f"{ramp_start:.2f}",
        **{f"colour_{name}": value for name, value in methods.items()},
        **{f"element_{name}": value for name, value in elements.items()},
        "ratio_favours_gpridge": favour,
        "ratio_favours_comparator": against,
        "energy_ramp_end": energy,
        "energy_ramp_start": f"{energy_start:.2f}",
        "ratio_reach_gpridge": f"{favour_reach:.2f}",
        "ratio_reach_comparator": f"{against_reach:.2f}",
    }
    if strict:
        for key, value in derived.items():
            if table.get(key, "").upper() != value.upper():
                raise ValueError(
                    f"CONSTANTS.tsv {key} is {table.get(key)!r}, the rule gives {value}"
                )
    check(table, ink, methods, elements, ramp, [favour, against, energy])
    return {
        "ink": ink,
        "methods": methods,
        "elements": elements,
        "ramp_start": ramp_start,
        "ramp": ramp,
        "favour": favour,
        "against": against,
        "energy": energy,
        "energy_start": energy_start,
        "favour_reach": favour_reach,
        "against_reach": against_reach,
        "derived": derived,
    }


def first_visible(colour: str, step: float, floor: float) -> float:
    """Lightest grid blend of white towards ``colour`` that reaches ``floor`` on white."""
    for i in range(1, round(1 / step) + 1):
        if contrast(mix(WHITE, colour, i * step)) >= floor:
            return i * step
    raise ValueError(f"{colour} never reaches {floor}:1 on white")


def darkest_under(colour: str, text: str, step: float, floor: float) -> float:
    """Darkest grid blend of white towards ``colour`` on which ``text`` keeps ``floor``."""
    reach = 0.0
    for i in range(1, round(1 / step) + 1):
        if contrast(text, mix(WHITE, colour, i * step)) < floor:
            break
        reach = i * step
    if reach == 0.0:
        raise ValueError(f"no blend towards {colour} keeps {floor}:1 for {text}")
    return reach


def check(table, ink, methods, elements, ramp, scales) -> None:
    floor = number(table, "delta_e_floor")
    identity = {"ink": ink, **{f"method {k}": v for k, v in methods.items()}}
    identity.update({f"element {k}": v for k, v in elements.items()})
    for (a, ca), (b, cb) in itertools.combinations(identity.items(), 2):
        if delta_e(ca, cb) < floor:
            raise ValueError(f"{a} and {b} are {delta_e(ca, cb):.1f} apart")
    for name, value in identity.items():
        if name != "ink" and nearest_gap(value, ramp) < floor:
            raise ValueError(f"{name} sits on the Wiberg ramp")
        for end in scales:
            if delta_e(value, end) < floor:
                raise ValueError(f"{name} matches a scale end {end}")
    for name, value in methods.items():
        if contrast(value) < number(table, "contrast_graphics"):
            raise ValueError(f"method {name} fails 3:1 on white")


def report(table: dict[str, str], colours: dict) -> list[str]:
    """Rows of pairwise distances and contrasts for the handoff log."""
    identity = {"ink": colours["ink"], **colours["methods"]}
    identity.update({f"el-{k}": v for k, v in colours["elements"].items()})
    ramp = colours["ramp"]
    lines = [
        "kind\tname\tvalue\tcontrast_white\tcontrast_ink\tnearest\tdelta_e\twiberg_ramp_delta_e"
    ]
    for name, value in identity.items():
        others = {k: v for k, v in identity.items() if k != name}
        close = min(others, key=lambda k: delta_e(value, others[k]))
        lines.append(
            f"identity\t{name}\t{value}\t{contrast(value):.2f}\t{contrast(value, colours['ink']):.2f}"
            f"\t{close}\t{delta_e(value, others[close]):.1f}\t{nearest_gap(value, ramp):.1f}"
        )
    for name in ("favour", "against", "energy"):
        value = colours[name]
        close = min(identity, key=lambda k: delta_e(value, identity[k]))
        lines.append(
            f"scale\t{name}\t{value}\t{contrast(value):.2f}\t{contrast(value, colours['ink']):.2f}"
            f"\t{close}\t{delta_e(value, identity[close]):.1f}\t{nearest_gap(value, ramp):.1f}"
        )
    pairs = [delta_e(a, b) for a, b in itertools.combinations(identity.values(), 2)]
    lines.append(
        f"summary\tminimum identity pair\t{min(pairs):.1f}\tfloor\t{number(table, 'delta_e_floor'):g}\t\t\t"
    )
    return lines


if __name__ == "__main__":
    constants = load()
    print("\n".join(report(constants, derive(constants))))
