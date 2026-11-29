#!/usr/bin/env python3
"""Redraw the Journal of Chemical Information and Modeling figures.

Every plot reads the tables under records/, which fetch_records.py
fills from the pinned dataset revision first. Every number in the drawing
is a row of CONSTANTS.tsv with its basis, and palette.py derives the
colours from those rows. A colour has one meaning in all figures: method
colours mark methods, element colours mark atoms, the white-to-ink scale
marks Wiberg bond order, the two ratio colours mark a cost ratio above
or below 1, and the energy scale marks energy. Reactions, timers, layouts
and atom classes are told apart by position, shape, line style or label.
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import os
import platform
import re
from collections import defaultdict
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.backend_bases as backend_bases
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd
from chemparseplot.parse.surrogate.gpr_optim import MATCH_TOLERANCE, project_on_path
from chemparseplot.plot.benchmark import METHOD_COLORS
from chemparseplot.plot.theme import RUHI_COLORS
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex, to_rgb
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Circle, Patch, Polygon
from matplotlib.patheffects import withStroke
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    LogLocator,
    NullFormatter,
    NullLocator,
)
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

import palette
from fetch_records import ensure_records

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records"
FIGURES = HERE / "figures"
GENERATED = HERE / "generated"
FONTS = HERE / "fonts"

TABLE = palette.load()
COLOURS = palette.derive(TABLE)


def value(name: str) -> float:
    return palette.number(TABLE, name)


WIDTH = value("figure_width_in") * 72
DEPTH = value("figure_depth_max_pt")
TYPE = value("type_pt")
NOTE = value("note_pt")
LEAD = value("leading")
SCRIPT = value("script_scale")
LINE = value("line_floor_pt")
DATA_LINE = value("data_line_pt")
MARK = value("marker_pt")
STRIP_MARK = value("strip_marker_pt")
RING = MARK / SCRIPT
ASPECT = value("panel_aspect")
PITCH = TYPE * LEAD
NOTE_PITCH = NOTE * LEAD
BAR = NOTE * LEAD
GAP = NOTE * LEAD - NOTE
STRIP_LANE = 3 * PITCH
DUMBBELL_LANE = 2 * NOTE_PITCH + MARK + 2 * GAP
BAR_LENGTH = value("colourbar_length_pt")
PER_ROW = int(value("panels_per_row"))
STRIP_HALF = value("strip_half")
MEDIAN_HALF = STRIP_HALF + STRIP_MARK / 2 / STRIP_LANE
LAYOUT_DPI = value("layout_dpi")
TOLERANCE = 72 / value("line_art_dpi")
SCALE_ENTRIES = int(value("colour_scale_entries"))
LABEL_DIRECTIONS = int(value("label_directions"))
LABEL_RINGS = int(value("label_rings"))
NUMBER_DIRECTIONS = int(value("number_directions"))
NUMBER_RINGS = int(value("number_rings"))
DIGITS = int(value("ratio_digits"))
ARROW_EM = value("arrow_em")
POP_THRESHOLD = value("pop_efficiency_threshold")
LABEL_BELOW = value("paired_label_below")
BAND_DISTANCE = value("band_observation_distance")
WIBERG_CONTACT = value("wiberg_contact")
WIBERG_OMIT = value("wiberg_omit")
WIBERG_DOT = value("wiberg_dot")
WIBERG_TICK = value("wiberg_tick_step")
RADIUS_SCALE = value("atom_radius_scale")
BOND_PT = value("bond_pt_per_order")
DOTTED_PT = value("dotted_bond_pt")
STEP_ANGSTROM = value("step_angstrom")
TILT_DEG = value("tilt_deg")
TIMED_PASSES = int(value("rerun_timed_passes"))
WARMUP_PASSES = int(value("rerun_warmup_passes"))
if NOTE != value("type_floor_pt") or MARK != value("type_floor_pt"):
    raise ValueError("note_pt and marker_pt are type_floor_pt")
if TYPE != math.ceil(round(value("type_floor_pt") / SCRIPT * 10, 9)) / 10:
    raise ValueError("type_pt is type_floor_pt over script_scale, rounded up to 0.1 pt")
if not math.isclose(STRIP_MARK, MARK * SCRIPT) or DATA_LINE != 2 * LINE:
    raise ValueError("strip_marker_pt or data_line_pt breaks its rule")
if TIMED_PASSES < value("timing_min_n"):
    raise ValueError("the Pt rerun has fewer timed passes than timing_min_n")

INK = COLOURS["ink"]
WHITE = palette.WHITE
METHOD = COLOURS["methods"]
ELEMENT = COLOURS["elements"]
FAVOUR = COLOURS["favour"]
AGAINST = COLOURS["against"]
MARKER = dict(zip(palette.METHOD_ORDER, TABLE["method_markers"].split(), strict=True))
DASH = {}
for _name, _pattern in zip(
    palette.METHOD_ORDER, TABLE["method_dashes"].split(";"), strict=True
):
    DASH[_name] = (
        "-" if _pattern == "solid" else (0, tuple(float(v) for v in _pattern.split()))
    )
VALIDATION_HATCH = TABLE["validation_hatch"]
STEP_HATCH = TABLE["step_atom_hatch"]
WIBERG_MAP = LinearSegmentedColormap.from_list(
    "wiberg", [palette.mix(WHITE, INK, COLOURS["ramp_start"]), INK], N=SCALE_ENTRIES
)
ENERGY_MAP = LinearSegmentedColormap.from_list(
    "energy",
    [palette.mix(WHITE, COLOURS["energy"], COLOURS["energy_start"]), COLOURS["energy"]],
    N=SCALE_ENTRIES,
)
RATIO_MAP = LinearSegmentedColormap.from_list(
    "ratio",
    [
        palette.mix(WHITE, AGAINST, COLOURS["against_reach"]),
        WHITE,
        palette.mix(WHITE, FAVOUR, COLOURS["favour_reach"]),
    ],
    N=SCALE_ENTRIES,
).with_extremes(bad=WHITE)

FAMILY = "Atkinson Hyperlegible"
NAMES = {
    "gpridge": "GPRidge",
    "plain": "NEB",
    "cineb": "CI-NEB",
    "ocineb": "OCI-NEB",
    "catlearn": "CatLearn",
    "mlfsm": "ML-FSM + dimer",
    "dimer": "eOn dimer",
    "sella": "Sella",
}
BOARDS = {"baker": "Baker–Chan", "birkholz": "Birkholz–Schlegel"}
COMPARATORS = {
    "baker": ("plain", "cineb", "ocineb", "catlearn", "mlfsm"),
    "birkholz": ("dimer", "sella"),
}
METRICS = {"search_calls": "search force calls", "search_wall_s": "search time"}
# Metrics a board does not compare across methods: the comparator clocks of
# this board were not measured on the rank and thread layout of the GPRidge
# runs, so the profile and ratio panels leave them out.
UNCOMPARED = {"birkholz": ("search_wall_s",)}
# Cordero et al., Dalton Trans. 2008, 2832-2838.
COVALENT_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "Si": 1.11,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "Mg": 1.41,
    "Pt": 1.36,
}
LETTERS = "abcdefgh"
WRITTEN: list[str] = []
CASES: dict[str, dict] = {}


def setup_theme() -> None:
    for weight in ("Regular", "Bold"):
        path = FONTS / f"AtkinsonHyperlegible-{weight}.ttf"
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} is not in {FONTS}")
        font_manager.fontManager.addfont(str(path))
    found = font_manager.findfont(FAMILY, fallback_to_default=False)
    if "Atkinson" not in found:
        raise RuntimeError(f"{FAMILY} is not installed ({found})")
    face = FT2Font(str(FONTS / "AtkinsonHyperlegible-Regular.ttf"))
    if not math.isclose((face.ascender - face.descender) / face.units_per_EM, LEAD):
        raise ValueError("leading differs from the font line height")
    for name, colour in RUHI_COLORS.items():
        if TABLE[f"ruhi_{name}"].upper() != colour.upper():
            raise ValueError(f"ruhi_{name} differs from chemparseplot")
    for name in palette.METHOD_ORDER[1:]:
        if TABLE[f"manuscript_{name}"].upper() != METHOD_COLORS[name].upper():
            raise ValueError(f"manuscript_{name} differs from chemparseplot")
    plt.rcParams.update(
        {
            "font.family": FAMILY,
            "font.size": TYPE,
            "axes.titlesize": TYPE,
            "axes.labelsize": TYPE,
            "xtick.labelsize": TYPE,
            "ytick.labelsize": TYPE,
            "legend.fontsize": TYPE,
            "legend.title_fontsize": TYPE,
            "figure.titlesize": TYPE,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "mathtext.fontset": "custom",
            "mathtext.rm": FAMILY,
            "mathtext.it": FAMILY,
            "mathtext.sf": FAMILY,
            "mathtext.tt": FAMILY,
            "mathtext.cal": FAMILY,
            "mathtext.bf": f"{FAMILY}:bold",
            "mathtext.fallback": None,
            "mathtext.default": "regular",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "patch.edgecolor": INK,
            "hatch.color": INK,
            "lines.color": INK,
            "axes.prop_cycle": matplotlib.cycler(color=[INK]),
            "axes.linewidth": LINE,
            "xtick.major.width": LINE,
            "ytick.major.width": LINE,
            "xtick.minor.width": LINE,
            "ytick.minor.width": LINE,
            "patch.linewidth": LINE,
            "hatch.linewidth": LINE,
            "lines.linewidth": DATA_LINE,
            "lines.markersize": MARK,
            "lines.markeredgewidth": LINE,
            "errorbar.capsize": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0,
            "figure.dpi": LAYOUT_DPI,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
        }
    )
    # The PDF backend starts every graphics context at black. The ink has
    # to be that default, or a stroke that sets no colour stays black.
    original = backend_bases.GraphicsContextBase.__init__

    def ink_init(self) -> None:
        original(self)
        red, green, blue = to_rgb(INK)
        self._rgb = (red, green, blue, 1.0)

    backend_bases.GraphicsContextBase.__init__ = ink_init


SCRATCH: list = []


@functools.lru_cache(maxsize=None)
def text_box(text: str, size: float, bold: bool = False) -> tuple[float, float, float]:
    """Width of the box Matplotlib lays out for one line, and its reach above and below the baseline, in points."""
    if not SCRATCH:
        scratch = matplotlib.figure.Figure(figsize=(1, 1), dpi=LAYOUT_DPI)
        FigureCanvasAgg(scratch)
        SCRATCH.append(scratch)
    scratch = SCRATCH[0]
    probe = scratch.text(
        0,
        0,
        text,
        fontsize=size,
        fontweight="bold" if bold else "normal",
        va="baseline",
    )
    box = probe.get_window_extent(scratch.canvas.get_renderer())
    origin = scratch.transFigure.transform((0, 0))
    probe.remove()
    scale = 72 / scratch.dpi
    return box.width * scale, (box.y1 - origin[1]) * scale, (origin[1] - box.y0) * scale


def text_height(text: str, size: float, bold: bool = False) -> float:
    _, above, below = text_box(text, size, bold)
    return above + below


def font_metric(name: str) -> float:
    """A font table value in em."""
    face = FT2Font(str(FONTS / "AtkinsonHyperlegible-Regular.ttf"))
    if name == "underline":
        return face.underline_thickness / face.units_per_EM
    return face.get_sfnt_table("OS/2")[name] / face.units_per_EM


def ratio_text(x: float) -> str:
    return f"{x:.{DIGITS}g}"


def plain(v: float) -> str:
    return f"{v:g}"


def median_iqr(values) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=float)
    low, high = np.percentile(data, [25, 75])
    return float(np.median(data)), float(low), float(high)


def strip_offsets(n: int) -> np.ndarray:
    golden = (math.sqrt(5) - 1) / 2
    return (
        np.array([((k * golden) % 1.0) * 2 - 1 for k in range(1, n + 1)]) * STRIP_HALF
    )


def has_script(text: str) -> bool:
    return "_" in text or "^" in text


def label_size(text: str) -> float:
    """Note type unless the label carries a sub- or superscript."""
    return TYPE if has_script(text) else NOTE


# Axes.


def series_floor(x: float) -> float:
    exponent = math.floor(math.log10(x))
    for mantissa in (5, 2, 1):
        candidate = mantissa * 10.0**exponent
        if candidate < x * (1 - 1e-12):
            return candidate
    return 5 * 10.0 ** (exponent - 1)


def series_ceil(x: float) -> float:
    exponent = math.floor(math.log10(x))
    for mantissa in (1, 2, 5, 10):
        candidate = mantissa * 10.0**exponent
        if candidate > x * (1 + 1e-12):
            return candidate
    raise AssertionError(x)


def series_between(lo: float, hi: float) -> list[float]:
    """The 1-2-5 values from ``lo`` to ``hi``, or every whole mantissa when that gives fewer than three."""

    def collect(mantissas) -> list[float]:
        found = []
        for exponent in range(
            math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1
        ):
            for mantissa in mantissas:
                v = float(f"{mantissa * 10.0**exponent:.12g}")
                if lo * (1 - 1e-9) <= v <= hi * (1 + 1e-9):
                    found.append(v)
        return found

    found = collect((1, 2, 5))
    return found if len(found) >= 3 else collect(range(1, 10))


def get_axis(ax, which: str):
    return ax.xaxis if which == "x" else ax.yaxis


def set_series(ax, which: str, low: float, high: float) -> None:
    axis = get_axis(ax, which)
    (ax.set_xlim if which == "x" else ax.set_ylim)(low, high)
    ticks = series_between(low, high)
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _pos: plain(v)))
    axis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
    axis.set_minor_formatter(NullFormatter())
    axis.series_ticks = ticks


def log_axis(
    ax, which: str, values, *, lo: float | None = None, hi: float | None = None
) -> tuple[float, float]:
    """Logarithmic axis whose limits run outward to the 1-2-5 series."""
    data = [float(v) for v in values if v is not None and np.isfinite(v) and v > 0]
    low = series_floor(min(data)) if lo is None else lo
    high = series_ceil(max(data)) if hi is None else hi
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    set_series(ax, which, low, high)
    get_axis(ax, which).data_range = (min(data), max(data))
    return low, high


def count_axis(ax, which: str, counts) -> list[float]:
    """Logarithmic axis ticked at the measured counts and ending at the outer ones."""
    values = sorted({float(c) for c in counts})
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    (ax.set_xlim if which == "x" else ax.set_ylim)(values[0], values[-1])
    axis = get_axis(ax, which)
    axis.set_major_locator(FixedLocator(values))
    axis.set_major_formatter(FuncFormatter(lambda v, _pos: plain(v)))
    axis.set_minor_locator(NullLocator())
    return values


def axis_length(ax, which: str) -> float:
    box = ax.get_window_extent()
    return (box.width if which == "x" else box.height) * 72 / ax.figure.dpi


def make_room(
    ax, which: str, lo_data: float, hi_data: float, below: float, above: float
) -> None:
    """Move the limits out so ``below`` and ``above`` points lie free beyond the data."""
    log = (ax.get_xscale() if which == "x" else ax.get_yscale()) == "log"
    f = math.log10 if log else (lambda v: v)
    g = (lambda u: 10.0**u) if log else (lambda u: u)
    length = axis_length(ax, which)
    p, q = below / length, above / length
    if p + q >= 1:
        raise ValueError("the labels do not fit the axis")
    a, b = f(lo_data), f(hi_data)
    span = (b - a) / (1 - p - q)
    low, high = g(a - p * span), g(b + q * span)
    current = (ax.get_xlim if which == "x" else ax.get_ylim)()
    low, high = min(low, current[0]), max(high, current[1])
    if log and getattr(get_axis(ax, which), "series_ticks", None):
        set_series(
            ax,
            which,
            series_floor(low) if low < current[0] else current[0],
            series_ceil(high) if high > current[1] else current[1],
        )
    else:
        (ax.set_xlim if which == "x" else ax.set_ylim)(low, high)


def thin_ticks(fig) -> None:
    """Label the decades that fit, then the 5s, the 2s and the other mantissas, each class on the whole axis or not at all."""
    pending = [
        (ax, axis)
        for ax in fig.axes
        for axis in (ax.xaxis, ax.yaxis)
        if getattr(axis, "series_ticks", None)
    ]
    if not pending:
        return
    fig.canvas.draw()
    scale = 72 / fig.dpi
    for ax, axis in pending:
        horizontal = axis is ax.xaxis

        def span(v: float) -> tuple[float, float]:
            point = ax.transData.transform((v, 1) if horizontal else (1, v))
            centre = (point[0] if horizontal else point[1]) * scale
            half = (
                text_box(plain(v), TYPE)[0]
                if horizontal
                else text_height(plain(v), TYPE)
            ) / 2 + space_width(TYPE, False) / 2
            return centre - half, centre + half

        def free(s: tuple[float, float], kept: list) -> bool:
            return all(s[1] <= a or s[0] >= b for a, b in kept)

        classes = defaultdict(list)
        for v in axis.series_ticks:
            classes[int(round(v / 10 ** math.floor(math.log10(v) + 1e-9)))].append(v)
        kept: list[tuple[float, float]] = []
        chosen = []
        for v in classes[1]:
            if free(span(v), kept):
                kept.append(span(v))
                chosen.append(v)
        rest = sorted(
            v
            for mantissa, values in classes.items()
            if mantissa not in (1, 2, 5)
            for v in values
        )
        for group in (classes[5], classes[2], rest):
            trial = list(kept)
            for v in group:
                if not free(span(v), trial):
                    break
                trial.append(span(v))
            else:
                kept = trial
                chosen += group
                continue
            break
        axis.set_major_locator(FixedLocator(sorted(chosen)))


def category_pitch(labels, size: float = TYPE) -> float:
    """Row pitch for category labels: the line pitch, or the tallest label box."""
    return max([size * LEAD] + [text_height(label, size) for label in labels])


def label_angle(ax, labels: list[str]) -> float:
    """Turn of one-per-column labels: flat if the widest clears its column, else the least whole degree whose rows clear."""
    pitch = ax.get_window_extent().width * 72 / ax.figure.dpi / len(labels)
    if (
        max(text_box(label, TYPE)[0] for label in labels) + space_width(TYPE, False)
        <= pitch
    ):
        return 0.0
    if PITCH > pitch:
        raise ValueError("the column labels clear each other at no angle")
    return float(math.ceil(math.degrees(math.asin(PITCH / pitch))))


def lanes(ax, labels: list[str]) -> None:
    """Categories top to bottom, one lane each, labelled on the left."""
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def column_text(
    ax, y: float, text: str, *, size: float = NOTE, va: str = "center", **kwargs
) -> None:
    """Text in a column right of the axes, level with data value ``y``."""
    ax.annotate(
        text,
        xy=(1.0, y),
        xycoords=ax.get_yaxis_transform(),
        xytext=(GAP, 0),
        textcoords="offset points",
        ha="left",
        va=va,
        fontsize=size,
        annotation_clip=False,
        **kwargs,
    )


def new_figure(height: float, layout: str | None = "constrained"):
    if height > DEPTH + 1e-6:
        raise ValueError(f"figure is {height:.0f} pt deep, more than {DEPTH:.0f}")
    fig = plt.figure(figsize=(WIDTH / 72, height / 72), layout=layout)
    if layout == "constrained":
        fig.get_layout_engine().set(w_pad=GAP / 72, h_pad=GAP / 72, wspace=0, hspace=0)
    return fig


def correction_passes(start: float, tolerance: float) -> int:
    """Passes of a correction that at least halves its change each pass, from ``start`` to ``tolerance``."""
    return 1 + math.ceil(math.log2(start / tolerance))


def halved(change: float, before: float, what: str) -> float:
    if change > before / 2:
        raise ValueError(
            f"{what} does not settle: a change of {before:.3g} is followed by {change:.3g}"
        )
    return change


def settle(fig, rows) -> float:
    """Correct the figure depth until each plot area has its target height.

    ``rows`` pairs one axes of each grid row with its target height in
    points, or with a function of the axes width in points. When the
    ``aspect`` targets do not fit in figure_depth_max_pt they shrink by
    one common factor, which is returned; other targets never shrink.
    The plot areas must come within layout_tolerance of their targets,
    and each pass must halve the gap; otherwise this raises.
    """
    before = math.inf
    for _ in range(correction_passes(DEPTH, TOLERANCE)):
        fig.canvas.draw()
        if fit_titles(fig):
            fig.canvas.draw()
        have = fixed = flexible = 0.0
        for ax, target in rows:
            box = ax.get_window_extent()
            width, height = box.width * 72 / fig.dpi, box.height * 72 / fig.dpi
            have += height
            if target is aspect:
                flexible += target(width)
            else:
                fixed += target(width) if callable(target) else target
        depth = fig.get_size_inches()[1] * 72
        overhead = depth - have
        shrink = 1.0
        if overhead + fixed + flexible > DEPTH + 1e-6:
            if flexible == 0 or DEPTH - overhead - fixed <= 0:
                raise ValueError(
                    f"figure needs {overhead + fixed + flexible:.0f} pt, more than {DEPTH:.0f}"
                )
            shrink = (DEPTH - overhead - fixed) / flexible
        want = fixed + shrink * flexible
        if abs(want - have) <= TOLERANCE:
            return shrink
        before = halved(abs(want - have), before, "the figure depth")
        fig.set_size_inches(WIDTH / 72, min(DEPTH, overhead + want) / 72)
    raise ValueError(
        f"the figure depth is still {before:.3g} pt off after the last pass"
    )


def fit_titles(fig) -> bool:
    """Break a panel title at ", " where it would run into the next panel or off the page.

    When one title of a row breaks, the others in that row break at each
    ", " too, as long as that gives no more lines than the deepest title.
    """
    renderer = fig.canvas.get_renderer()
    scale = 72 / fig.dpi
    boxes = [
        (ax, ax.get_window_extent(renderer)) for ax in fig.axes if ax.get_visible()
    ]
    wraps = []
    for ax, box in boxes:
        title = ax._left_title
        if not hasattr(title, "source"):
            title.source = title.get_text()
        if not title.source or "\n" in title.source:
            continue
        limit = fig.bbox.x1
        for other, obox in boxes:
            if (
                other is not ax
                and obox.x0 > box.x0 + 1
                and obox.y0 < box.y1
                and obox.y1 > box.y0
            ):
                limit = min(limit, obox.x0)
        room = (limit - box.x0) * scale - GAP
        size = title.get_fontsize()
        bold = title.get_fontweight() in ("bold", 700)
        segments = title.source.split(", ")
        lines: list[str] = []
        for segment in segments:
            if lines and text_box(f"{lines[-1]}, {segment}", size, bold)[0] <= room:
                lines[-1] = f"{lines[-1]}, {segment}"
            else:
                lines.append(segment)
        wraps.append((title, box, segments, lines))
    changed = False
    for title, box, segments, lines in wraps:
        deepest = max(
            len(other) for _t, b, _s, other in wraps if b.y0 < box.y1 and b.y1 > box.y0
        )
        if len(lines) < deepest and len(segments) <= deepest:
            lines = segments
        wrapped = "\n".join(lines)
        if wrapped != title.get_text():
            title.set_text(wrapped)
            changed = True
    return changed


def aspect(width: float) -> float:
    return width * ASPECT


def legend_columns(handles, size: float) -> int:
    widths = [text_box(h.get_label(), size)[0] for h in handles]
    params = plt.rcParams
    extra = (
        params["legend.handlelength"]
        + params["legend.handletextpad"]
        + params["legend.columnspacing"]
    ) * size
    widest = max(widths) + extra
    return max(1, min(len(handles), int((WIDTH - 2 * GAP) // widest)))


def legend(fig, handles, size: float = TYPE) -> None:
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=legend_columns(handles, size),
        fontsize=size,
    )


@dataclass
class Shape:
    """A text box in points: centre, unit axes and half extents."""

    centre: np.ndarray
    u: np.ndarray
    v: np.ndarray
    half_u: float
    half_v: float

    def corners(self) -> np.ndarray:
        return np.array(
            [
                self.centre + a * self.half_u * self.u + b * self.half_v * self.v
                for a in (-1, 1)
                for b in (-1, 1)
            ]
        )

    def bounds(self) -> tuple[float, float, float, float]:
        c = self.corners()
        return (
            float(c[:, 0].min()),
            float(c[:, 1].min()),
            float(c[:, 0].max()),
            float(c[:, 1].max()),
        )

    def meets(self, other: Shape, slack: float) -> bool:
        """Separating-axis test with both boxes shrunk by ``slack``."""
        d = other.centre - self.centre
        for axis in (self.u, self.v, other.u, other.v):
            reach = sum(
                max(h - slack, 0.0) * abs(float(e @ axis))
                for h, e in (
                    (self.half_u, self.u),
                    (self.half_v, self.v),
                    (other.half_u, other.u),
                    (other.half_v, other.v),
                )
            )
            if abs(float(d @ axis)) >= reach:
                return False
        return True


def text_shape(text, renderer, scale: float) -> Shape:
    box = text.get_window_extent(renderer)
    centre = np.array([(box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2]) * scale
    angle = text.get_rotation()
    if angle % 180 == 0:
        return Shape(
            centre,
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            box.width * scale / 2,
            box.height * scale / 2,
        )
    text.set_rotation(0)
    flat = text.get_window_extent(renderer)
    text.set_rotation(angle)
    t = math.radians(angle)
    u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    return Shape(centre, u, v, flat.width * scale / 2, flat.height * scale / 2)


def drawn_texts(fig) -> list:
    """Every text the renderer draws, with its shape in points."""
    renderer = fig.canvas.get_renderer()
    scale = 72 / fig.dpi
    found = []

    def add(text, where: str) -> None:
        if text.get_visible() and text.get_text().strip():
            found.append((text, where, text_shape(text, renderer, scale)))

    for text in fig.texts:
        add(text, "title" if text is fig._suptitle else "figure")
    for box in fig.legends:
        for text in box.get_texts():
            add(text, "legend")
    for ax in fig.axes:
        for text in (ax.title, ax._left_title, ax._right_title):
            add(text, "title")
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                if not axis.get_visible():
                    continue
                add(axis.label, "label")
                for tick in axis._update_ticks():
                    for text in (tick.label1, tick.label2):
                        add(text, "tick")
        for text in ax.texts:
            add(text, "note")
    return found


@dataclass
class Mark:
    """A drawn marker: its centre and outline in points and its edge width."""

    centre: np.ndarray
    outline: np.ndarray
    edge: float

    def near(self, box, pad: float) -> bool:
        """Whether the outline, edge included, comes within ``pad`` of the box."""
        reach = pad + self.edge / 2
        x0, y0, x1, y1 = box
        x, y = self.outline[:, 0], self.outline[:, 1]
        return bool(
            np.any(
                (x > x0 - reach)
                & (x < x1 + reach)
                & (y > y0 - reach)
                & (y < y1 + reach)
            )
        )

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.outline.min(axis=0) - self.edge / 2, self.outline.max(
            axis=0
        ) + self.edge / 2


def marker_outline(path, size: float) -> np.ndarray:
    """Points along a marker path drawn ``size`` points across, in points.

    Each curve is sampled so that a square keeps its corners and a circle
    its round edge, and every point of the outline lies within
    layout_tolerance of a sample (the outline_samples rule).
    """
    found = []
    for segment, _code in path.iter_bezier():
        legs = np.diff(segment.control_points, axis=0) * size
        speed = len(legs) * float(np.hypot(legs[:, 0], legs[:, 1]).max(initial=0.0))
        t = np.linspace(0, 1, 1 + math.ceil(speed / (2 * TOLERANCE)))
        found.append(segment(t) * size)
    return np.concatenate(found)


def drawn_segments(ax, skip: tuple = ()) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Every stroked line segment of the axes in points, with its width."""
    scale = 72 / ax.figure.dpi
    found = []
    for line in ax.get_lines():
        if (
            line in skip
            or line.get_linestyle() in ("None", "none", " ", "")
            or line.get_linewidth() <= 0
        ):
            continue
        xy = line.get_transform().transform(line.get_xydata()) * scale
        found += [
            (p, q, line.get_linewidth())
            for p, q in itertools.pairwise(xy)
            if np.all(np.isfinite(p)) and np.all(np.isfinite(q))
        ]
    return found


def grown(box, pad: float) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def drawn_marks(ax) -> list[Mark]:
    scale = 72 / ax.figure.dpi
    marks = []
    for line in ax.get_lines():
        if line.get_marker() in (None, "None", "", " ") or line.get_markersize() <= 0:
            continue
        style = MarkerStyle(line.get_marker())
        shape = marker_outline(
            style.get_path().transformed(style.get_transform()), line.get_markersize()
        )
        xy = line.get_transform().transform(
            np.column_stack([line.get_xdata(), line.get_ydata()])
        )
        marks += [
            Mark(p * scale, p * scale + shape, line.get_markeredgewidth())
            for p in xy
            if np.all(np.isfinite(p))
        ]
    for collection in ax.collections:
        if not hasattr(collection, "get_sizes"):
            continue
        offsets = collection.get_offsets()
        sizes = collection.get_sizes()
        paths = collection.get_paths()
        if not len(offsets) or not len(sizes) or not paths:
            continue
        widths = collection.get_linewidths()
        xy = collection.get_offset_transform().transform(offsets)
        for k, p in enumerate(xy):
            shape = marker_outline(
                paths[k % len(paths)], math.sqrt(sizes[k % len(sizes)])
            )
            edge = widths[k % len(widths)] if len(widths) else 0.0
            marks.append(Mark(p * scale, p * scale + shape, edge))
    return marks


PROBLEMS: list[str] = []


def check_layout(fig, name: str) -> None:
    """Record any text outside the page, on another text or on a marker."""
    fig.canvas.draw()
    width, height = fig.get_size_inches() * 72
    texts = drawn_texts(fig)
    slack = 72 / fig.dpi
    for text, where, shape in texts:
        x0, y0, x1, y1 = shape.bounds()
        if x0 < -slack or y0 < -slack or x1 > width + slack or y1 > height + slack:
            PROBLEMS.append(f"{name}: {where} {text.get_text()!r} leaves the page")
    for (a, wa, sa), (b, wb, sb) in itertools.combinations(texts, 2):
        if sa.meets(sb, slack):
            PROBLEMS.append(
                f"{name}: {wa} {a.get_text()!r} touches {wb} {b.get_text()!r}"
            )
    for ax in fig.axes:
        marks = drawn_marks(ax)
        for text, where, shape in texts:
            if where != "note" or text.axes is not ax:
                continue
            x0, y0, x1, y1 = shape.bounds()
            shrunk = (x0 + slack, y0 + slack, x1 - slack, y1 - slack)
            if any(mark.near(shrunk, 0.0) for mark in marks):
                PROBLEMS.append(f"{name}: note {text.get_text()!r} covers a marker")
        frame = ax.get_window_extent()
        x0, y0, x1, y1 = (
            np.array([frame.x0, frame.y0, frame.x1, frame.y1]) * 72 / fig.dpi
        )
        for mark in marks:
            low, high = mark.bounds()
            if (
                low[0] < x0 - slack
                or low[1] < y0 - slack
                or high[0] > x1 + slack
                or high[1] > y1 + slack
            ):
                PROBLEMS.append(
                    f"{name}: a marker at {mark.centre.round(1).tolist()} pt crosses the plot frame"
                )


def save(fig, name: str) -> None:
    width, height = fig.get_size_inches() * 72
    if abs(width - WIDTH) > 1e-6 or height > DEPTH + 1e-6:
        raise ValueError(f"{name} is {width:.1f} by {height:.1f} pt")
    thin_ticks(fig)
    check_layout(fig, name)
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    recolor_pdf(path)
    WRITTEN.append(name)


def recolor_pdf(path: Path) -> None:
    """Replace leftover black colour operators with the ink.

    Matplotlib writes ``0 G`` or ``0 g`` when a path sets no colour of its
    own. The replacement keeps the embedded fonts and is deterministic.
    """
    red, green, blue = to_rgb(INK)
    stroke = f"{red:.6f} {green:.6f} {blue:.6f} RG".encode()
    fill = f"{red:.6f} {green:.6f} {blue:.6f} rg".encode()
    reader = PdfReader(str(path))
    meta = reader.metadata
    changed = False
    for page in reader.pages:
        contents = page.get_contents()
        if contents is None:
            continue
        data = contents.get_data()
        updated = re.sub(rb"(?<![\d.])0 G(?![\w])", stroke, data)
        updated = re.sub(rb"(?<![\d.])0 g(?![\w])", fill, updated)
        updated = re.sub(rb"(?<![\d.])0 0 0 RG", stroke, updated)
        updated = re.sub(rb"(?<![\d.])0 0 0 rg", fill, updated)
        if updated == data:
            continue
        stream = DecodedStreamObject()
        stream.set_data(updated)
        page[NameObject("/Contents")] = stream
        changed = True
    if not changed:
        return
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    for page in writer.pages:
        page.compress_content_streams()
    if meta is not None:
        writer.add_metadata({key: v for key, v in meta.items() if v})
    with path.open("wb") as handle:
        writer.write(handle)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


# Chemical names. Titles are mhchem markup. Atkinson Hyperlegible has no
# arrow glyph, so a reaction arrow is drawn as a line and a head.


@dataclass
class Token:
    kind: str
    text: str = ""
    breaks: bool = False
    space: bool = False


def split_ce(raw: str) -> list[tuple[str, str]]:
    out, i = [], 0
    while True:
        j = raw.find("\\ce{", i)
        if j < 0:
            out.append(("plain", raw[i:]))
            break
        out.append(("plain", raw[i:j]))
        depth, k = 1, j + 4
        while depth:
            depth += {"{": 1, "}": -1}.get(raw[k], 0)
            k += 1
        out.append(("ce", raw[j + 4 : k - 1]))
        i = k
    return [piece for piece in out if piece[1]]


def species(text: str, bold: bool) -> str:
    match = re.fullmatch(r"(\d+)\s+(.+)", text)
    if match:
        return f"{match.group(1)} {species(match.group(2), bold)}"
    parts, i, previous = [], 0, ""
    while i < len(text):
        ch = text[i]
        if ch == "_" and text[i + 1 : i + 2] == "{":
            end = text.index("}", i)
            parts.append(f"_{{\\mathrm{{{text[i + 2 : end]}}}}}")
            previous = "}"
            i = end + 1
        elif ch.isdigit() and previous != "}":
            j = i
            while j < len(text) and text[j].isdigit():
                j += 1
            parts.append(f"_{{{text[i:j]}}}")
            previous = "digit"
            i = j
        elif ch in "+-" and i == len(text) - 1:
            parts.append(f"^{{{ch}}}")
            i += 1
        else:
            parts.append(ch)
            previous = ch
            i += 1
    body = "".join(parts)
    if not has_script(body):
        return text
    command = "\\mathbf" if bold else "\\mathrm"
    return f"${command}{{{body}}}$"


def ce_tokens(raw: str, bold: bool = False) -> list[Token]:
    """Tokens of a title; a line may break before a token marked ``breaks``."""
    tokens: list[Token] = []

    def add(text: str, *, space: bool = False, breaks: bool = False) -> None:
        if tokens and tokens[-1].kind == "text" and not (space or breaks):
            tokens[-1].text += text
        else:
            tokens.append(Token("text", text, breaks, space))

    for kind, piece in split_ce(raw):
        if kind == "plain":
            state = None
            for part in re.split(r"(, | \()", piece):
                if part == ", ":
                    add(",")
                    state = "comma"
                elif part == " (":
                    state = "paren"
                elif part:
                    if state == "comma":
                        add(part, space=True, breaks=True)
                    elif state == "paren":
                        add("(" + part, space=True, breaks=True)
                    else:
                        add(part)
                    state = None
            continue
        for s, side in enumerate(piece.split(" -> ")):
            if s:
                tokens.append(Token("arrow"))
            add(
                " + ".join(species(name, bold) for name in side.split(" + ")),
                breaks=bool(s),
            )
    return tokens


def ce_text(raw: str, bold: bool = False) -> str:
    """Mathtext for a name with no reaction arrow."""
    out = ""
    for token in ce_tokens(raw, bold):
        if token.kind == "arrow":
            raise ValueError(f"{raw!r} has an arrow")
        out += (" " if token.space else "") + token.text
    return out


def space_width(size: float, bold: bool) -> float:
    return text_box("a b", size, bold)[0] - text_box("ab", size, bold)[0]


def token_width(token: Token, size: float, bold: bool) -> float:
    if token.kind == "arrow":
        return ARROW_EM * size + 2 * space_width(size, bold)
    return text_box(token.text, size, bold)[0]


def wrap(
    tokens: list[Token], size: float, width: float, bold: bool = False
) -> list[list[tuple[Token, bool]]]:
    """Lines of (token, space before) that fit ``width`` where breaks allow."""
    lines: list[list[tuple[Token, bool]]] = [[]]
    used = 0.0
    for token in tokens:
        w = token_width(token, size, bold)
        gap = space_width(size, bold) if token.space and lines[-1] else 0.0
        if lines[-1] and token.breaks and used + gap + w > width:
            lines.append([])
            used, gap = 0.0, 0.0
        lines[-1].append((token, gap > 0))
        used += gap + w
    return lines


def one_line(tokens: list[Token]) -> list[tuple[Token, bool]]:
    return [(token, token.space and k > 0) for k, token in enumerate(tokens)]


def line_width(line, size: float, bold: bool) -> float:
    return sum(
        token_width(t, size, bold) + (space_width(size, bold) if s else 0.0)
        for t, s in line
    )


def draw_line(
    fig, x: float, y: float, line, size: float, *, bold=False, align="center"
) -> None:
    """Draw one title line with its baseline ``y`` points above the bottom."""
    height = fig.get_size_inches()[1] * 72
    total = line_width(line, size, bold)
    pen = {"center": x - total / 2, "left": x, "right": x - total}[align]
    x_height = font_metric("sxHeight") * size
    for token, spaced in line:
        if spaced:
            pen += space_width(size, bold)
        w = token_width(token, size, bold)
        if token.kind == "text":
            fig.text(
                pen / WIDTH,
                y / height,
                token.text,
                fontsize=size,
                fontweight="bold" if bold else "normal",
                ha="left",
                va="baseline",
            )
        else:
            pad = space_width(size, bold)
            stroke = max(LINE, font_metric("underline") * size)
            head = x_height / 2
            start, tip, mid = pen + pad, pen + w - pad, y + x_height / 2
            fig.add_artist(
                Line2D(
                    [start / WIDTH, (tip - head) / WIDTH],
                    [mid / height, mid / height],
                    lw=stroke,
                    color=INK,
                    solid_capstyle="butt",
                    transform=fig.transFigure,
                )
            )
            fig.add_artist(
                Polygon(
                    [
                        [(tip - head) / WIDTH, (mid + head / 2) / height],
                        [tip / WIDTH, mid / height],
                        [(tip - head) / WIDTH, (mid - head / 2) / height],
                    ],
                    closed=True,
                    facecolor=INK,
                    edgecolor="none",
                    transform=fig.transFigure,
                )
            )
        pen += w


def load_cases() -> dict[str, dict]:
    rows = read_tsv(RECORDS / "chemistry" / "cases.tsv")
    cases = {row["case"]: row for row in rows}
    if len(cases) != len(rows):
        raise ValueError("cases.tsv repeats a case")
    return cases


def case_title(case: str) -> str:
    return ce_text(CASES[case]["title"])


# Geometry.


def read_frames(path: Path) -> list[dict]:
    """CON frames with symbols, coordinates, cell and the fixed flag."""
    lines = path.read_text().splitlines()
    frames, i = [], 0
    while i + 9 < len(lines):
        try:
            cell = [float(v) for v in lines[i + 2].split()[:3]]
            angles = [float(v) for v in lines[i + 3].split()[:3]]
            ntypes = int(lines[i + 6].split()[0])
            counts = [int(v) for v in lines[i + 7].split()[:ntypes]]
        except (ValueError, IndexError):
            break
        i += 9
        syms, xyz, fixed = [], [], []
        for count in counts:
            symbol = lines[i].split()[0]
            i += 2
            for _ in range(count):
                parts = lines[i].split()
                syms.append(symbol)
                xyz.append([float(parts[0]), float(parts[1]), float(parts[2])])
                fixed.append(int(float(parts[3])))
                i += 1
        frames.append(
            {
                "symbols": syms,
                "positions": np.asarray(xyz, dtype=float),
                "fixed": np.asarray(fixed, dtype=int),
                "cell": np.asarray(cell),
                "angles": np.asarray(angles),
            }
        )
    if not frames:
        raise ValueError(f"{path} has no coordinates")
    return frames


def align_to(reference: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Kabsch rotation that maps ``positions`` onto ``reference``."""
    centroid_ref = reference.mean(axis=0)
    centroid = positions.mean(axis=0)
    covariance = (reference - centroid_ref).T @ (positions - centroid)
    left, _, right = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(left @ right))
    rotation = left @ np.diag([1.0, 1.0, sign]) @ right
    return (positions - centroid) @ rotation.T + centroid_ref


def read_wbo(path: Path) -> list[tuple[int, int, float]]:
    pairs = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            pairs.append((int(parts[0]) - 1, int(parts[1]) - 1, float(parts[2])))
    return pairs


def drawn_bonds(symbols, positions, pairs) -> list[tuple[int, int, float]]:
    """Wiberg pairs kept by the manuscript cutoffs. No radius-sum fallback."""
    kept = []
    for i, j, order in pairs:
        if order < WIBERG_OMIT:
            continue
        limit = WIBERG_CONTACT * (
            COVALENT_RADII[symbols[i]] + COVALENT_RADII[symbols[j]]
        )
        if np.linalg.norm(positions[i] - positions[j]) > limit:
            continue
        kept.append((i, j, order))
    return kept


def state_slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


@dataclass
class Molecule:
    symbols: list[str]
    xy: np.ndarray
    depth: np.ndarray
    bonds: list[tuple[int, int, float]]
    numbered: list[int]

    @property
    def radii(self) -> np.ndarray:
        return np.array([RADIUS_SCALE * COVALENT_RADII[s] for s in self.symbols])

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.radii[:, None]
        return (self.xy - r).min(axis=0), (self.xy + r).max(axis=0)

    def span(self) -> np.ndarray:
        lo, hi = self.bounds()
        return hi - lo


@dataclass
class Cell:
    molecule: Molecule
    title: list[Token]
    case: str = ""
    bold: bool = False
    subtitle: list = field(default_factory=list)
    footer: list[str] = field(default_factory=list)

    def lines(self) -> list[tuple[list, bool]]:
        return [(one_line(self.title), self.bold)] + [
            (line, False) for line in self.subtitle
        ]


def line_extent(line, size: float, bold: bool) -> tuple[float, float]:
    """Reach of a title line above and below its baseline."""
    _, above, below = text_box("l", size, bold)
    for token, _spaced in line:
        if token.kind == "text":
            _, a, b = text_box(token.text, size, bold)
            above, below = max(above, a), max(below, b)
    return above, below


def heading_line(heading: str):
    return one_line(ce_tokens(heading, bold=True))


def molecule(
    case: str, state: str, reference: np.ndarray | None, numbered_pairs
) -> tuple[Molecule, np.ndarray]:
    folder = RECORDS / "chemistry" / "structures" / case
    slug = state_slug(state)
    frame = read_frames(folder / f"{slug}.con")[0]
    positions = frame["positions"]
    ref = positions if reference is None else reference
    aligned = align_to(ref, positions)
    origin = ref.mean(axis=0)
    _, _, vt = np.linalg.svd(ref - origin, full_matrices=True)
    projected = (aligned - origin) @ vt.T
    bonds = drawn_bonds(frame["symbols"], positions, read_wbo(folder / f"{slug}.wbo"))
    numbered = []
    for i, j in numbered_pairs:
        for k in (i, j):
            if k not in numbered:
                numbered.append(k)
    return Molecule(
        frame["symbols"], projected[:, :2], projected[:, 2], bonds, numbered
    ), ref


def circle_hits(box, centre, radius) -> bool:
    x0, y0, x1, y1 = box
    nearest = np.array([min(max(centre[0], x0), x1), min(max(centre[1], y0), y1)])
    return float(np.linalg.norm(nearest - centre)) < radius


def segment_hits(box, p, q) -> bool:
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    d = q - p
    for edge_p, edge_q in (
        (-d[0], p[0] - x0),
        (d[0], x1 - p[0]),
        (-d[1], p[1] - y0),
        (d[1], y1 - p[1]),
    ):
        if edge_p == 0:
            if edge_q < 0:
                return False
            continue
        t = edge_q / edge_p
        if edge_p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def boxes_touch(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def place_numbers(
    mol: Molecule, scale: float, size: tuple[float, float]
) -> list[tuple[str, np.ndarray]]:
    """Put each atom number beside its atom, clear of every atom and number.

    Positions are in points inside the structure box. A spot crossing
    fewer bonds wins, then one nearer its atom, then one pointing away
    from the other atoms.
    """
    w, h = size
    lo, hi = mol.bounds()
    centre = (lo + hi) / 2
    centres = (mol.xy - centre) * scale + np.array([w / 2, h / 2])
    radii = mol.radii * scale
    segments = [(centres[i], centres[j]) for i, j, _ in mol.bonds]
    boxes: list[tuple[float, float, float, float]] = []
    placed = []
    directions = [
        np.array([math.cos(a), math.sin(a)])
        for a in np.linspace(0, 2 * math.pi, NUMBER_DIRECTIONS, endpoint=False)
    ]
    for k in mol.numbered:
        text = f"{mol.symbols[k]}{k + 1}"
        tw = text_box(text, NOTE)[0]
        th = text_height(text, NOTE)
        away = np.zeros(2)
        for m in range(len(centres)):
            if m != k:
                diff = centres[k] - centres[m]
                away += diff / max(float(np.linalg.norm(diff)), 1e-6) ** 3
        norm = float(np.linalg.norm(away))
        away = away / norm if norm > 0 else np.array([0.0, 1.0])
        best = None
        for ring in range(NUMBER_RINGS):
            for u in directions:
                reach = (
                    radii[k] + GAP + ring * th + abs(u[0]) * tw / 2 + abs(u[1]) * th / 2
                )
                c = centres[k] + reach * u
                box = (c[0] - tw / 2, c[1] - th / 2, c[0] + tw / 2, c[1] + th / 2)
                if box[0] < 0 or box[1] < 0 or box[2] > w or box[3] > h:
                    continue
                if any(
                    circle_hits(box, centres[m], radii[m]) for m in range(len(centres))
                ):
                    continue
                if any(boxes_touch(box, other) for other in boxes):
                    continue
                crossings = sum(segment_hits(box, p, q) for p, q in segments)
                turn = math.acos(max(-1.0, min(1.0, float(u @ away)))) / math.pi
                score = (crossings, ring, turn)
                if best is None or score < best[0]:
                    best = (score, c, box)
        if best is None:
            raise ValueError(f"no room for the atom number {text}")
        boxes.append(best[2])
        placed.append((text, best[1]))
    return placed


def draw_molecule(
    fig, box: tuple[float, float, float, float], mol: Molecule, scale: float, norm
) -> None:
    x0, y0, w, h = box
    height = fig.get_size_inches()[1] * 72
    ax = fig.add_axes((x0 / WIDTH, y0 / height, w / WIDTH, h / height))
    ax.set_axis_off()
    lo, hi = mol.bounds()
    centre = (lo + hi) / 2
    ax.set_xlim(centre[0] - w / (2 * scale), centre[0] + w / (2 * scale))
    ax.set_ylim(centre[1] - h / (2 * scale), centre[1] + h / (2 * scale))
    n = len(mol.symbols)
    rank = np.argsort(np.argsort(mol.depth))
    for i, j, order in mol.bonds:
        dotted = order < WIBERG_DOT
        ax.add_line(
            Line2D(
                [mol.xy[i, 0], mol.xy[j, 0]],
                [mol.xy[i, 1], mol.xy[j, 1]],
                lw=DOTTED_PT if dotted else max(LINE, order * BOND_PT),
                ls=":" if dotted else "-",
                color=WIBERG_MAP(norm(order)),
                solid_capstyle="butt",
                zorder=2 + (min(rank[i], rank[j]) - 0.5) / n,
            )
        )
    for k, symbol in enumerate(mol.symbols):
        ax.add_patch(
            Circle(
                mol.xy[k],
                mol.radii[k],
                facecolor=ELEMENT[symbol],
                edgecolor=INK,
                linewidth=LINE,
                zorder=2 + rank[k] / n,
            )
        )
    for text, position in place_numbers(mol, scale, (w, h)):
        data = (position - np.array([w / 2, h / 2])) / scale + centre
        ax.text(
            data[0],
            data[1],
            text,
            fontsize=NOTE,
            ha="center",
            va="center",
            zorder=4,
            path_effects=[withStroke(linewidth=2 * GAP, foreground=WHITE)],
        )


def bar_block() -> tuple[float, float]:
    """Depth of the Wiberg scale block and the height of the bar's lower edge."""
    params = plt.rcParams
    bottom = (
        text_height("Wiberg bond order", TYPE)
        + params["axes.labelpad"]
        + text_height("0.5", TYPE)
        + params["xtick.major.pad"]
        + params["xtick.major.size"]
    )
    return bottom + BAR + GAP, bottom


def wiberg_bar(fig, norm) -> None:
    """Horizontal Wiberg scale at the foot of a structure figure."""
    height = fig.get_size_inches()[1] * 72
    x0 = (WIDTH - BAR_LENGTH) / 2
    bottom = bar_block()[1]
    cax = fig.add_axes((x0 / WIDTH, bottom / height, BAR_LENGTH / WIDTH, BAR / height))
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=WIBERG_MAP), cax=cax, orientation="horizontal"
    )
    bar.outline.set_linewidth(LINE)
    bar.outline.set_edgecolor(INK)
    ticks = [float(t) for t in np.arange(0, norm.vmax + 1e-9, WIBERG_TICK)]
    bar.set_ticks(ticks, labels=[plain(t) for t in ticks])
    bar.ax.tick_params(labelsize=TYPE, width=LINE, colors=INK)
    bar.set_label(
        f"Wiberg bond order (top of scale {norm.vmax:.2f})", fontsize=TYPE, color=INK
    )
    end = x0 + BAR_LENGTH + 2 * GAP
    level = (bottom + BAR / 2) / height
    sample = 3 * NOTE
    fig.add_artist(
        Line2D(
            [end / WIDTH, (end + sample) / WIDTH],
            [level, level],
            lw=DOTTED_PT,
            ls=":",
            color=WIBERG_MAP(norm(WIBERG_OMIT)),
            transform=fig.transFigure,
        )
    )
    fig.text(
        (end + sample + GAP) / WIDTH,
        level,
        f"dotted: order below {plain(WIBERG_DOT)}",
        fontsize=NOTE,
        va="center",
    )


@dataclass
class Grid:
    scales: list[list[float]]
    boxes: list[float]
    rows: list[list[Cell | None]]
    headings: list[str | None]
    columns: int

    def smallest(self) -> float:
        return min(s for row in self.scales for s in row)

    def text_heights(self, r: int) -> tuple[float, float, float]:
        cells = [c for c in self.rows[r] if c is not None]
        head = (
            sum(line_extent(heading_line(self.headings[r]), TYPE, True))
            if self.headings[r]
            else 0.0
        )
        top = (
            max(
                sum(sum(line_extent(line, TYPE, bold)) for line, bold in c.lines())
                for c in cells
            )
            + GAP
        )
        foot = max(
            (GAP + sum(text_height(t, NOTE) for t in c.footer)) if c.footer else 0.0
            for c in cells
        )
        return head, top, foot

    def height(self) -> float:
        total = bar_block()[0]
        for r in range(len(self.rows)):
            head, top, foot = self.text_heights(r)
            total += head + top + self.boxes[r] + foot + GAP
        return total


def margin_for(rows) -> tuple[float, float]:
    widest, tallest = 0.0, 0.0
    for row in rows:
        for cell in row:
            if cell is None:
                continue
            for k in cell.molecule.numbered:
                text = f"{cell.molecule.symbols[k]}{k + 1}"
                widest, tallest = (
                    max(widest, text_box(text, NOTE)[0]),
                    max(tallest, text_height(text, NOTE)),
                )
    return widest + GAP, tallest + GAP


def lay_out(
    rows: list[list[Cell | None]],
    columns: int,
    headings: list[str | None],
    shared: bool,
) -> Grid:
    """Structure scales that fit the figure in figure_depth_max_pt.

    A box is at most as tall as its column is wide. When the boxes do not
    fit, a common height cap is found by bisection to within
    layout_tolerance, between a box of margins alone and the column width.
    """
    w = WIDTH / columns
    mx, my = margin_for(rows)

    def scales_for(cap: float) -> tuple[list[list[float]], list[float]]:
        all_scales, boxes = [], []
        for row in rows:
            cells = [c for c in row if c is not None]
            fits = [
                min(
                    (w - 2 * mx) / c.molecule.span()[0],
                    (cap - 2 * my) / max(c.molecule.span()[1], 1e-6),
                )
                for c in cells
            ]
            if shared:
                fits = [min(fits)] * len(fits)
            all_scales.append(fits)
            boxes.append(
                max(c.molecule.span()[1] * s for c, s in zip(cells, fits, strict=True))
                + 2 * my
            )
        return all_scales, boxes

    grid = Grid(*scales_for(w), rows, headings, columns)
    if grid.height() <= DEPTH:
        return grid
    low, high = 2 * my, w
    best = None
    while high - low > TOLERANCE:
        cap = (low + high) / 2
        trial = Grid(*scales_for(cap), rows, headings, columns)
        if trial.height() <= DEPTH:
            low, best = cap, trial
        else:
            high = cap
    if best is None:
        raise ValueError("the structures do not fit the page depth")
    return best


def draw_grid(grid: Grid, norm, name: str) -> None:
    fig = new_figure(grid.height(), layout=None)
    w = WIDTH / grid.columns
    y = grid.height()
    for r, row in enumerate(grid.rows):
        head, top, foot = grid.text_heights(r)
        if grid.headings[r]:
            line = heading_line(grid.headings[r])
            draw_line(
                fig,
                0.0,
                y - line_extent(line, TYPE, True)[0],
                line,
                TYPE,
                bold=True,
                align="left",
            )
        y -= head
        box_top = y - top
        box_bottom = box_top - grid.boxes[r]
        k = 0
        for c, cell in enumerate(row):
            if cell is None:
                continue
            x_mid = c * w + w / 2
            pen = y
            for line, bold in cell.lines():
                above, below = line_extent(line, TYPE, bold)
                draw_line(fig, x_mid, pen - above, line, TYPE, bold=bold)
                pen -= above + below
            draw_molecule(
                fig,
                (c * w, box_bottom, w, grid.boxes[r]),
                cell.molecule,
                grid.scales[r][k],
                norm,
            )
            pen = box_bottom - GAP
            for text in cell.footer:
                _, above, below = text_box(text, NOTE)
                fig.text(
                    x_mid / WIDTH,
                    (pen - above) / grid.height(),
                    text,
                    fontsize=NOTE,
                    ha="center",
                    va="baseline",
                )
                pen -= above + below
            k += 1
        y = box_bottom - foot - GAP
    wiberg_bar(fig, norm)
    save(fig, name)


def bond_lines(rows: list[dict]) -> list[str]:
    out = []
    for row in rows:
        order = f"{float(row['wbo']):.2f}" if row["wbo"] else "n/r"
        out.append(f"{row['label']}: {float(row['distance_A']):.2f} Å / {order}")
    return out


def validation_lines(row: dict | None) -> list[str]:
    if row is None:
        return []
    return [
        f"{row['n_imaginary']} negative; {row['n_unresolved']} unresolved",
        f"max |F| = {float(row['max_force_eV_per_A']):.3f} eV/Å",
    ]


def reaction_rows(table: list[dict], spec) -> tuple[list[list[Cell]], list[str]]:
    validation = {
        (row["case"], row["state"]): row
        for row in read_tsv(RECORDS / "chemistry" / "validation.tsv")
    }
    rows, headings = [], []
    for letter, (case, states) in zip(LETTERS, spec, strict=False):
        reference = None
        row = []
        for state in states:
            pairs = [r for r in table if r["case"] == case and r["state"] == state]
            numbered = [(int(r["atom_i"]) - 1, int(r["atom_j"]) - 1) for r in pairs]
            mol, reference = molecule(case, state, reference, numbered)
            footer = validation_lines(validation.get((case, state))) + bond_lines(pairs)
            row.append(Cell(mol, ce_tokens(state), case, False, [], footer))
        rows.append(row)
        headings.append(f"{letter}) {CASES[case]['heading']}")
    return rows, headings


def gallery_cells(table_name: str, board: str) -> list[Cell]:
    table = read_csv(RECORDS / "chemistry" / table_name)
    annotated = list(dict.fromkeys(row["case"] for row in table))
    listed = [case for case, row in CASES.items() if row["board"] == board]
    if [case for case in listed if case in annotated] != annotated:
        raise ValueError(
            f"{table_name} names a case that cases.tsv does not list for {board}"
        )
    cells = []
    for case in listed:
        pairs = [r for r in table if r["case"] == case]
        numbered = [(int(r["atom_i"]) - 1, int(r["atom_j"]) - 1) for r in pairs]
        mol, _ = molecule(case, "GPRidge saddle", None, numbered)
        cells.append(
            Cell(
                mol,
                ce_tokens(CASES[case]["title"], bold=True),
                case,
                True,
                [],
                bond_lines(pairs),
            )
        )
    return cells


def gallery_grid(cells: list[Cell]) -> Grid:
    """The column count that draws the most crowded structure largest."""
    best = None
    for columns in range(PER_ROW, len(cells) + 1):
        width = WIDTH / columns - 2 * GAP
        wrapped = [
            Cell(
                c.molecule,
                c.title,
                c.case,
                c.bold,
                wrap(ce_tokens(CASES[c.case]["subtitle"]), TYPE, width),
                c.footer,
            )
            for c in cells
        ]
        if any(line_width(one_line(c.title), TYPE, True) > width for c in wrapped):
            continue
        if any(
            line_width(line, TYPE, False) > width
            for c in wrapped
            for line in c.subtitle
        ):
            continue
        if any(text_box(text, NOTE)[0] > width for c in wrapped for text in c.footer):
            continue
        rows = [wrapped[i : i + columns] for i in range(0, len(wrapped), columns)]
        rows[-1] = rows[-1] + [None] * (columns - len(rows[-1]))
        try:
            grid = lay_out(rows, columns, [None] * len(rows), shared=False)
        except ValueError:
            continue
        if best is None or grid.smallest() > best.smallest() * (1 + 1e-9):
            best = grid
    if best is None:
        raise ValueError("no column count fits the gallery")
    return best


# The method comparison record.


def accepted_ratio(profile: dict, method: str) -> list[tuple[int, float]]:
    """Comparator/GPRidge per reaction where both are accepted."""
    out = []
    gp = profile["ratios"]["gpridge"]
    other = profile["ratios"][method]
    for i, (g, c) in enumerate(zip(gp, other, strict=True)):
        if g and c and math.isfinite(g) and math.isfinite(c):
            out.append((i, c / g))
    return out


def method_line(name: str) -> Line2D:
    return Line2D(
        [],
        [],
        color=METHOD[name],
        ls=DASH[name],
        lw=2 * DATA_LINE if name == "gpridge" else DATA_LINE,
        label=NAMES[name],
    )


def method_point(name: str, size: float = MARK) -> Line2D:
    return Line2D(
        [],
        [],
        ls="none",
        marker=MARKER[name],
        ms=size,
        color=METHOD[name],
        mec=INK,
        mew=LINE,
        label=NAMES[name],
    )


def figure_savings(record: dict) -> dict:
    notes = {}
    fig = new_figure(DEPTH / 2)
    counts = [len(record["panels"][b]) for b in COMPARATORS]
    grid = fig.add_gridspec(2, 2, height_ratios=counts)
    rows, rooms = [], []
    for row, board in enumerate(COMPARATORS):
        methods = [m for m in COMPARATORS[board] if m in record["panels"][board]]
        gp_ok = record["cost_frontiers"][board]["acceptance"]["gpridge"]
        cases = record["cost_frontiers"][board]["cases"]
        for col, metric in enumerate(METRICS):
            ax = fig.add_subplot(grid[row, col])
            values, labels = [], []
            for y, method in enumerate(methods):
                panel = record["panels"][board][method]
                n = len(panel["labels"])
                gp = panel[metric]["reference_total"] / n
                other = panel[metric]["method_total"] / n
                ratio = panel[metric]["ratio"]
                if not math.isclose(ratio, other / gp, rel_tol=1e-9):
                    raise ValueError(
                        f"{board} {method} {metric}: the ratio is not the ratio of the means"
                    )
                values += [gp, other]
                labels += [ratio_text(gp), ratio_text(other)]
                ax.plot([gp, other], [y, y], color=INK, lw=LINE, zorder=1)
                ax.plot(
                    [gp],
                    [y],
                    ls="none",
                    marker=MARKER["gpridge"],
                    ms=MARK,
                    color=METHOD["gpridge"],
                    mec=INK,
                    mew=LINE,
                    zorder=3,
                )
                ax.plot(
                    [other],
                    [y],
                    ls="none",
                    marker=MARKER[method],
                    ms=MARK,
                    color=METHOD[method],
                    mec=INK,
                    mew=LINE,
                    zorder=3,
                )
                ax.annotate(
                    ratio_text(gp),
                    (gp, y),
                    xytext=(0, -(MARK / 2 + GAP)),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=NOTE,
                )
                ax.annotate(
                    ratio_text(other),
                    (other, y),
                    xytext=(0, MARK / 2 + GAP),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=NOTE,
                )
                column_text(
                    ax,
                    y,
                    f"{ratio_text(ratio)}×",
                    size=TYPE,
                    fontweight="bold",
                    color=FAVOUR if ratio > 1 else AGAINST,
                )
                key = "Calls" if metric == "search_calls" else "Time"
                notes[f"Savings{board.title()}{method.title()}{key}"] = ratio
                notes[f"Savings{board.title()}{method.title()}Reactions"] = n
            log_axis(ax, "x", values)
            lanes(
                ax,
                [
                    f"{NAMES[m]}  {record['panels'][board][m]['accepted']}/{record['panels'][board][m]['total']}"
                    for m in methods
                ],
            )
            unit = (
                "Mean search force calls"
                if metric == "search_calls"
                else "Mean search time (s), n = 1 per reaction"
            )
            ax.set_xlabel(unit)
            ax.set_title(
                f"{LETTERS[2 * row + col]}) {BOARDS[board]}, GPRidge {gp_ok}/{cases}"
            )
            half = max(text_box(t, NOTE)[0] for t in labels) / 2 + GAP
            rooms.append((ax, min(values), max(values), half))
        rows.append((ax, len(methods) * DUMBBELL_LANE))
    legend(
        fig,
        [
            method_point("gpridge"),
            *[
                method_point(m)
                for b in COMPARATORS
                for m in COMPARATORS[b]
                if m in record["panels"][b]
            ],
        ],
    )
    settle(fig, rows)
    for ax, lo, hi, half in rooms:
        make_room(ax, "x", lo, hi, half, half)
    settle(fig, rows)
    save(fig, "method_savings.pdf")
    return notes


def figure_paired(record: dict) -> dict:
    summary = {}
    fig = new_figure(DEPTH / 2)
    counts = [len(COMPARATORS[b]) for b in COMPARATORS]
    grid = fig.add_gridspec(2, 2, height_ratios=counts)
    everything = []
    for board in COMPARATORS:
        for metric in METRICS:
            if metric in UNCOMPARED.get(board, ()):
                continue
            profile = record["performance_profiles"][board][metric]
            for method in COMPARATORS[board]:
                everything += [r for _, r in accepted_ratio(profile, method)]
    lo, hi = series_floor(min(everything)), series_ceil(max(everything))
    rows, named = [], []
    panel = 0
    bottom = {
        col: max(
            row
            for row, board in enumerate(COMPARATORS)
            if metric not in UNCOMPARED.get(board, ())
        )
        for col, metric in enumerate(METRICS)
    }
    for row, board in enumerate(COMPARATORS):
        accepted = record["cost_frontiers"][board]["acceptance"]
        cases = record["cost_frontiers"][board]["cases"]
        methods = COMPARATORS[board]
        for col, metric in enumerate(METRICS):
            if metric in UNCOMPARED.get(board, ()):
                continue
            ax = fig.add_subplot(grid[row, col])
            rule = ax.axvline(1.0, color=INK, lw=LINE, zorder=1)
            profile = record["performance_profiles"][board][metric]
            lowest = []
            for y, method in enumerate(methods):
                pairs = accepted_ratio(profile, method)
                ratios = np.array([r for _, r in pairs])
                offsets = strip_offsets(ratios.size)
                ax.scatter(
                    ratios,
                    y + offsets,
                    s=STRIP_MARK**2,
                    marker=MARKER[method],
                    color=METHOD[method],
                    linewidths=0,
                    zorder=3,
                )
                med = float(np.median(ratios))
                wins = int((ratios > 1).sum())
                ax.plot(
                    [med, med],
                    [y - MEDIAN_HALF, y + MEDIAN_HALF],
                    color=INK,
                    lw=2 * DATA_LINE,
                    zorder=4,
                )
                column_text(ax, y, f"{ratio_text(med)}×  {wins}/{ratios.size}")
                k = int(np.argmin(ratios))
                if ratios[k] < LABEL_BELOW:
                    name = case_title(profile["labels"][pairs[k][0]])
                    lowest.append((float(ratios[k]), float(y + offsets[k]), name))
                key = "Calls" if metric == "search_calls" else "Time"
                summary[f"Paired{board.title()}{method.title()}{key}"] = med
            log_axis(ax, "x", [lo, hi], lo=lo, hi=hi)
            lanes(ax, [f"{NAMES[m]} ({accepted[m]}/{cases})" for m in methods])
            what = "force calls" if metric == "search_calls" else "search time"
            ax.set_title(f"{LETTERS[panel]}) {BOARDS[board]}, {what}")
            panel += 1
            if row == bottom[col]:
                unit = (
                    "force calls" if metric == "search_calls" else "search time, n = 1"
                )
                ax.set_xlabel(f"Comparator / GPRidge {unit}")
            named.append((ax, lowest, rule))
        rows.append((ax, len(methods) * STRIP_LANE))
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                ls="none",
                marker="|",
                ms=MARK,
                mew=2 * DATA_LINE,
                color=INK,
                label="median ratio; right of the panel: the median and the reactions with a ratio above 1",
            ),
            Line2D(
                [],
                [],
                color=INK,
                lw=LINE,
                label="ratio 1",
            ),
        ],
        NOTE,
    )
    settle(fig, rows)
    for ax, lowest, _rule in named:
        for x, _y, name in lowest:
            make_room(
                ax, "x", x, hi, text_box(name, label_size(name))[0] / 2 + GAP, 0.0
            )
    floor = min(ax.get_xlim()[0] for ax, _lowest, _rule in named)
    for ax, _lowest, _rule in named:
        set_series(ax, "x", floor, hi)
    settle(fig, rows)
    for ax, lowest, rule in named:
        for x, y, name in lowest:
            label_points(
                ax,
                [(x, y, name)],
                size=label_size(name),
                reach=STRIP_MARK / 2,
                cross=(rule,),
            )
    save(fig, "paired_ratios.pdf")
    return summary


def figure_profiles(record: dict) -> None:
    fig = new_figure(DEPTH / 2)
    axes = fig.subplots(2, 2)
    shown = []
    panel = 0
    for row, board in enumerate(COMPARATORS):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            if metric in UNCOMPARED.get(board, ()):
                ax.remove()
                continue
            profile = record["performance_profiles"][board][metric]
            n = len(profile["labels"])
            top = 1.0
            for method in ("gpridge", *COMPARATORS[board]):
                values = np.sort(
                    [
                        v
                        for v in profile["ratios"][method]
                        if v is not None and math.isfinite(v)
                    ]
                )
                if not values.size:
                    continue
                top = max(top, float(values.max()))
                ax.step(
                    np.concatenate([[1.0], values]),
                    np.concatenate([[0.0], np.arange(1, values.size + 1) / n]),
                    where="post",
                    color=METHOD[method],
                    ls=DASH[method],
                    lw=2 * DATA_LINE if method == "gpridge" else DATA_LINE,
                    zorder=3 if method == "gpridge" else 2,
                )
                if method not in shown:
                    shown.append(method)
            log_axis(ax, "x", [top], lo=1.0)
            for line in ax.get_lines():
                xs, ys = line.get_xdata(), line.get_ydata()
                line.set_data(
                    np.concatenate([xs, [ax.get_xlim()[1]]]),
                    np.concatenate([ys, [ys[-1]]]),
                )
            ax.set_ylim(0, 1)
            what = METRICS[metric] if metric == "search_calls" else "search time, n = 1"
            ax.set_title(f"{LETTERS[panel]}) {BOARDS[board]}, {what}")
            panel += 1
            ax.set_xlabel("Cost / least accepted cost on the reaction")
            ax.set_ylabel("Fraction of all reactions")
    legend(fig, [method_line(m) for m in shown])
    settle(fig, [(axes[0, 0], aspect), (axes[1, 0], aspect)])
    save(fig, "performance_profiles.pdf")


def load_rows(record: dict) -> list[dict]:
    """Comparator rows, with GPRidge columns repeated from the comparison files."""
    rows = []
    reference = {}
    for path in sorted((RECORDS / "comparisons").rglob("cells.csv")):
        for raw in read_csv(path):
            key = (raw["set"], raw["label"])
            ref = {
                "accepted": raw["gp_accepted"] == "True",
                "calls": float(raw["gp_search_calls"]),
                "wall": float(raw["gp_search_wall_s"]),
            }
            if key in reference and reference[key] != ref:
                raise ValueError(f"GPRidge reference disagrees for {key}")
            reference[key] = ref
            calls = raw.get("search_calls_with_initialization") or raw["search_calls"]
            rows.append(
                {
                    "set": raw["set"],
                    "method": raw["method"],
                    "label": raw["label"],
                    "accepted": raw["accepted"] == "True",
                    "calls": float(calls),
                    "wall": float(raw["search_wall_s"]),
                    "gp_accepted": ref["accepted"],
                    "gp_calls": ref["calls"],
                    "gp_wall": ref["wall"],
                }
            )
    for board, panels in record["panels"].items():
        for method, panel in panels.items():
            chosen = [
                r
                for r in rows
                if r["set"] == board
                and r["method"] == method
                and r["label"] in set(panel["labels"])
            ]
            for metric, column in (
                ("search_calls", "calls"),
                ("search_wall_s", "wall"),
            ):
                total = sum(r[column] for r in chosen)
                if not math.isclose(total, panel[metric]["method_total"], rel_tol=1e-9):
                    raise ValueError(
                        f"{board} {method} {metric}: the cells do not sum to the record"
                    )
                total = sum(r[f"gp_{column}"] for r in chosen)
                if not math.isclose(
                    total, panel[metric]["reference_total"], rel_tol=1e-9
                ):
                    raise ValueError(
                        f"{board} {method} {metric}: the GPRidge cells do not sum to the record"
                    )
    return rows


def acceptance_values(group: list[dict], method: str, column: str) -> list[float]:
    if method == "gpridge":
        seen, values = set(), []
        for row in group:
            if row["label"] in seen or not row["gp_accepted"]:
                continue
            seen.add(row["label"])
            values.append(row[f"gp_{column}"])
        return values
    return [row[column] for row in group if row["method"] == method and row["accepted"]]


def figure_acceptance(rows: list[dict], record: dict) -> None:
    for board in COMPARATORS:
        group = [row for row in rows if row["set"] == board]
        n = len({row["label"] for row in group})
        if n != record["cost_frontiers"][board]["cases"]:
            raise ValueError(f"{board}: the cells hold {n} reactions")
        methods = ("gpridge", *COMPARATORS[board])
        fig = new_figure(DEPTH / 2)
        axes = fig.subplots(1, 2)
        for ax, (column, label), letter in zip(
            axes,
            (
                ("wall", "Search time (s), n = 1 per reaction"),
                ("calls", "Search force calls"),
            ),
            LETTERS,
            strict=False,
        ):
            curves, everything = [], []
            for method in methods:
                values = np.sort(acceptance_values(group, method, column))
                if len(values) != record["cost_frontiers"][board]["acceptance"][method]:
                    raise ValueError(
                        f"{board} {method}: the accepted count differs from the record"
                    )
                curves.append((method, values))
                everything += list(values)
            low, high = log_axis(ax, "x", everything)
            for method, values in curves:
                ax.step(
                    np.concatenate([[low], values, [high]]),
                    np.concatenate(
                        [[0.0], np.arange(1, values.size + 1) / n, [values.size / n]]
                    ),
                    where="post",
                    color=METHOD[method],
                    ls=DASH[method],
                    lw=2 * DATA_LINE if method == "gpridge" else DATA_LINE,
                    zorder=3 if method == "gpridge" else 2,
                )
            ax.set_ylim(0, 1)
            ax.set_xlabel(label)
            ax.set_ylabel(f"Fraction of all {n} reactions accepted")
            what = "search time" if column == "wall" else "search force calls"
            ax.set_title(f"{letter}) {BOARDS[board]}, {what}")
        legend(fig, [method_line(m) for m in methods])
        settle(fig, [(axes[0], aspect)])
        save(fig, f"method_acceptance_{board}.pdf")


def label_points(
    ax,
    points: list[tuple[float, float, str]],
    *,
    size: float = NOTE,
    bold: bool = False,
    reach: float = MARK / 2,
    cross: tuple = (),
) -> None:
    """Name each point beside it, clear of every marker, line, note and the axes edge.

    Spots are tried ring by ring outward from the point, each ring
    counterclockwise from straight up; the first free spot wins. A label
    may cross the lines in ``cross``; a white halo as wide as the clearance
    then breaks such a line behind the label.
    """
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72 / fig.dpi
    frame = ax.get_window_extent()
    bounds = np.array([frame.x0, frame.y0, frame.x1, frame.y1]) * to_pt
    marks = drawn_marks(ax)
    strokes = drawn_segments(ax, skip=cross)
    halo = [withStroke(linewidth=GAP, foreground=WHITE)] if cross else []
    taken = [
        shape.bounds()
        for _t, where, shape in drawn_texts(fig)
        if where in ("note", "figure", "label", "tick", "title")
    ]
    angles = np.pi / 2 + np.linspace(0, 2 * np.pi, LABEL_DIRECTIONS, endpoint=False)
    directions = [np.array([math.cos(a), math.sin(a)]) for a in angles]
    for x, y, text in points:
        centre = np.array(ax.transData.transform((x, y))) * to_pt
        tw, above, below = text_box(text, size, bold)
        th = above + below
        chosen = None
        for ring in range(LABEL_RINGS):
            for u in directions:
                far = (
                    reach
                    + GAP
                    + ring * th / 2
                    + abs(u[0]) * tw / 2
                    + abs(u[1]) * th / 2
                )
                c = centre + far * u
                box = (c[0] - tw / 2, c[1] - th / 2, c[0] + tw / 2, c[1] + th / 2)
                if (
                    box[0] < bounds[0]
                    or box[1] < bounds[1]
                    or box[2] > bounds[2]
                    or box[3] > bounds[3]
                ):
                    continue
                if any(boxes_touch(box, other) for other in taken):
                    continue
                if any(mark.near(box, GAP / 2) for mark in marks):
                    continue
                if any(
                    segment_hits(grown(box, (GAP + width) / 2), p, q)
                    for p, q, width in strokes
                ):
                    continue
                chosen = (c, box)
                break
            if chosen:
                break
        if chosen is None:
            raise ValueError(f"no room for the label {text}")
        taken.append(chosen[1])
        offset = chosen[0] - centre
        ax.annotate(
            text,
            (x, y),
            xytext=(offset[0], offset[1]),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=size,
            fontweight="bold" if bold else "normal",
            path_effects=halo,
        )


def figure_frontiers(record: dict) -> None:
    fig = new_figure(DEPTH / 2)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    shown = []
    tops, rooms = [], []
    joined = False
    for col, board in enumerate(COMPARATORS):
        frontier = record["cost_frontiers"][board]
        ax = fig.add_subplot(grid[0, col])
        points = sorted(
            frontier["points"], key=lambda p: palette.METHOD_ORDER.index(p["method"])
        )
        xs = [p["mean_search_calls"] for p in points]
        ys = [p["mean_search_wall_s"] for p in points]
        log_axis(ax, "x", xs)
        log_axis(ax, "y", ys)
        front = sorted(
            (p for p in points if p["nondominated"]),
            key=lambda p: p["mean_search_calls"],
        )
        if len(front) > 1:
            ax.plot(
                [p["mean_search_calls"] for p in front],
                [p["mean_search_wall_s"] for p in front],
                ls="--",
                color=INK,
                lw=LINE,
                zorder=1,
            )
            joined = True
        drawn = []
        for p in points:
            (line,) = ax.plot(
                [p["mean_search_calls"]],
                [p["mean_search_wall_s"]],
                ls="none",
                marker=MARKER[p["method"]],
                ms=MARK,
                color=METHOD[p["method"]],
                mec=INK,
                mew=DATA_LINE if p["nondominated"] else LINE,
                zorder=3,
            )
            drawn.append(line)
            if p["method"] not in shown:
                shown.append(p["method"])
        common = len(frontier["common_accepted_labels"])
        ax.set_title(
            f"{LETTERS[col]}) {BOARDS[board]}, the {common} reactions all accept"
        )
        ax.set_xlabel("Mean search force calls")
        ax.set_ylabel("Mean search time (s), n = 1")
        widest = max(text_box(NAMES[p["method"]], NOTE)[0] for p in points)
        tall = text_height("Ag", NOTE)
        rooms.append(
            (ax, xs, ys, points, drawn, MARK / 2 + GAP + widest, MARK / 2 + GAP + tall)
        )
        tops.append(ax)
    bottoms = []
    for col, board in enumerate(COMPARATORS):
        frontier = record["cost_frontiers"][board]
        ax = fig.add_subplot(grid[1, col])
        methods = [
            m for m in ("gpridge", *COMPARATORS[board]) if m in frontier["acceptance"]
        ]
        cases = frontier["cases"]
        for y, method in enumerate(methods):
            count = frontier["acceptance"][method]
            ax.barh(
                y,
                count,
                height=BAR / PITCH,
                color=METHOD[method],
                edgecolor=INK,
                linewidth=LINE,
            )
            ax.annotate(
                f"{count}/{cases}",
                (count, y),
                xytext=(GAP, 0),
                textcoords="offset points",
                va="center",
                fontsize=NOTE,
            )
            if method not in shown:
                shown.append(method)
        lanes(ax, [NAMES[m] for m in methods])
        ax.set_xlim(0, cases)
        ax.set_xlabel("Accepted saddles in the full panel")
        ax.set_title(f"{LETTERS[2 + col]}) {BOARDS[board]}, all {cases} reactions")
        bottoms.append((ax, cases, GAP + text_box(f"{cases}/{cases}", NOTE)[0]))
    handles = [method_point(m) for m in shown]
    marking = (
        "nondominated: heavier outline, joined by a dashed line"
        if joined
        else "nondominated: heavier outline"
    )
    handles.append(
        Line2D(
            [],
            [],
            ls="--" if joined else "none",
            color=INK,
            lw=LINE,
            marker="o",
            ms=MARK,
            mfc=WHITE,
            mec=INK,
            mew=DATA_LINE,
            label=marking,
        )
    )
    legend(fig, handles, NOTE)
    rows = [
        (tops[0], aspect),
        (
            bottoms[0][0],
            max(len(record["cost_frontiers"][b]["acceptance"]) for b in COMPARATORS)
            * PITCH,
        ),
    ]
    settle(fig, rows)
    for ax, xs, ys, _points, _drawn, wide, tall in rooms:
        make_room(ax, "x", min(xs), max(xs), wide, wide)
        make_room(ax, "y", min(ys), max(ys), tall, tall)
    for ax, cases, room in bottoms:
        make_room(ax, "x", 0, cases, 0, room)
        ax.set_xlim(0, ax.get_xlim()[1])
    settle(fig, rows)
    for ax, _xs, _ys, points, drawn, _w, _t in rooms:
        uncover(ax, drawn)
        label_points(
            ax,
            [
                (p["mean_search_calls"], p["mean_search_wall_s"], NAMES[p["method"]])
                for p in points
            ],
        )
    save(fig, "method_cost_frontiers.pdf")


def uncover(ax, lines) -> None:
    """Draw a marker that a later one covers at ring_marker_pt, so its edge shows around the other."""
    scale = 72 / ax.figure.dpi
    centres = [
        np.array(ax.transData.transform((line.get_xdata()[0], line.get_ydata()[0])))
        * scale
        for line in lines
    ]
    for i, line in enumerate(lines):
        if any(
            np.linalg.norm(centres[i] - centres[j]) < MARK
            for j in range(i + 1, len(lines))
        ):
            line.set_markersize(RING)


def ratio_ticks(limit: float) -> list[int]:
    top = math.floor(limit)
    for step in (1, 2, 4):
        ticks = [t for t in range(-top, top + 1) if t % step == 0]
        labels = [f"1/{2**-t}" if t < 0 else f"{2**t}" for t in ticks]
        spacing = BAR_LENGTH * step / (2 * limit)
        if all(
            spacing >= (text_box(a, TYPE)[0] + text_box(b, TYPE)[0]) / 2 + GAP
            for a, b in zip(labels, labels[1:], strict=False)
        ):
            return ticks
    raise ValueError("no tick step fits the ratio colourbar")


def figure_costs(record: dict) -> float:
    grids = {}
    finite = []
    for board, methods in COMPARATORS.items():
        for metric in METRICS:
            profile = record["performance_profiles"][board][metric]
            values = np.full((len(profile["labels"]), len(methods)), np.nan)
            for j, method in enumerate(methods):
                for i, ratio in accepted_ratio(profile, method):
                    values[i, j] = math.log2(ratio)
            grids[(board, metric)] = (profile["labels"], values)
            finite += list(np.abs(values[np.isfinite(values)]))
    limit = max(finite)
    norm = Normalize(-limit, limit)
    ticks = ratio_ticks(limit)
    lowest = math.inf
    for board, methods in COMPARATORS.items():
        labels = grids[(board, "search_calls")][0]
        fig = new_figure(DEPTH / 2)
        grid = fig.add_gridspec(2, 2, height_ratios=[len(labels), 1])
        heat = []
        for col, metric in enumerate(METRICS):
            ax = fig.add_subplot(grid[0, col])
            _, values = grids[(board, metric)]
            ax.imshow(
                values,
                cmap=RATIO_MAP,
                norm=norm,
                aspect="auto",
                interpolation="nearest",
            )
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    v = values[i, j]
                    if not np.isfinite(v):
                        ax.text(j, i, "×", ha="center", va="center", fontsize=NOTE)
                        continue
                    lowest = min(
                        lowest, palette.contrast(INK, to_hex(RATIO_MAP(norm(v))))
                    )
                    ax.text(
                        j, i, ratio_text(2**v), ha="center", va="center", fontsize=NOTE
                    )
            ax.set_yticks(
                range(len(labels)),
                [case_title(label) for label in labels] if col == 0 else [],
            )
            ax.set_xticks(range(len(methods)), [NAMES[m] for m in methods])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            what = METRICS[metric] if metric == "search_calls" else "search time, n = 1"
            ax.set_title(f"{LETTERS[col]}) {BOARDS[board]}, {what}")
            heat.append(ax)
        holder = fig.add_subplot(grid[1, :])
        holder.set_axis_off()
        cax = holder.inset_axes(
            (0.5 - BAR_LENGTH / WIDTH / 2, 0.0, BAR_LENGTH / WIDTH, 1.0)
        )
        bar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=RATIO_MAP), cax=cax, orientation="horizontal"
        )
        bar.set_ticks(
            ticks, labels=[f"1/{2**-t}" if t < 0 else f"{2**t}" for t in ticks]
        )
        bar.outline.set_linewidth(LINE)
        bar.ax.tick_params(labelsize=TYPE, width=LINE)
        bar.set_label(
            f"Comparator / GPRidge; the scale ends at {ratio_text(2**limit)}; × the pair does not both accept",
            fontsize=NOTE,
        )
        rows = [
            (
                heat[0],
                len(labels) * category_pitch([case_title(label) for label in labels]),
            ),
            (holder, BAR),
        ]
        settle(fig, rows)
        names = [NAMES[m] for m in methods]
        angle, before = 0.0, math.inf
        # A turn is a whole number of degrees from 0 to 90, so a change of at
        # most half a degree is no change.
        for _ in range(correction_passes(90.0, 0.5)):
            turn = max(label_angle(ax, names) for ax in heat)
            if turn == angle:
                break
            before = halved(abs(turn - angle), before, "the method name angle")
            angle = turn
            for ax in heat:
                for tick in ax.get_xticklabels():
                    tick.set(
                        rotation=angle,
                        ha="right" if angle else "center",
                        rotation_mode="anchor",
                    )
            settle(fig, rows)
        else:
            raise ValueError("the method name angle does not settle")
        save(fig, f"reaction_costs_{board}.pdf")
    if lowest < value("contrast_text"):
        raise ValueError(f"a heat-map value has contrast {lowest:.2f}")
    return limit


# Campaign, CatLearn, dimer, scaling and timing figures.


def campaign_rows() -> dict[str, list[dict]]:
    rows = read_csv(RECORDS / "campaign_cases.csv")
    repeats = {
        (r["panel"], r["label"]): r
        for r in read_csv(RECORDS / "campaign_repetitions.csv")
    }
    boards: dict[str, list[dict]] = {}
    for row in rows:
        board = "baker" if row["board"].startswith("Baker") else "birkholz"
        rep = repeats[(board, row["case"])]
        n = int(rep["repetitions"])
        lo, hi, mean = (
            float(rep["min_wall_s"]),
            float(rep["max_wall_s"]),
            float(rep["mean_wall_s"]),
        )
        if n != 3:
            raise ValueError(
                "the middle repetition is recovered only for three repetitions"
            )
        sample = [lo, 3 * mean - lo - hi, hi]
        if not math.isclose(
            float(np.std(sample, ddof=1)),
            float(rep["sample_sd_wall_s"]),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"{row['case']}: the recovered repetitions miss the recorded deviation"
            )
        if not math.isclose(mean, float(row["pipeline_wall_s"]), rel_tol=1e-12):
            raise ValueError(f"{row['case']}: campaign and repetition means differ")
        boards.setdefault(board, []).append({**row, "n": n, "times": sample})
    return boards


def figure_campaign() -> dict:
    boards = campaign_rows()
    longest = max(len(v) for v in boards.values())
    pitch = category_pitch(
        [case_title(r["case"]) for rows in boards.values() for r in rows]
    )
    fig = new_figure(DEPTH)
    axes = fig.subplots(1, 2)
    rooms = []
    for ax, (board, rows), letter in zip(axes, boards.items(), LETTERS, strict=False):
        y = np.arange(len(rows))
        search = np.array([float(r["search_calls"]) for r in rows])
        checks = np.array([float(r["validation_calls"]) for r in rows])
        ax.barh(
            y,
            search,
            height=BAR / pitch,
            color=METHOD["gpridge"],
            edgecolor=METHOD["gpridge"],
            linewidth=LINE,
        )
        ax.barh(
            y,
            checks,
            left=search,
            height=BAR / pitch,
            color=WHITE,
            edgecolor=METHOD["gpridge"],
            hatch=VALIDATION_HATCH,
            linewidth=LINE,
        )
        labels = [f"{int(a)} + {int(b)}" for a, b in zip(search, checks, strict=True)]
        for k, text in enumerate(labels):
            ax.annotate(
                text,
                (search[k] + checks[k], k),
                xytext=(GAP, 0),
                textcoords="offset points",
                va="center",
                fontsize=NOTE,
            )
        lanes(ax, [case_title(r["case"]) for r in rows])
        ax.set_ylim(longest - 0.5, -0.5)
        ax.set_xlim(0, float((search + checks).max()))
        ax.set_xlabel("Potential evaluations")
        certified = sum(r["certified"] == "true" for r in rows)
        ax.set_title(
            f"{letter}) {BOARDS[board]}, {certified}/{len(rows)} first-order saddles"
        )
        rooms.append(
            (
                ax,
                float((search + checks).max()),
                GAP + max(text_box(t, NOTE)[0] for t in labels),
            )
        )
    legend(
        fig,
        [
            Patch(
                facecolor=METHOD["gpridge"], edgecolor=METHOD["gpridge"], label="search"
            ),
            Patch(
                facecolor=WHITE,
                edgecolor=METHOD["gpridge"],
                hatch=VALIDATION_HATCH,
                label="independent validation",
            ),
        ],
    )
    settle(fig, [(axes[0], longest * pitch)])
    for ax, top, room in rooms:
        make_room(ax, "x", 0.0, top, 0.0, room)
        ax.set_xlim(0, ax.get_xlim()[1])
    settle(fig, [(axes[0], longest * pitch)])
    save(fig, "campaign-calls.pdf")

    fig = new_figure(DEPTH)
    axes = fig.subplots(1, 2)
    n_values = {r["n"] for rows in boards.values() for r in rows}
    if len(n_values) != 1:
        raise ValueError("the campaign cases differ in repetitions")
    n = n_values.pop()
    spans = []
    for ax, (board, rows), letter in zip(axes, boards.items(), LETTERS, strict=False):
        y = np.arange(len(rows))
        med = np.array([np.median(r["times"]) for r in rows])
        lo = np.array([min(r["times"]) for r in rows])
        hi = np.array([max(r["times"]) for r in rows])
        spans.append((ax, float(lo.min()), float(hi.max())))
        ax.hlines(y, lo, hi, color=INK, lw=DATA_LINE, zorder=2)
        ax.plot(
            med,
            y,
            ls="none",
            marker=MARKER["gpridge"],
            ms=MARK,
            color=METHOD["gpridge"],
            mec=INK,
            mew=LINE,
            zorder=3,
        )
        for k in range(len(rows)):
            column_text(ax, k, f"{med[k]:.2f} ({lo[k]:.2f} to {hi[k]:.2f})")
        log_axis(ax, "x", list(lo) + list(hi))
        lanes(ax, [case_title(r["case"]) for r in rows])
        ax.set_ylim(longest - 0.5, -0.5)
        ax.set_xlabel(f"Pipeline time (s), median and range of n = {n}")
        certified = sum(r["certified"] == "true" for r in rows)
        ax.set_title(
            f"{letter}) {BOARDS[board]}, {certified}/{len(rows)} first-order saddles"
        )
    settle(fig, [(axes[0], longest * pitch)])
    for ax, low, high in spans:
        make_room(ax, "x", low, high, MARK / 2 + GAP, MARK / 2 + GAP)
    settle(fig, [(axes[0], longest * pitch)])
    save(fig, "campaign-wall.pdf")
    return {"CampaignRepetitions": n}


def figure_catlearn() -> dict:
    rows = read_csv(RECORDS / "catlearn" / "history.csv")
    summary = {r["label"]: r for r in read_csv(RECORDS / "catlearn" / "summary.csv")}
    failed = [label for label, r in summary.items() if r["accepted"] != "True"]
    n_rows = math.ceil(len(failed) / PER_ROW)
    fig = new_figure(DEPTH)
    axes = fig.subplots(n_rows, PER_ROW, squeeze=False)
    tops = []
    walls = set()
    for index, (ax, label, letter) in enumerate(
        zip(axes.ravel(), failed, LETTERS, strict=False)
    ):
        group = [row for row in rows if row["label"] == label and int(row["step"]) > 0]
        x = np.array([int(row["observations"]) for row in group])
        force = np.array(
            [
                float(row["sample_fmax_eV_A"]) / float(row["force_target_eV_A"])
                for row in group
            ]
        )
        spread = np.array(
            [
                float(row["max_uncertainty_eV"]) / float(row["uncertainty_target_eV"])
                for row in group
            ]
        )
        keep_f, keep_u = force > 0, spread > 0
        ax.plot(
            x[keep_f], force[keep_f], color=METHOD["catlearn"], ls="-", lw=DATA_LINE
        )
        ax.plot(
            x[keep_u],
            spread[keep_u],
            color=METHOD["catlearn"],
            ls=DASH["cineb"],
            lw=DATA_LINE,
        )
        ax.axhline(1.0, color=INK, ls=":", lw=LINE)
        tops += list(force[keep_f]) + list(spread[keep_u])
        info = summary[label]
        walls.add(float(info["search_wall_s"]))
        ax.set_title(
            f"{letter}) {case_title(label)}\n"
            f"CatLearn {info['observations']} calls, {float(info['search_wall_s']):.0f} s\n"
            f"GPRidge {info['gp_search_calls']} calls, {float(info['gp_search_wall_s']):.1f} s",
            fontweight="normal",
            linespacing=LEAD,
        )
        ax.set_xlabel("Energy and force observations")
        if index % PER_ROW == 0:
            ax.set_ylabel("Value / stopping threshold")
    for ax in axes.ravel()[: len(failed)]:
        log_axis(ax, "y", tops)
    for ax in axes.ravel()[len(failed) :]:
        ax.set_axis_off()
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                color=METHOD["catlearn"],
                lw=DATA_LINE,
                label="CatLearn force at the selected point / force target",
            ),
            Line2D(
                [],
                [],
                color=METHOD["catlearn"],
                ls=DASH["cineb"],
                lw=DATA_LINE,
                label="CatLearn path energy uncertainty / its target",
            ),
            Line2D(
                [],
                [],
                color=INK,
                ls=":",
                lw=LINE,
                label="stopping threshold; times are single runs, n = 1",
            ),
        ],
        NOTE,
    )
    settle(fig, [(axes[r, 0], aspect) for r in range(n_rows)])
    save(fig, "catlearn_failures.pdf")
    if len(walls) != 1:
        raise ValueError("the CatLearn failures stop at different times")
    stop = walls.pop()
    if stop != int(stop):
        raise ValueError("the CatLearn stop is not a whole number of seconds")
    return {"CatlearnFailures": len(failed), "CatlearnStop": int(stop)}


def figure_dimer() -> dict:
    with h5py.File(RECORDS / "dimer_force_traces.h5") as handle:
        tolerance = float(handle.attrs["conv_tol"])
        table = handle["table"]
        calls = np.asarray(table["oracle_calls"], dtype=float)
        force = np.asarray(table["max_fatom"], dtype=float)
        raw = table["method"][:]
    names = [item.decode() if isinstance(item, bytes) else str(item) for item in raw]
    cases = sorted(set(names))
    n_rows = math.ceil(len(cases) / PER_ROW)
    fig = new_figure(DEPTH)
    axes = fig.subplots(n_rows, PER_ROW, squeeze=False)
    for index, (ax, name, letter) in enumerate(
        zip(axes.ravel(), cases, LETTERS, strict=False)
    ):
        mask = np.array([item == name for item in names])
        order = np.argsort(calls[mask], kind="stable")
        ax.plot(
            calls[mask][order],
            force[mask][order],
            color=METHOD["gpridge"],
            lw=DATA_LINE,
            marker=MARKER["gpridge"],
            ms=STRIP_MARK,
            mec=INK,
            mew=LINE,
        )
        ax.axhline(tolerance, color=INK, ls="--", lw=LINE)
        log_axis(ax, "y", list(force) + [tolerance])
        ax.set_title(f"{letter}) {name}, {int(mask.sum())} measured forces")
        ax.set_xlabel("Cumulative search evaluations, band seeding included")
        if index % PER_ROW == 0:
            ax.set_ylabel("Max atomic force (eV/Å)")
    for ax in axes.ravel()[len(cases) :]:
        ax.set_axis_off()
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                color=METHOD["gpridge"],
                lw=DATA_LINE,
                marker=MARKER["gpridge"],
                ms=STRIP_MARK,
                mec=INK,
                mew=LINE,
                label="GPRidge dimer, measured force",
            ),
            Line2D(
                [],
                [],
                color=INK,
                ls="--",
                lw=LINE,
                label=f"force threshold {tolerance:.4f} eV/Å",
            ),
        ],
    )
    settle(fig, [(axes[r, 0], aspect) for r in range(n_rows)])
    save(fig, "dimer_force_convergence.pdf")
    return {"DimerCases": len(cases)}


def figure_scaling() -> dict:
    strong = read_csv(RECORDS / "fit-scaling" / "strong.csv")
    weak = read_csv(RECORDS / "fit-scaling" / "weak.csv")
    reps = {int(r["repetitions"]) for r in strong + weak}
    if len(reps) != 1:
        raise ValueError("the fits differ in repetitions")
    n = reps.pop()
    fig = new_figure(DEPTH / 2)
    axes = fig.subplots(1, 2)
    ax = axes[0]
    cores = np.array([float(r["cores"]) for r in strong])
    med = np.array([float(r["median_seconds"]) for r in strong])
    lo = np.array([float(r["min_seconds"]) for r in strong])
    hi = np.array([float(r["max_seconds"]) for r in strong])
    threads = np.array([int(r["threads"]) for r in strong])
    base = med[cores == 1][0]
    ideal = np.array([1.0, cores.max()])
    ax.plot(ideal, base / ideal, color=INK, ls="--", lw=LINE)
    shapes = {1: "o", 2: "s"}
    for t, marker in shapes.items():
        sel = np.where(threads == t)[0]
        sel = sel[np.argsort(cores[sel])]
        ax.errorbar(
            cores[sel],
            med[sel],
            yerr=[med[sel] - lo[sel], hi[sel] - med[sel]],
            color=METHOD["gpridge"],
            ecolor=INK,
            elinewidth=LINE,
            lw=DATA_LINE,
            marker=marker,
            ms=MARK,
            mec=INK,
            mew=LINE,
        )
    count_axis(ax, "x", cores)
    spread = list(base / ideal) + list(hi) + list(lo)
    log_axis(ax, "y", spread)
    ax.set_xlabel("CPU cores, P")
    ax.set_ylabel(f"Full fit elapsed time (s), n = {n}")
    ax.set_title(
        f"a) Strong scaling, {strong[0]['matrix_rows']} rows, {strong[0]['objective_count']} evaluations"
    )
    ax = axes[1]
    ranks = np.array([float(r["ranks"]) for r in weak])
    count = np.array([float(r["objective_count"]) for r in weak])
    per = np.array([float(r["median_seconds"]) for r in weak]) / count
    plo = np.array([float(r["min_seconds"]) for r in weak]) / count
    phi = np.array([float(r["max_seconds"]) for r in weak]) / count
    ax.axhline(per[0], color=INK, ls=":", lw=LINE)
    ax.errorbar(
        ranks,
        per,
        yerr=[per - plo, phi - per],
        color=METHOD["gpridge"],
        ecolor=INK,
        elinewidth=LINE,
        lw=DATA_LINE,
        marker="o",
        ms=MARK,
        mec=INK,
        mew=LINE,
    )
    count_axis(ax, "x", ranks)
    ax.set_xticks(
        list(ranks), [f"{int(r['ranks'])}\n{r['matrix_rows']} rows" for r in weak]
    )
    ax.set_ylim(0, None)
    ax.set_xlabel("MPI ranks, P, one thread per rank")
    ax.set_ylabel(f"Time per objective evaluation (s), n = {n}")
    ax.set_title("b) Weak scaling, constant N³/P")
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                color=METHOD["gpridge"],
                lw=DATA_LINE,
                marker="o",
                ms=MARK,
                mec=INK,
                mew=LINE,
                label="GPRidge fit, 1 thread per rank",
            ),
            Line2D(
                [],
                [],
                color=METHOD["gpridge"],
                lw=DATA_LINE,
                marker="s",
                ms=MARK,
                mec=INK,
                mew=LINE,
                label="2 threads per rank",
            ),
            Line2D([], [], color=INK, ls="--", lw=LINE, label="ideal T(1)/P"),
            Line2D(
                [], [], color=INK, ls=":", lw=LINE, label="constant dense work per rank"
            ),
            Line2D(
                [],
                [],
                color=INK,
                lw=LINE,
                label=f"median, bars span the range of n = {n}",
            ),
        ],
        NOTE,
    )
    settle(fig, [(axes[0], aspect)])
    mark = MARK / 2 + GAP
    make_room(axes[0], "x", float(cores.min()), float(cores.max()), mark, mark)
    make_room(axes[0], "y", min(spread), max(spread), mark, mark)
    half = max(
        mark, max(text_box(f"{r['matrix_rows']} rows", TYPE)[0] for r in weak) / 2
    )
    make_room(axes[1], "x", float(ranks.min()), float(ranks.max()), half, half)
    settle(fig, [(axes[0], aspect)])
    ax.set_ylim(0, ax.get_ylim()[1])
    save(fig, "retained-strong-weak-0.5.0.pdf")
    work = {(r["matrix_rows"], r["objective_count"]) for r in strong}
    if len(work) != 1:
        raise ValueError("the strong fits differ in work")
    size, objectives = work.pop()
    return {
        "FitRepetitions": n,
        "FitRows": int(size),
        "FitObjectives": int(objectives),
        "FitCoresMax": int(cores.max()),
        "FitNodesMax": max(int(r["nodes"]) for r in strong),
    }


def figure_pop() -> dict:
    rows = read_csv(RECORDS / "fit-scaling" / "pop.csv")
    cores = np.array([float(r["cores"]) for r in rows])
    speed = np.array([float(r["strong_speedup"]) for r in rows])
    threads = np.array([int(r["threads"]) for r in rows])
    layouts = [f"{r['ranks']}×{r['threads']}" for r in rows]
    reps = {int(r["repetitions"]) for r in rows}
    if len(reps) != 1:
        raise ValueError("the layouts differ in repetitions")
    n = reps.pop()
    talp = [r for r in rows if r["parallel_eff"]]
    fig = new_figure(DEPTH / 2)
    axes = fig.subplots(1, 2)
    shapes = {1: "o", 2: "s"}
    ax = axes[0]
    ax.plot([1, cores.max()], [1, cores.max()], color=INK, ls="--", lw=LINE)
    for t, marker in shapes.items():
        sel = np.where(threads == t)[0]
        sel = sel[np.argsort(cores[sel])]
        ax.plot(
            cores[sel],
            speed[sel],
            color=METHOD["gpridge"],
            lw=DATA_LINE,
            marker=marker,
            ms=MARK,
            mec=INK,
            mew=LINE,
        )
    count_axis(ax, "x", cores)
    log_axis(ax, "y", list(speed) + [cores.max()])
    ax.set_xlabel("Cores (ranks × threads)")
    ax.set_ylabel(f"Fixed-work speedup, median of n = {n}")
    ax.set_title("a) Grignard hyperparameter fit")
    ax = axes[1]
    efficiency = speed / cores
    for t, marker in shapes.items():
        sel = np.where(threads == t)[0]
        sel = sel[np.argsort(cores[sel])]
        ax.plot(
            cores[sel],
            efficiency[sel],
            color=METHOD["gpridge"],
            lw=DATA_LINE,
            marker=marker,
            ms=MARK,
            mec=INK,
            mew=LINE,
        )
    factors = (
        ("parallel_eff", "<", "parallel efficiency"),
        ("load_balance", ">", "load balance"),
        ("comm_eff", "p", "communication efficiency"),
    )
    for key, marker, _label in factors:
        ax.plot(
            [float(r["cores"]) for r in talp],
            [float(r[key]) for r in talp],
            ls="none",
            marker=marker,
            ms=MARK,
            mfc=WHITE,
            mec=INK,
            mew=DATA_LINE,
            zorder=4,
        )
    ax.axhline(POP_THRESHOLD, color=INK, ls=":", lw=LINE)
    count_axis(ax, "x", cores)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cores (ranks × threads)")
    ax.set_ylabel("Efficiency")
    ax.set_title(f"b) Efficiency, all {len(rows)} layouts")
    handles = [
        Line2D(
            [],
            [],
            color=METHOD["gpridge"],
            lw=DATA_LINE,
            marker="o",
            ms=MARK,
            mec=INK,
            mew=LINE,
            label="GPRidge fit, 1 thread per rank",
        ),
        Line2D(
            [],
            [],
            color=METHOD["gpridge"],
            lw=DATA_LINE,
            marker="s",
            ms=MARK,
            mec=INK,
            mew=LINE,
            label="2 threads per rank",
        ),
        *[
            Line2D(
                [],
                [],
                ls="none",
                marker=m,
                ms=MARK,
                mfc=WHITE,
                mec=INK,
                mew=DATA_LINE,
                label=f"TALP {lab}, n = 1",
            )
            for _k, m, lab in factors
        ],
        Line2D([], [], color=INK, ls="--", lw=LINE, label="ideal speedup"),
        Line2D(
            [],
            [],
            color=INK,
            ls=":",
            lw=LINE,
            label=f"POP threshold {plain(POP_THRESHOLD)}",
        ),
    ]
    legend(fig, handles, NOTE)
    settle(fig, [(axes[0], aspect)])
    room = MARK / 2 + GAP + text_height("Ag", NOTE)
    make_room(axes[0], "y", 1.0, float(cores.max()), room, room)
    make_room(axes[1], "y", 0.0, 1.0, room, room)
    for ax in axes:
        make_room(
            ax,
            "x",
            float(cores.min()),
            float(cores.max()),
            MARK / 2 + GAP,
            MARK / 2 + GAP,
        )
    settle(fig, [(axes[0], aspect)])
    label_points(
        axes[0], [(c, s, lab) for c, s, lab in zip(cores, speed, layouts, strict=True)]
    )
    label_points(
        axes[1],
        [(c, e, lab) for c, e, lab in zip(cores, efficiency, layouts, strict=True)],
    )
    save(fig, "pop_efficiency-pop.pdf")
    work = {(r["observations"], r["matrix_rows"], r["objective_count"]) for r in rows}
    if len(work) != 1:
        raise ValueError("the layouts differ in work")
    observations, size, objectives = work.pop()
    return {
        "PopLayouts": len(rows),
        "PopCoreCounts": len(set(cores)),
        "PopTalpLayouts": len(talp),
        "PopRepetitions": n,
        "PopObservations": int(observations),
        "PopRows": int(size),
        "PopObjectives": int(objectives),
        "PopCoresMax": int(cores.max()),
        "PopNodesMax": max(int(r["nodes"]) for r in rows),
    }


# The manuscript caption's names for the components.csv timers, in its order.
COMPONENTS = {
    "oracle": "potential evaluations",
    "model updates": "model updates",
    "surrogate relaxation": "surrogate relaxation",
    "validation": "independent validation",
    "start-up": "process start-up",
    "dimer certificate retries": "repeated Cartesian stencils",
    "GP mode extraction": "GP mode extraction",
    "dimer remainder": "remaining dimer interval",
}


def figure_components() -> dict:
    rows = read_csv(RECORDS / "components.csv")
    cells = ("grignard", "oxirane")
    layout = ("4", "2", "1")
    names = []
    seconds = {cell: {} for cell in cells}
    for row in rows:
        if (
            row["cell"] in cells
            and (row["ranks"], row["threads"], row["repetition"]) == layout
        ):
            seconds[row["cell"]][row["component"]] = float(row["seconds"])
            if row["component"] != "total" and row["component"] not in names:
                names.append(row["component"])
    names.append("unattributed")
    for cell in cells:
        seconds[cell]["unattributed"] = seconds[cell]["total"] - sum(
            seconds[cell][k] for k in names[:-1]
        )
        if seconds[cell]["unattributed"] < 0:
            raise ValueError(f"{cell}: the components exceed the total")
    fig = new_figure(DEPTH / 2)
    axes = fig.subplots(1, 2, sharey=True)
    faces = {"grignard": METHOD["gpridge"], "oxirane": WHITE}
    shapes = {"grignard": "o", "oxirane": "s"}
    titles = {
        "grignard": case_title("11_grignard"),
        "oxirane": case_title("16_oxirane"),
    }
    half = (MARK + GAP) / 2 / DUMBBELL_LANE
    offset = {"grignard": -half, "oxirane": half}
    y = np.arange(len(names))
    texts = []
    for cell in cells:
        times = np.array([seconds[cell][k] for k in names])
        bound = 1 / (1 - times / seconds[cell]["total"])
        for ax, values, fmt in (
            (axes[0], times, "{:.3g}"),
            (axes[1], bound, "{:.2f}×"),
        ):
            ax.plot(
                values,
                y + offset[cell],
                ls="none",
                marker=shapes[cell],
                ms=MARK,
                mfc=faces[cell],
                mec=METHOD["gpridge"],
                mew=DATA_LINE,
            )
            for k in range(len(names)):
                text = fmt.format(values[k])
                texts.append((ax, text))
                ax.annotate(
                    text,
                    (values[k], y[k] + offset[cell]),
                    xytext=(MARK / 2 + GAP, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=NOTE,
                )
    every = [seconds[c][k] for c in cells for k in names]
    log_axis(axes[0], "x", every)
    lanes(axes[0], [COMPONENTS[k] for k in names[:-1]] + names[-1:])
    axes[0].set_xlabel("Elapsed time in the timer (s), n = 1")
    axes[0].set_title(f"a) Timers of one run, {layout[0]} ranks × {layout[1]} threads")
    axes[1].axvline(1.0, color=INK, lw=LINE)
    bounds = [
        1 / (1 - seconds[c][k] / seconds[c]["total"]) for c in cells for k in names
    ]
    axes[1].set_xlim(1.0, max(bounds))
    axes[1].tick_params(axis="y", length=0)
    axes[1].spines["left"].set_visible(False)
    axes[1].set_xlabel("Bound 1/(1 − f) on the whole-run speedup")
    axes[1].set_title("b) Speedup if the timer took no time")
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                ls="none",
                marker=shapes[c],
                ms=MARK,
                mfc=faces[c],
                mec=METHOD["gpridge"],
                mew=DATA_LINE,
                label=f"{titles[c]}, repetition {layout[2]}, total {seconds[c]['total']:.0f} s",
            )
            for c in cells
        ],
    )
    target = len(names) * DUMBBELL_LANE
    settle(fig, [(axes[0], target)])
    for ax, lo, hi in ((axes[0], min(every), max(every)), (axes[1], 1.0, max(bounds))):
        room = (
            MARK / 2 + 2 * GAP + max(text_box(t, NOTE)[0] for a, t in texts if a is ax)
        )
        make_room(ax, "x", lo, hi, MARK / 2 + GAP, room)
    settle(fig, [(axes[0], target)])
    save(fig, "component_breakdown-4x2-components.pdf")
    return {
        "ComponentRanks": int(layout[0]),
        "ComponentThreads": int(layout[1]),
        "ComponentRepetition": int(layout[2]),
        "ComponentTimers": len(names) - 1,
    }


# The HCN band.


def band_data() -> dict:
    with h5py.File(RECORDS / "band" / "hcn" / "band.h5") as handle:
        keys = sorted(handle["converged"].keys(), key=int)
        energy = np.array([float(handle["converged"][k]["energy"][0]) for k in keys])
        positions = np.array([handle["converged"][k]["positions"][:] for k in keys])
        climbing = int(handle["summary/max_energy_image"][0])
        barrier = float(handle["summary/barrier_eV"][0])
        n_rows = int(handle["training/n_rows"][0])
        dof = int(handle["training/dof"][0])
        train_pos = handle["training/positions"][:].reshape(-1, dof)[:n_rows]
        train_energy = handle["training/energies"][:n_rows]
    frames = read_frames(RECORDS / "band" / "hcn" / "band.con")
    if len(frames) != len(energy):
        raise ValueError("band.con and band.h5 hold different numbers of images")
    for frame, flat in zip(frames, positions, strict=True):
        if np.abs(frame["positions"].ravel() - flat).max() > 1e-6:
            raise ValueError("band.con and band.h5 hold different images")
    saddle = read_frames(RECORDS / "band" / "hcn" / "saddle.con")[0][
        "positions"
    ].ravel()
    step = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    coordinate = np.concatenate([[0.0], np.cumsum(step)])
    distance = np.linalg.norm(train_pos[:, None, :] - positions[None], axis=2)
    nearest = distance.argmin(axis=0)
    hit = distance.min(axis=0) < MATCH_TOLERANCE
    foot, gap = project_on_path(train_pos, positions, coordinate)
    n_atoms = positions.shape[1] // 3

    def rmsd(x, ref):
        return np.linalg.norm(x - ref, axis=-1) / np.sqrt(n_atoms)

    ref_a, ref_b = positions[0], positions[-1]
    basis = compute_projection_basis(rmsd(positions, ref_a), rmsd(positions, ref_b))
    path_sd = project_to_sd(rmsd(positions, ref_a), rmsd(positions, ref_b), basis)
    obs_sd = project_to_sd(rmsd(train_pos, ref_a), rmsd(train_pos, ref_b), basis)
    saddle_sd = project_to_sd(
        rmsd(saddle[None], ref_a), rmsd(saddle[None], ref_b), basis
    )
    return {
        "energy": energy - energy[0],
        "coordinate": coordinate,
        "true": np.where(hit, train_energy[nearest] - energy[0], np.nan),
        "climbing": climbing,
        "barrier": barrier,
        "observed": train_energy - energy[0],
        "foot": foot,
        "gap": gap,
        "path_sd": (np.asarray(path_sd[0]), np.asarray(path_sd[1])),
        "obs_sd": (np.asarray(obs_sd[0]), np.asarray(obs_sd[1])),
        "saddle_sd": (float(saddle_sd[0][0]), float(saddle_sd[1][0])),
    }


def figure_band() -> dict:
    band = band_data()
    energy, x = band["energy"], band["coordinate"]
    if not math.isclose(float(energy.max()), band["barrier"], rel_tol=1e-6):
        raise ValueError("the band summary barrier is not the highest image")
    ci = band["climbing"]
    if int(np.argmax(energy)) != ci:
        raise ValueError("the climbing image is not the highest image")
    near = band["gap"] <= BAND_DISTANCE
    far = int((~near).sum())
    fig = new_figure(DEPTH / 2)
    ax = fig.subplots()
    ax.plot(
        x,
        energy,
        color=METHOD["gpridge"],
        lw=DATA_LINE,
        marker=MARKER["gpridge"],
        ms=STRIP_MARK,
        mec=INK,
        mew=LINE,
        zorder=3,
    )
    known = np.isfinite(band["true"])
    ax.plot(
        x[known],
        band["true"][known],
        ls="none",
        marker="s",
        ms=MARK,
        mfc="none",
        mec=INK,
        mew=DATA_LINE,
        zorder=4,
    )
    ax.plot(
        [x[ci]],
        [energy[ci]],
        ls="none",
        marker="o",
        ms=RING,
        mfc="none",
        mec=INK,
        mew=DATA_LINE,
        zorder=4,
    )
    ax.plot(
        band["foot"][near],
        band["observed"][near],
        ls="none",
        marker="D",
        ms=STRIP_MARK,
        color=INK,
        zorder=2,
    )
    values = np.concatenate([energy, band["true"][known], band["observed"][near]])
    ax.set_xlim(x[0], x[-1])
    ax.set_xlabel("Path coordinate (Å)")
    ax.set_ylabel("Energy relative to reactant (eV)")
    ax.set_title("HCN, final GPRidge band")
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                color=METHOD["gpridge"],
                lw=DATA_LINE,
                marker=MARKER["gpridge"],
                ms=STRIP_MARK,
                mec=INK,
                mew=LINE,
                label="surrogate mean at the images",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="s",
                ms=MARK,
                mfc="none",
                mec=INK,
                mew=DATA_LINE,
                label="true energy at an image",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                ms=RING,
                mfc="none",
                mec=INK,
                mew=DATA_LINE,
                label="climbing image",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="D",
                ms=STRIP_MARK,
                color=INK,
                label=f"potential evaluations within {plain(BAND_DISTANCE)} Å of the path ({int(near.sum())}; {far} farther omitted)",
            ),
        ],
        NOTE,
    )
    settle(fig, [(ax, aspect)])
    room = RING / 2 + GAP + text_height("SP", TYPE, True)
    make_room(ax, "y", float(values.min()), float(values.max()), MARK / 2 + GAP, room)
    margin = RING / 2 + GAP
    make_room(ax, "x", float(x[0]), float(x[-1]), margin, margin)
    settle(fig, [(ax, aspect)])
    ends = [(x[0], energy[0], "R"), (x[ci], energy[ci], "SP"), (x[-1], energy[-1], "P")]
    label_points(ax, ends, size=TYPE, bold=True, reach=RING / 2)
    save(fig, "band-profile.pdf")

    s_p, d_p = band["path_sd"]
    s_o, d_o = band["obs_sd"]
    s_s, d_s = band["saddle_sd"]
    s_all = np.concatenate([s_p, s_o, [s_s]])
    d_all = np.concatenate([d_p, d_o, [d_s]])
    every = np.concatenate([energy, band["observed"]])
    norm = Normalize(float(min(0.0, every.min())), float(every.max()))
    fig = new_figure(DEPTH / 2)
    ax = fig.subplots()
    ax.plot(s_p, d_p, color=INK, lw=LINE, zorder=2)
    ax.scatter(
        s_p,
        d_p,
        c=energy,
        cmap=ENERGY_MAP,
        norm=norm,
        s=MARK**2,
        marker=MARKER["gpridge"],
        edgecolors=METHOD["gpridge"],
        linewidths=DATA_LINE,
        zorder=3,
    )
    ax.scatter(
        s_o,
        d_o,
        c=band["observed"],
        cmap=ENERGY_MAP,
        norm=norm,
        s=STRIP_MARK**2,
        marker="D",
        edgecolors=INK,
        linewidths=LINE,
        zorder=4,
    )
    ax.plot(
        [s_p[ci]],
        [d_p[ci]],
        ls="none",
        marker="o",
        ms=RING,
        mfc="none",
        mec=INK,
        mew=DATA_LINE,
        zorder=5,
    )
    ax.plot(
        [s_s],
        [d_s],
        ls="none",
        marker="*",
        ms=RING,
        mfc=WHITE,
        mec=INK,
        mew=DATA_LINE,
        zorder=6,
    )
    ax.set_xlabel("Reaction progress s (Å)")
    ax.set_ylabel("Orthogonal deviation d (Å)")
    ax.set_title("HCN, final GPRidge band in the reaction valley")
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=ENERGY_MAP),
        ax=ax,
        location="right",
        aspect=BAR_LENGTH / BAR,
    )
    bar.outline.set_linewidth(LINE)
    bar.ax.tick_params(width=LINE)
    bar.set_label("Energy relative to reactant (eV)")
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                color=INK,
                lw=LINE,
                marker=MARKER["gpridge"],
                ms=MARK,
                mfc=WHITE,
                mec=METHOD["gpridge"],
                mew=DATA_LINE,
                label="final GPRidge band (fill: surrogate mean)",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="D",
                ms=STRIP_MARK,
                mfc=WHITE,
                mec=INK,
                mew=LINE,
                label=f"all {len(s_o)} potential evaluations (fill: true energy)",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                ms=RING,
                mfc="none",
                mec=INK,
                mew=DATA_LINE,
                label="climbing image",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="*",
                ms=RING,
                mfc=WHITE,
                mec=INK,
                mew=DATA_LINE,
                label="certified saddle",
            ),
        ],
        NOTE,
    )
    ax.set_xlim(float(s_all.min()), float(s_all.max()))
    ax.set_ylim(float(d_all.min()), float(d_all.max()))

    def equal(width: float) -> float:
        xlo, xhi = ax.get_xlim()
        ylo, yhi = ax.get_ylim()
        return width * (yhi - ylo) / (xhi - xlo)

    settle(fig, [(ax, equal)])
    side = RING / 2 + GAP + text_height("SP", TYPE, True)
    before = math.inf
    for _ in range(correction_passes(DEPTH, TOLERANCE)):
        old = np.array([*ax.get_xlim(), *ax.get_ylim()])
        make_room(ax, "x", float(s_all.min()), float(s_all.max()), side, side)
        make_room(ax, "y", float(d_all.min()), float(d_all.max()), side, side)
        settle(fig, [(ax, equal)])
        new = np.array([*ax.get_xlim(), *ax.get_ylim()])
        scale = np.repeat(
            [
                axis_length(ax, "x") / (new[1] - new[0]),
                axis_length(ax, "y") / (new[3] - new[2]),
            ],
            2,
        )
        moved = float(np.max(np.abs(new - old) * scale))
        if moved <= TOLERANCE:
            break
        before = halved(moved, before, "the band landscape limits")
    else:
        raise ValueError("the band landscape limits do not settle")
    ends = [(s_p[0], d_p[0], "R"), (s_s, d_s, "SP"), (s_p[-1], d_p[-1], "P")]
    label_points(ax, ends, size=TYPE, bold=True, reach=RING / 2)
    save(fig, "band-landscape.pdf")
    span = (float(np.ptp(s_all)), float(np.ptp(d_all)))
    return {
        "barrier_eV": float(energy.max()),
        "near": int(near.sum()),
        "far": far,
        "span": span,
    }


# Pt(111) campaign.


def pt_rerun() -> dict:
    raw = read_csv(RECORDS / "periodic" / "rerun" / "pt_rerun_raw.csv")
    deposit = {
        (r["set"], r["method"], r["start"]): r
        for r in read_csv(RECORDS / "periodic" / "pt_cells.csv")
    }
    passes = sorted({int(r["pass"]) for r in raw})
    warm = sorted({int(r["pass"]) for r in raw if r["warmup"] == "1"})
    if len(warm) != WARMUP_PASSES or len(passes) - len(warm) != TIMED_PASSES:
        raise ValueError("the rerun passes differ from CONSTANTS.tsv")
    groups = defaultdict(list)
    for r in raw:
        converged = r["converged"] == "yes"
        if (r["returncode"] == "0") != converged:
            raise ValueError(
                f"rerun {r['sequence']}: the exit status and the convergence disagree"
            )
        if converged != (
            deposit[(r["set"], r["method"], r["start"])]["success"] == "1"
        ):
            raise ValueError(
                f"rerun {r['sequence']}: the convergence differs from the deposit"
            )
        if r["warmup"] == "0":
            groups[(r["set"], r["method"], r["start"])].append(r)
    out = {}
    for key, items in groups.items():
        if len(items) != TIMED_PASSES:
            raise ValueError(f"{key}: {len(items)} timed passes")
        if (
            len({r["calls"] for r in items}) != 1
            or len({r["converged"] for r in items}) != 1
        ):
            raise ValueError(f"{key}: calls or convergence differ between passes")
        med, q1, q3 = median_iqr([float(r["elapsed_s"]) for r in items])
        out[key] = {
            "median": med,
            "q1": q1,
            "q3": q3,
            "calls": int(items[0]["calls"]),
            "deposit_calls": int(items[0]["deposit_calls"]),
            "converged": items[0]["converged"] == "yes",
        }
    return out


PT_SETS = (("heptamer", "Pt heptamer"), ("island", "Pt island"))
PT_METHODS = (("ci_neb", "cineb", "CI-NEB"), ("gp_local", "gpridge", "GPRidge band"))


def figure_pt_calls() -> dict:
    rows = read_csv(RECORDS / "periodic" / "pt_cells.csv")
    lanes_spec = [
        (case, method, key, label, title)
        for case, title in PT_SETS
        for method, key, label in PT_METHODS
    ]
    fig = new_figure(DEPTH / 2)
    ax = fig.subplots()
    medians = {}
    everything = [float(r["calls"]) for r in rows]
    notes = {}
    unconverged = []
    for y, (case, method, key, label, _title) in enumerate(lanes_spec):
        selected = [
            row for row in rows if row["set"] == case and row["method"] == method
        ]
        ok = np.array(
            [float(row["calls"]) for row in selected if row["success"] == "1"]
        )
        bad = [row for row in selected if row["success"] != "1"]
        ax.scatter(
            ok,
            y + strip_offsets(ok.size),
            s=STRIP_MARK**2,
            marker=MARKER[key],
            color=METHOD[key],
            linewidths=0,
            zorder=3,
        )
        for row in bad:
            ax.plot(
                [float(row["calls"])],
                [y],
                ls="none",
                marker="x",
                ms=MARK,
                color=METHOD[key],
                mew=DATA_LINE,
                zorder=4,
            )
            unconverged.append(
                (float(row["calls"]), y, f"not converged, {row['calls']} evaluations")
            )
        median = float(np.median(ok))
        medians[(case, method)] = (median, y)
        ax.plot(
            [median, median],
            [y - MEDIAN_HALF, y + MEDIAN_HALF],
            color=INK,
            lw=2 * DATA_LINE,
            zorder=5,
        )
        column_text(ax, y, f"median {median:g}, {ok.size}/{len(selected)} converged")
        notes[f"Pt{case.title()}{key.title()}Median"] = median
    for case, _title in PT_SETS:
        (gp, y_gp), (ci, y_ci) = medians[(case, "gp_local")], medians[(case, "ci_neb")]
        y = (y_gp + y_ci) / 2
        ax.annotate(
            "",
            xy=(gp, y),
            xytext=(ci, y),
            arrowprops={
                "arrowstyle": "->",
                "color": INK,
                "lw": LINE,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.annotate(
            f"{ci / gp:.0f}× fewer at the median",
            (ci, y),
            xytext=(GAP, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=NOTE,
        )
        notes[f"Pt{case.title()}Fewer"] = round(ci / gp)
    log_axis(ax, "x", everything)
    lanes(ax, [f"{title}, {label}" for _c, _m, _k, label, title in lanes_spec])
    ax.set_xlabel("Energy and force evaluations per start, endpoints included")
    settle(fig, [(ax, len(lanes_spec) * STRIP_LANE)])
    right = (
        max(
            [MARK / 2]
            + [
                text_box(text, NOTE)[0] / 2
                for x, _y, text in unconverged
                if x == max(everything)
            ]
        )
        + GAP
    )
    make_room(ax, "x", min(everything), max(everything), MARK / 2 + GAP, right)
    settle(fig, [(ax, len(lanes_spec) * STRIP_LANE)])
    label_points(ax, unconverged)
    save(fig, "pt_calls.pdf")
    return notes


def figure_pt_cells(rerun: dict) -> dict:
    rows = read_csv(RECORDS / "periodic" / "pt_cells.csv")
    fig = new_figure(DEPTH)
    axes = fig.subplots(2, 2)
    matched = defaultdict(int)
    counted = defaultdict(int)
    drift = defaultdict(int)
    widths = []
    spans = []
    for row, (case, title) in enumerate(PT_SETS):
        series = {
            method: {
                r["start"]: r
                for r in rows
                if r["set"] == case and r["method"] == method
            }
            for method, _k, _l in PT_METHODS
        }
        starts = sorted(
            series["gp_local"],
            key=lambda name: (float(series["ci_neb"][name]["calls"]), name),
        )
        for col in (0, 1):
            ax = axes[row, col]
            values = []
            for method, key, _label in PT_METHODS:
                ok_x, ok_y, bad_x, bad_y = [], [], [], []
                spread, moved = [], []
                for index, name in enumerate(starts):
                    record = series[method][name]
                    if col == 0:
                        v = float(record["calls"])
                    else:
                        timing = rerun[(case, method, name)]
                        if timing["deposit_calls"] != int(record["calls"]):
                            raise ValueError(
                                f"{case} {name}: the rerun cites another deposit count"
                            )
                        v = timing["median"]
                        spread.append((index, timing["q1"], timing["q3"]))
                        widths.append((timing["q3"] - timing["q1"]) / v)
                        counted[method] += 1
                        if timing["calls"] == timing["deposit_calls"]:
                            matched[method] += 1
                        else:
                            moved.append((index, v))
                            drift[method] = max(
                                drift[method],
                                abs(timing["calls"] - timing["deposit_calls"]),
                            )
                    values.append(v)
                    (ok_x if record["success"] == "1" else bad_x).append(index)
                    (ok_y if record["success"] == "1" else bad_y).append(v)
                if spread:
                    ax.vlines(
                        [i for i, _a, _b in spread],
                        [a for _i, a, _b in spread],
                        [b for _i, _a, b in spread],
                        color=INK,
                        lw=LINE,
                        zorder=2,
                    )
                    values += [v for _i, a, b in spread for v in (a, b)]
                ax.plot(
                    ok_x,
                    ok_y,
                    ls="none",
                    marker=MARKER[key],
                    ms=STRIP_MARK,
                    color=METHOD[key],
                    mec=INK,
                    mew=LINE,
                    zorder=3,
                )
                if bad_x:
                    ax.plot(
                        bad_x,
                        bad_y,
                        ls="none",
                        marker="x",
                        ms=MARK,
                        color=METHOD[key],
                        mew=DATA_LINE,
                        zorder=4,
                    )
                if moved:
                    ax.plot(
                        [i for i, _v in moved],
                        [v for _i, v in moved],
                        ls="none",
                        marker="o",
                        ms=RING,
                        mfc="none",
                        mec=INK,
                        mew=LINE,
                        zorder=4,
                    )
            log_axis(ax, "y", values)
            spans.append((ax, min(values), max(values), len(starts) - 1))
            ax.set_xticks([])
            ax.set_xlim(-1, len(starts))
            ax.set_xlabel("Start, ordered by CI-NEB evaluations")
            if col == 0:
                ax.set_ylabel("Energy and force evaluations")
                ax.set_title(f"{LETTERS[2 * row]}) {title}, {len(starts)} starts")
            else:
                ax.set_ylabel("Elapsed search time (s)")
                ax.set_title(
                    f"{LETTERS[2 * row + 1]}) {title}, median and IQR of n = {TIMED_PASSES}"
                )
    legend(
        fig,
        [
            Line2D(
                [],
                [],
                ls="none",
                marker=MARKER["gpridge"],
                ms=MARK,
                color=METHOD["gpridge"],
                mec=INK,
                mew=LINE,
                label="GPRidge band",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker=MARKER["cineb"],
                ms=MARK,
                color=METHOD["cineb"],
                mec=INK,
                mew=LINE,
                label="CI-NEB",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="x",
                ms=MARK,
                color=INK,
                mew=DATA_LINE,
                label="not converged",
            ),
            Line2D(
                [],
                [],
                color=INK,
                lw=LINE,
                label=f"interquartile range of the {TIMED_PASSES} timed reruns",
            ),
            Line2D(
                [],
                [],
                ls="none",
                marker="o",
                ms=RING,
                mfc="none",
                mec=INK,
                mew=LINE,
                label="rerun count differs from the deposit",
            ),
        ],
        NOTE,
    )
    settle(fig, [(axes[0, 0], aspect), (axes[1, 0], aspect)])
    for ax, low, high, last in spans:
        make_room(ax, "y", low, high, RING / 2 + GAP, RING / 2 + GAP)
        make_room(ax, "x", 0, last, RING / 2 + GAP, RING / 2 + GAP)
    settle(fig, [(axes[0, 0], aspect), (axes[1, 0], aspect)])
    save(fig, "pt_cells.pdf")
    notes = {
        "PtTimedPasses": TIMED_PASSES,
        "PtWarmupPasses": WARMUP_PASSES,
        "PtRerunStarts": counted["gp_local"],
        "PtRerunSearches": counted["gp_local"] + counted["ci_neb"],
        "PtRerunRuns": (counted["gp_local"] + counted["ci_neb"])
        * (TIMED_PASSES + WARMUP_PASSES),
        "PtRerunSpreadMax": max(widths),
    }
    for method, key, _label in PT_METHODS:
        notes[f"PtRerunSameCalls{key.title()}"] = matched[method]
        notes[f"PtRerunCallDrift{key.title()}"] = drift[method]
    return notes


def figure_pt_structures() -> dict:
    root = RECORDS / "periodic" / "inputs"
    notes = {}
    tilt = math.radians(TILT_DEG)
    panels = []
    for case, _title in PT_SETS:
        reactant = read_frames(root / case / "reactant.con")[0]
        product = read_frames(root / case / "product.con")[0]
        band = read_frames(RECORDS / "periodic" / case / "band.con")
        climbing = int(
            (RECORDS / "periodic" / case / "climbing_image.txt").read_text().strip()
        )
        saddle = band[climbing]
        if not np.allclose(reactant["angles"], 90.0):
            raise ValueError(f"{case}: the wrap assumes an orthogonal cell")
        mobile = reactant["fixed"] == 0
        step = (
            np.linalg.norm(product["positions"] - reactant["positions"], axis=1)
            > STEP_ANGSTROM
        )
        moving = np.where(step)[0]
        rmsd = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (saddle["positions"][mobile] - reactant["positions"][mobile])
                        ** 2,
                        axis=1,
                    )
                )
            )
        )
        notes[case] = {
            "rmsd_angstrom": rmsd,
            "free": int(mobile.sum()),
            "moving": int(step.sum()),
            "fixed": int((~mobile).sum()),
        }
        cell = reactant["cell"][:2]
        shift = (
            cell / 2
            - (
                reactant["positions"][moving, :2] + product["positions"][moving, :2]
            ).mean(0)
            / 2
        )
        views = []
        for frame in (reactant, saddle, product):
            xyz = frame["positions"].copy()
            xyz[:, :2] = (xyz[:, :2] + shift) % cell
            y = xyz[:, 1] * math.cos(tilt) - xyz[:, 2] * math.sin(tilt)
            depth = xyz[:, 1] * math.sin(tilt) + xyz[:, 2] * math.cos(tilt)
            views.append((np.column_stack([xyz[:, 0], y]), depth))
        panels.append((case, views, mobile, step))
    radius = RADIUS_SCALE * COVALENT_RADII["Pt"]
    lo = (
        np.min(
            [v[0].min(axis=0) for _c, views, _m, _s in panels for v in views], axis=0
        )
        - radius
    )
    hi = (
        np.max(
            [v[0].max(axis=0) for _c, views, _m, _s in panels for v in views], axis=0
        )
        + radius
    )
    w = WIDTH / 3
    headers = ("Reactant", "Climbing image", "Product")
    titles = [
        f"{LETTERS[r]}) {dict(PT_SETS)[case]}: {int(step.sum())} atoms move more than {plain(STEP_ANGSTROM)} Å"
        for r, (case, _views, _mobile, step) in enumerate(panels)
    ]
    head = max(text_height(h, TYPE) for h in headers)
    fixed = {v["fixed"] for v in notes.values()}
    fig = new_figure(DEPTH, layout=None)
    fig.legend(
        handles=[
            Patch(
                facecolor=ELEMENT["Pt"],
                edgecolor="none",
                label=f"Pt, fixed ({'/'.join(str(f) for f in sorted(fixed))} atoms)",
            ),
            Patch(
                facecolor=ELEMENT["Pt"], edgecolor=INK, linewidth=LINE, label="Pt, free"
            ),
            Patch(
                facecolor=ELEMENT["Pt"],
                edgecolor=INK,
                linewidth=DATA_LINE,
                hatch=STEP_HATCH,
                label=f"Pt, moves more than {plain(STEP_ANGSTROM)} Å",
            ),
        ],
        loc="lower center",
        ncol=3,
        fontsize=TYPE,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.canvas.draw()
    block = fig.legends[0].get_window_extent().y1 * 72 / fig.dpi + GAP
    lines = sum(GAP + text_height(t, TYPE, True) for t in titles)
    room = (DEPTH - head - lines - block) / len(panels)
    scale = min((w - 2 * GAP) / (hi[0] - lo[0]), (room - 2 * GAP) / (hi[1] - lo[1]))
    box_h = (hi[1] - lo[1]) * scale + 2 * GAP
    height = head + lines + len(panels) * box_h + block
    fig.set_size_inches(WIDTH / 72, height / 72)
    for c, label in enumerate(headers):
        fig.text(
            (c * w + w / 2) / WIDTH,
            (height - text_box(label, TYPE)[1]) / height,
            label,
            fontsize=TYPE,
            ha="center",
            va="baseline",
        )
    y = height - head
    for (case, views, mobile, step), title in zip(panels, titles, strict=True):
        _, above, below = text_box(title, TYPE, True)
        y -= GAP + above
        fig.text(0, y / height, title, fontsize=TYPE, fontweight="bold", va="baseline")
        y -= below
        for c, (xy, depth) in enumerate(views):
            ax = fig.add_axes(
                (c * w / WIDTH, (y - box_h) / height, w / WIDTH, box_h / height)
            )
            ax.set_axis_off()
            centre = (lo + hi) / 2
            ax.set_xlim(centre[0] - w / (2 * scale), centre[0] + w / (2 * scale))
            ax.set_ylim(
                centre[1] - box_h / (2 * scale), centre[1] + box_h / (2 * scale)
            )
            order = np.argsort(depth, kind="stable")
            for rank, k in enumerate(order):
                if step[k]:
                    edge, lw, hatch = INK, DATA_LINE, STEP_HATCH
                elif mobile[k]:
                    edge, lw, hatch = INK, LINE, None
                else:
                    edge, lw, hatch = "none", 0.0, None
                ax.add_patch(
                    Circle(
                        xy[k],
                        radius,
                        facecolor=ELEMENT["Pt"],
                        edgecolor=edge,
                        linewidth=lw,
                        hatch=hatch,
                        zorder=2 + rank / len(order),
                    )
                )
        y -= box_h
    save(fig, "pt_structures.pdf")
    return notes


# Outputs.


def tex_number(v: float, digits: int = DIGITS) -> str:
    return rf"\num{{{v:.{digits}g}}}"


def deposit_hardware() -> dict:
    """The processors of processors.txt, one record from each cpu line to the next."""
    specs = ("cpu", "cores", "memory", "architecture", "gpu")
    lists = {"role": "roles", "source": "sources"}
    found = []
    text = (RECORDS / "hardware" / "processors.txt").read_text()
    for entry in text.split("\n\n"):
        lines = [
            line.strip()
            for line in entry.splitlines()
            if line.strip() and not line.startswith("#")
        ]
        if not lines:
            continue
        key, rest = lines[0].split(":", 1)
        value = " ".join([rest.strip(), *lines[1:]])
        if key == "cpu":
            found.append({"cpu": value, "roles": [], "sources": []})
        elif not found:
            raise ValueError(f"processors.txt: {key!r} before the first cpu line")
        elif key in specs:
            if key in found[-1]:
                raise ValueError(
                    f"processors.txt: two {key!r} lines for {found[-1]['cpu']}"
                )
            found[-1][key] = value
        elif key in lists:
            found[-1][lists[key]].append(value)
        else:
            raise ValueError(f"processors.txt: unknown key {key!r}")
    processors = []
    for item in found:
        missing = [key for key in specs if key not in item]
        if missing or not item["roles"] or not item["sources"]:
            raise ValueError(
                f"processors.txt: {item['cpu']} lacks {missing or 'a role or a source'}"
            )
        processors.append({key: item[key] for key in (*specs, "roles", "sources")})
    return {"processors": processors}


def write_outputs(
    notes: dict, band: dict, structures: dict, wiberg_max: float, ratio_limit: float
) -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Generated by remake_figures.py from records/ and CONSTANTS.tsv. Ratios are comparator/GPRidge."
    ]
    for key, v in sorted(notes.items()):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{key} is not a number")
        body = rf"\num{{{v}}}" if isinstance(v, int) else tex_number(v)
        lines.append(rf"\newcommand{{\{key}}}{{{body}}}")
    lines.append(
        rf"\newcommand{{\HcnBarrier}}{{\qty{{{band['barrier_eV']:.3f}}}{{\electronvolt}}}}"
    )
    lines.append(rf"\newcommand{{\HcnNear}}{{\num{{{band['near']}}}}}")
    lines.append(rf"\newcommand{{\HcnFar}}{{\num{{{band['far']}}}}}")
    lines.append(rf"\newcommand{{\WibergMax}}{{\num{{{wiberg_max:.2f}}}}}")
    lines.append(
        rf"\newcommand{{\RatioScaleEnd}}{{\num{{{2**ratio_limit:.{DIGITS}g}}}}}"
    )
    for case, info in structures.items():
        name = case.title()
        lines.append(rf"\newcommand{{\Pt{name}Moving}}{{\num{{{info['moving']}}}}}")
        lines.append(rf"\newcommand{{\Pt{name}Free}}{{\num{{{info['free']}}}}}")
        lines.append(rf"\newcommand{{\Pt{name}Fixed}}{{\num{{{info['fixed']}}}}}")
        lines.append(
            rf"\newcommand{{\Pt{name}Rmsd}}{{\qty{{{info['rmsd_angstrom']:.2f}}}{{\angstrom}}}}"
        )
    constants = {
        "WibergOmit": "wiberg_omit",
        "WibergDot": "wiberg_dot",
        "WibergContact": "wiberg_contact",
        "PopThreshold": "pop_efficiency_threshold",
        "PairedLabelBelow": "paired_label_below",
    }
    for key, name in constants.items():
        lines.append(rf"\newcommand{{\{key}}}{{\num{{{TABLE[name]}}}}}")
    lines.append(
        rf"\newcommand{{\StepAngstrom}}{{\qty{{{TABLE['step_angstrom']}}}{{\angstrom}}}}"
    )
    lines.append(rf"\newcommand{{\TiltDeg}}{{\ang{{{TABLE['tilt_deg']}}}}}")
    lines.append(
        rf"\newcommand{{\BandDistance}}{{\qty{{{TABLE['band_observation_distance']}}}{{\angstrom}}}}"
    )
    host = json.loads(
        (RECORDS / "periodic" / "rerun" / "pt_rerun_host.json").read_text()
    )
    machine, cpu = host["machine"], host["cpu_model"]
    if set(machine + cpu) & set("#$%&{}~^\\") or "_" in cpu:
        raise ValueError(
            f"pt_rerun_host.json: {machine!r} or {cpu!r} needs TeX escapes"
        )
    machine = machine.replace("_", r"\_")
    lines.append(rf"\newcommand{{\PtRerunMachine}}{{\texttt{{{machine}}}}}")
    lines.append(rf"\newcommand{{\PtRerunCpu}}{{{cpu}}}")
    lines.append(
        rf"\newcommand{{\PtRerunLogicalCpus}}{{\num{{{host['logical_cpus']}}}}}"
    )
    lines.append(
        rf"\newcommand{{\PtRerunMemory}}{{\qty{{{host['ram_gib']}}}{{\gibi\byte}}}}"
    )
    (GENERATED / "macros.tex").write_text("\n".join(lines) + "\n")
    hardware = {"deposit": deposit_hardware(), "rerun": host, "structures": structures}
    (GENERATED / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")


def redraw_host() -> dict:
    ram = model = None
    meminfo, cpuinfo = Path("/proc/meminfo"), Path("/proc/cpuinfo")
    if meminfo.is_file():
        kib = next(
            (
                int(line.split()[1])
                for line in meminfo.read_text().splitlines()
                if line.startswith("MemTotal")
            ),
            None,
        )
        ram = None if kib is None else round(kib / 1024**2, 1)
    if cpuinfo.is_file():
        model = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        )
    return {
        "machine": platform.machine(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "nproc": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "ram_gib": ram,
        "kernel": platform.release(),
        "python": platform.python_version(),
        "packages": {
            name: metadata.version(name)
            for name in ("chemparseplot", "matplotlib", "numpy", "h5py", "pypdf")
        },
    }


MAIN_SPEC = [
    ("01_hcn", ["Reactant", "GPRidge saddle", "Product", "ML-FSM + dimer"]),
    (
        "12_ethane_h2_abstraction",
        ["Reactant", "GPRidge saddle", "Product", "CI-NEB endpoint"],
    ),
    (
        "09_parentdielsalder",
        ["Reactant", "GPRidge saddle", "Product", "CatLearn last measured"],
    ),
    ("16_oxirane", ["Reactant", "GPRidge saddle", "Product", "Sella endpoint"]),
]
HARD_SPEC = [
    ("20_sulfolene", ["Reactant", "GPRidge saddle", "Product", "Sella endpoint"]),
    ("11_grignard", ["Reactant", "GPRidge saddle", "Product", "Sella endpoint"]),
]


def main() -> None:
    global RECORDS, FIGURES, GENERATED
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--generated", type=Path, default=GENERATED)
    args = parser.parse_args()
    RECORDS, FIGURES, GENERATED = args.records, args.figures, args.generated
    ensure_records(RECORDS)
    setup_theme()
    CASES.update(load_cases())
    record = json.loads(
        (RECORDS / "comparisons" / "method_comparisons.json").read_text()
    )

    main_rows, main_heads = reaction_rows(
        read_csv(RECORDS / "chemistry" / "bonds.csv"), MAIN_SPEC
    )
    hard_rows, hard_heads = reaction_rows(
        read_csv(RECORDS / "chemistry" / "hard_bonds.csv"), HARD_SPEC
    )
    baker = gallery_cells("gallery_baker.csv", "baker")
    birkholz = gallery_cells("gallery_birkholz.csv", "birkholz")
    molecules = [c.molecule for row in main_rows + hard_rows for c in row] + [
        c.molecule for c in baker + birkholz
    ]
    wiberg_max = max(order for mol in molecules for _i, _j, order in mol.bonds)
    norm = Normalize(0.0, wiberg_max)

    notes = {}
    notes.update(figure_savings(record))
    notes.update(figure_paired(record))
    figure_profiles(record)
    figure_acceptance(load_rows(record), record)
    figure_frontiers(record)
    ratio_limit = figure_costs(record)
    notes.update(figure_campaign())
    notes.update(figure_catlearn())
    notes.update(figure_dimer())
    notes.update(figure_scaling())
    notes.update(figure_pop())
    notes.update(figure_components())
    band = figure_band()
    draw_grid(
        lay_out(main_rows, 4, main_heads, shared=True), norm, "reaction_geometries.pdf"
    )
    draw_grid(
        lay_out(hard_rows, 4, hard_heads, shared=True),
        norm,
        "reaction_hard_geometries.pdf",
    )
    for cells, board in ((baker, "baker"), (birkholz, "birkholz")):
        grid = gallery_grid(cells)
        notes[f"GalleryColumns{board.title()}"] = grid.columns
        draw_grid(grid, norm, f"reaction_gallery_{board}.pdf")
    notes.update(figure_pt_calls())
    notes.update(figure_pt_cells(pt_rerun()))
    structures = figure_pt_structures()
    for board in COMPARATORS:
        frontier = record["cost_frontiers"][board]
        notes[f"Frontier{board.title()}Common"] = len(
            frontier["common_accepted_labels"]
        )
        notes[f"Frontier{board.title()}Cases"] = frontier["cases"]
        notes[f"Frontier{board.title()}Nondominated"] = sum(
            p["nondominated"] for p in frontier["points"]
        )
    write_outputs(notes, band, structures, wiberg_max, ratio_limit)
    (GENERATED / "redraw-host.json").write_text(
        json.dumps(redraw_host(), indent=2) + "\n"
    )
    names = sorted(WRITTEN)
    (GENERATED / "manifest.json").write_text(
        json.dumps({"figures": names}, indent=2) + "\n"
    )
    print(f"wrote {len(names)} figures")
    if PROBLEMS:
        raise SystemExit("layout problems:\n" + "\n".join(PROBLEMS))


if __name__ == "__main__":
    main()
