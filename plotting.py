"""Matplotlib styling + figure builders for publication-quality output."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors as mcolors
from matplotlib.ticker import AutoMinorLocator

MM = 1 / 25.4

PALETTES = {
    "Okabe-Ito (colour-blind safe)": ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"],
    "Paul Tol bright": ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"],
    "Paul Tol muted": ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499"],
    "Tableau 10": list(plt.get_cmap("tab10").colors),
    "Viridis (sequential)": "viridis",
    "Plasma (sequential)": "plasma",
    "Cividis (sequential)": "cividis",
    "Blues (sequential)": "Blues",
    "Greyscale": ["#000000", "#555555", "#888888", "#AAAAAA", "#CCCCCC"],
}

SIZE_PRESETS = {  # (width mm, height mm)
    "Single column (Nature/ACS ~85 mm)": (85, 65),
    "1.5 column (~120 mm)": (120, 85),
    "Double column (~178 mm)": (178, 110),
    "Square (80 × 80 mm)": (80, 80),
    "Slide 16:9 (250 × 140 mm)": (250, 140),
    "Custom": None,
}

CURRENT_UNITS = {"A": 1, "mA": 1e3, "µA": 1e6, "nA": 1e9, "pA": 1e12, "fA": 1e15}
COND_UNITS = {"S": 1, "mS": 1e3, "µS": 1e6, "nS": 1e9, "pS": 1e12}

LINESTYLES = ["-", "--", ":", "-."]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]


@dataclass
class Style:
    width_mm: float = 85
    height_mm: float = 65
    font: str = "Arial"
    font_size: float = 8
    line_width: float = 1.2
    marker_size: float = 3.5
    axes_width: float = 0.8
    tick_dir: str = "in"
    minor_ticks: bool = True
    mirror_ticks: bool = True
    full_box: bool = True
    grid: bool = False
    zero_lines: bool = True
    legend: bool = True
    legend_loc: str = "best"
    legend_frame: bool = False
    legend_fs: float = 7
    palette: str = "Okabe-Ito (colour-blind safe)"
    dpi: int = 600
    transparent: bool = False
    panel_label: str = ""
    title: str = ""
    custom_colors: dict = field(default_factory=dict)  # label -> hex


def apply_style(s: Style) -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif" if s.font not in ("Times New Roman", "serif", "STIXGeneral") else "serif",
        "font.sans-serif": [s.font, "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.serif": [s.font, "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stixsans" if s.font not in ("Times New Roman", "serif") else "stix",
        "font.size": s.font_size, "axes.labelsize": s.font_size, "axes.titlesize": s.font_size,
        "xtick.labelsize": s.font_size * 0.9, "ytick.labelsize": s.font_size * 0.9,
        "legend.fontsize": s.legend_fs, "legend.frameon": s.legend_frame,
        "axes.linewidth": s.axes_width, "lines.linewidth": s.line_width, "lines.markersize": s.marker_size,
        "xtick.direction": s.tick_dir, "ytick.direction": s.tick_dir,
        "xtick.major.width": s.axes_width, "ytick.major.width": s.axes_width,
        "xtick.minor.width": s.axes_width * 0.7, "ytick.minor.width": s.axes_width * 0.7,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 2, "ytick.minor.size": 2,
        "xtick.top": s.mirror_ticks and s.full_box, "ytick.right": s.mirror_ticks and s.full_box,
        "axes.spines.top": s.full_box, "axes.spines.right": s.full_box,
        "axes.grid": s.grid, "grid.linewidth": 0.4, "grid.alpha": 0.4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",  # editable text in Illustrator/Inkscape
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def colors_for(n: int, palette: str, labels=None, custom: dict | None = None) -> list:
    p = PALETTES.get(palette, palette)
    if isinstance(p, str):
        cmap = plt.get_cmap(p)
        base = [cmap(x) for x in np.linspace(0.15, 0.9, max(n, 1))]
    else:
        base = [p[k % len(p)] for k in range(n)]
    if labels is not None and custom:
        base = [custom.get(l) or base[k] for k, l in enumerate(labels)]
    return base


def new_fig(s: Style, nrows=1, ncols=1, **kw):
    apply_style(s)
    fig, axes = plt.subplots(nrows, ncols, figsize=(s.width_mm * MM, s.height_mm * MM), **kw)
    return fig, axes


def finish_ax(ax, s: Style, xlabel="", ylabel="", xlim=None, ylim=None, xlog=False, ylog=False,
              zero=True, legend=True, panel_label=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    if s.minor_ticks:
        if not xlog:
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        if not ylog:
            ax.yaxis.set_minor_locator(AutoMinorLocator())
    if xlim and None not in xlim:
        ax.set_xlim(*xlim)
    if ylim and None not in ylim:
        ax.set_ylim(*ylim)
    if zero and s.zero_lines:
        if not ylog:
            ax.axhline(0, color="0.6", lw=0.5, zorder=0)
        if not xlog:
            ax.axvline(0, color="0.6", lw=0.5, zorder=0)
    if legend and s.legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc=s.legend_loc, handlelength=1.6)
    lbl = panel_label if panel_label is not None else s.panel_label
    if lbl:
        ax.text(-0.02, 1.02, lbl, transform=ax.transAxes, ha="right", va="bottom",
                fontweight="bold", fontsize=s.font_size * 1.25)
    if s.title:
        ax.set_title(s.title)


def fig_bytes(fig, fmt: str, s: Style) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=s.dpi, transparent=s.transparent)
    return buf.getvalue()


def preview_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    return buf.getvalue()


def auto_unit(values, table: dict) -> str:
    """Pick the unit that gives numbers between ~1 and 1000."""
    v = np.nanmax(np.abs(np.asarray(values, float))) if len(values) else 1
    for u, f in sorted(table.items(), key=lambda kv: kv[1]):
        if 1 <= v * f < 1000:
            return u
    return list(table)[0] if v * min(table.values()) >= 1000 else list(table)[-1]
