"""NanoFig – publication-quality IV / ICR / time-trace figures for solid-state nanopore work.

Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub -> share.streamlit.io -> "New app" -> app.py
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from nanoplot import analysis as an
from nanoplot import plotting as pl
from nanoplot.io import UNIT_FACTORS, Dataset, read_any, to_si

st.set_page_config(page_title="NanoFig – nanopore figure studio", page_icon="🔬", layout="wide")

UNIT_CHOICES = {"V": ["V", "mV", "µV"], "I": ["A", "mA", "µA", "nA", "pA", "fA"], "t": ["s", "ms", "µs", "min", "h"]}
DATA_EXT = ["csv", "tsv", "txt", "dat", "asc", "xlsx", "xls", "xlsm", "ods", "json", "parquet", "feather", "npy", "npz"]


# =============================================================================== loading
@st.cache_data(show_spinner=False)
def _load(name: str, raw: bytes, decimal_comma: bool):
    return read_any(name, raw, decimal_comma)


def load_all(files, folder: str, decimal_comma: bool) -> list[Dataset]:
    out, errors = [], []
    sources = [(f.name, f.getvalue()) for f in (files or [])]
    if folder:
        p = Path(folder).expanduser()
        if p.is_dir():
            sources += [(q.name, q.read_bytes()) for q in sorted(p.iterdir())
                        if q.suffix.lower().lstrip(".") in DATA_EXT]
        else:
            errors.append(f"Folder not found: {folder}")
    for name, raw in sources:
        try:
            out.extend(_load(name, raw, decimal_comma))
        except Exception as e:  # keep going if one file is weird
            errors.append(f"{name}: {e}")
    seen = {}
    for d in out:  # make names unique
        if d.name in seen:
            seen[d.name] += 1
            d.name = f"{d.name} ({seen[d.name]})"
        else:
            seen[d.name] = 0
    for e in errors:
        st.sidebar.warning(e)
    return out


# =============================================================================== sidebar
st.sidebar.title("🔬 NanoFig")
st.sidebar.caption("Upload any instrument files → edit labels → export vector figures.")
files = st.sidebar.file_uploader("Data files (any number, any format)", accept_multiple_files=True,
                                 type=DATA_EXT)
with st.sidebar.expander("More loading options"):
    folder = st.text_input("…or read every file in a local folder (local runs only)", "")
    decimal_comma = st.checkbox("Decimal comma (European export, e.g. 1,23E-9)", False)

datasets = load_all(files, folder, decimal_comma)

# ---------------------------------------------------------------- global figure style
st.sidebar.header("Figure style")
S = pl.Style()
with st.sidebar.expander("Size & export", expanded=True):
    preset = st.selectbox("Size preset", list(pl.SIZE_PRESETS), 0)
    wh = pl.SIZE_PRESETS[preset] or (85, 65)
    c1, c2 = st.columns(2)
    S.width_mm = c1.number_input("Width (mm)", 30.0, 400.0, float(wh[0]), 1.0)
    S.height_mm = c2.number_input("Height (mm)", 30.0, 400.0, float(wh[1]), 1.0)
    S.dpi = st.select_slider("Raster DPI (PNG/TIFF)", [150, 300, 600, 1200], 600)
    S.transparent = st.checkbox("Transparent background", False)
with st.sidebar.expander("Fonts & lines"):
    S.font = st.selectbox("Font", ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans", "Times New Roman", "STIXGeneral"])
    S.font_size = st.slider("Font size (pt)", 5.0, 16.0, 8.0, 0.5)
    S.line_width = st.slider("Data line width", 0.3, 4.0, 1.2, 0.1)
    S.marker_size = st.slider("Marker size", 1.0, 10.0, 3.5, 0.5)
    S.axes_width = st.slider("Axes/tick width", 0.3, 2.0, 0.8, 0.1)
with st.sidebar.expander("Axes & legend"):
    S.tick_dir = st.radio("Tick direction", ["in", "out", "inout"], horizontal=True)
    S.full_box = st.checkbox("Closed box (all four spines)", True)
    S.mirror_ticks = st.checkbox("Ticks on all sides", True)
    S.minor_ticks = st.checkbox("Minor ticks", True)
    S.grid = st.checkbox("Grid", False)
    S.zero_lines = st.checkbox("Thin lines at x=0, y=0", True)
    S.legend = st.checkbox("Legend", True)
    S.legend_loc = st.selectbox("Legend position", ["best", "upper left", "upper right", "lower left", "lower right",
                                                    "center left", "center right", "upper center", "lower center"])
    S.legend_frame = st.checkbox("Legend frame", False)
    S.legend_fs = st.slider("Legend font (pt)", 4.0, 14.0, 7.0, 0.5)
with st.sidebar.expander("Colours"):
    S.palette = st.selectbox("Palette", list(pl.PALETTES))
    st.caption("Per-trace colours can be set in the Data tab (hex, e.g. #D55E00).")

if not datasets:
    st.title("NanoFig – nanopore figure studio")
    st.info("Upload files in the sidebar. Works with your IV_Cyclic CSV exports, Keithley buffer CSVs, "
            "Excel sheets, TXT/DAT tables, JSON, Parquet, NumPy … Columns are auto-detected and editable.")
    st.stop()

# =============================================================================== metadata table
if "meta" not in st.session_state:
    st.session_state.meta = {}
if "colmap" not in st.session_state:
    st.session_state.colmap = {}

def default_label(d):
    m = d.meta
    parts = [m.get("sample", "")]
    if pd.notna(m.get("conc_mM")):
        c = m["conc_mM"]
        parts.append(f"{c / 1000:g} M" if c >= 1000 else f"{c:g} mM")
    parts.append(m.get("condition", ""))
    lab = ", ".join(p for p in parts if p)
    return lab or d.name


for d in datasets:
    st.session_state.meta.setdefault(d.name, {
        "include": True, "label": default_label(d), "sample": d.meta.get("sample", ""),
        "conc_mM": d.meta.get("conc_mM", np.nan), "electrolyte": d.meta.get("electrolyte", ""),
        "condition": d.meta.get("condition", ""), "colour": "", "order": len(st.session_state.meta)})
    st.session_state.colmap.setdefault(d.name, dict(v=d.v_col, i=d.i_col, t=d.t_col,
                                                     vu=d.v_unit, iu=d.i_unit, tu=d.t_unit))
    cm = st.session_state.colmap[d.name]
    d.v_col, d.i_col, d.t_col, d.v_unit, d.i_unit, d.t_unit = cm["v"], cm["i"], cm["t"], cm["vu"], cm["iu"], cm["tu"]

META = pd.DataFrame.from_dict(st.session_state.meta, orient="index")
META = META.loc[[d.name for d in datasets]]
DS = {d.name: d for d in datasets}


def arrays(name):
    """SI arrays (V, I, t) for a dataset, NaNs dropped jointly for V/I."""
    d = DS[name]
    v = to_si(d.df[d.v_col], d.v_unit) if d.v_col in d.df else None
    i = to_si(d.df[d.i_col], d.i_unit) if d.i_col in d.df else None
    t = to_si(d.df[d.t_col], d.t_unit) if d.t_col and d.t_col in d.df else None
    return v, i, t


def is_sweep(name) -> bool:
    """A sweep visits many voltages of both signs and doesn't sit at one bias most of the time."""
    v, i, _ = arrays(name)
    if v is None or i is None:
        return False
    vr = pd.Series(np.round(v[np.isfinite(v)], 3))
    if vr.empty:
        return False
    return (vr.value_counts(normalize=True).iloc[0] < 0.5 and (vr < -1e-3).sum() >= 5
            and (vr > 1e-3).sum() >= 5 and vr.nunique() >= 10)


def is_trace(name) -> bool:
    _, i, t = arrays(name)
    return t is not None and i is not None and len(i) > 50


def included(filter_fn=None):
    m = META[META["include"]].sort_values("order")
    names = [n for n in m.index if filter_fn is None or filter_fn(n)]
    return names


def legend_label(name):
    return META.loc[name, "label"] or name


def style_maps(names, color_by, ls_by, marker_by="none"):
    """Return {name: (colour, linestyle, marker)}."""
    def key(n, by):
        if by == "file":
            return n
        if by == "none":
            return None
        return META.loc[n, by]

    ckeys = list(dict.fromkeys(key(n, color_by) for n in names))
    if color_by == "conc_mM":
        ckeys = sorted(ckeys, key=lambda x: (np.nan_to_num(x, nan=1e18)))
    cols = pl.colors_for(len(ckeys), S.palette)
    cmap = dict(zip(ckeys, cols))
    lkeys = list(dict.fromkeys(key(n, ls_by) for n in names))
    mkeys = list(dict.fromkeys(key(n, marker_by) for n in names))
    out = {}
    for n in names:
        c = META.loc[n, "colour"] or cmap[key(n, color_by)]
        ls = pl.LINESTYLES[lkeys.index(key(n, ls_by)) % 4] if ls_by != "none" else "-"
        mk = pl.MARKERS[mkeys.index(key(n, marker_by)) % len(pl.MARKERS)] if marker_by != "none" else "o"
        out[n] = (c, ls, mk)
    return out


GROUP_OPTS = {"file": "each file", "conc_mM": "concentration", "condition": "condition",
              "sample": "sample", "electrolyte": "electrolyte", "none": "nothing"}


def show_and_download(fig, basename: str, key: str, extra_csv: pd.DataFrame | None = None):
    st.image(pl.preview_png(fig), width=min(1000, int(S.width_mm * 6)))
    cols = st.columns(6)
    for col, fmt in zip(cols, ["pdf", "svg", "png", "tiff", "eps"]):
        col.download_button(fmt.upper(), pl.fig_bytes(fig, fmt, S), f"{basename}.{fmt}",
                            key=f"{key}_{fmt}", width="stretch")
    if extra_csv is not None:
        cols[5].download_button("Data CSV", extra_csv.to_csv(index=False).encode(), f"{basename}_data.csv",
                                key=f"{key}_csv", width="stretch")
    pl.plt.close(fig)


def axis_text(label, default, key):
    return st.text_input(label, default, key=key, help="Matplotlib mathtext works, e.g. $I$ (nA), $\\mu$S, $V_{bias}$")


# =============================================================================== tabs
tabs = st.tabs(["📂 Data", "〰️ IV curves", "↔️ Rectification & conductance", "📈 Summary plots",
                "⏱️ Time traces", "🧩 Any X–Y plot"])

# ------------------------------------------------------------------------------- DATA
with tabs[0]:
    st.subheader("Files & labels")
    st.caption("Edit labels / concentrations / conditions here – they drive legends, colours and summary plots. "
               "`order` controls legend order. Leave colour blank to use the palette.")
    edited = st.data_editor(
        META.reset_index(names="file"), hide_index=True, width="stretch", key="meta_editor",
        disabled=["file"],
        column_config={
            "include": st.column_config.CheckboxColumn("use"),
            "conc_mM": st.column_config.NumberColumn("conc (mM)", format="%.4g"),
            "colour": st.column_config.TextColumn("colour (hex)"),
            "order": st.column_config.NumberColumn("order", step=1),
        })
    for _, r in edited.iterrows():
        st.session_state.meta[r["file"]] = {k: r[k] for k in edited.columns if k != "file"}
    META = pd.DataFrame.from_dict(st.session_state.meta, orient="index").loc[[d.name for d in datasets]]

    st.subheader("Column mapping & preview")
    for d in datasets:
        num = list(d.df.select_dtypes("number").columns)
        tag = "IV sweep" if is_sweep(d.name) else ("time trace" if is_trace(d.name) else d.kind)
        with st.expander(f"{d.name}  ·  {len(d.df):,} rows  ·  {tag}"):
            cm = st.session_state.colmap[d.name]
            c = st.columns(6)
            opts = num + [None]
            cm["v"] = c[0].selectbox("Voltage column", opts, opts.index(cm["v"]) if cm["v"] in opts else len(opts) - 1, key=f"v_{d.name}")
            cm["vu"] = c[1].selectbox("V unit in file", UNIT_CHOICES["V"], UNIT_CHOICES["V"].index(cm["vu"]) if cm["vu"] in UNIT_CHOICES["V"] else 0, key=f"vu_{d.name}")
            cm["i"] = c[2].selectbox("Current column", opts, opts.index(cm["i"]) if cm["i"] in opts else len(opts) - 1, key=f"i_{d.name}")
            cm["iu"] = c[3].selectbox("I unit in file", UNIT_CHOICES["I"], UNIT_CHOICES["I"].index(cm["iu"]) if cm["iu"] in UNIT_CHOICES["I"] else 0, key=f"iu_{d.name}")
            cm["t"] = c[4].selectbox("Time column", opts, opts.index(cm["t"]) if cm["t"] in opts else len(opts) - 1, key=f"t_{d.name}")
            cm["tu"] = c[5].selectbox("t unit in file", UNIT_CHOICES["t"], UNIT_CHOICES["t"].index(cm["tu"]) if cm["tu"] in UNIT_CHOICES["t"] else 0, key=f"tu_{d.name}")
            d.v_col, d.i_col, d.t_col, d.v_unit, d.i_unit, d.t_unit = cm["v"], cm["i"], cm["t"], cm["vu"], cm["iu"], cm["tu"]
            if d.meta.get("Base Time"):
                st.caption(f"Instrument start time: {d.meta['Base Time']}")
            st.dataframe(d.df.head(200), width="stretch", height=220)

# ------------------------------------------------------------------------------- IV
with tabs[1]:
    sweeps = included(is_sweep)
    if not sweeps:
        st.info("No IV sweeps found (need a voltage column spanning negative and positive bias).")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            sel = st.multiselect("Curves", sweeps, sweeps, format_func=legend_label, key="iv_sel")
            mode = st.radio("Show", ["Mean of all cycles (± std band)", "All cycles", "One cycle", "Mean, skip first cycle"], key="iv_mode")
            cyc_n = st.number_input("Cycle # (for 'One cycle', 0 = first)", 0, 50, 1, key="iv_cyc") if mode == "One cycle" else None
            norm = st.selectbox("Normalise current", ["none", "I / |I(+Vmax)|", "I / |I(−Vmax)|", "I / G·V (low-bias ohmic)"], key="iv_norm")
            yscale = st.selectbox("y-axis", ["linear I", "log |I|"], key="iv_y")
            c1, c2 = st.columns(2)
            color_by = c1.selectbox("Colour by", list(GROUP_OPTS), 0, format_func=GROUP_OPTS.get, key="iv_c")
            ls_by = c2.selectbox("Line style by", list(GROUP_OPTS), 5, format_func=GROUP_OPTS.get, key="iv_ls")
            markers = st.checkbox("Markers", False, key="iv_mk")
            every = st.slider("Marker every n points", 1, 20, 5, key="iv_every") if markers else 1
            vsel = []
            for n in sel:
                v, i, _ = arrays(n)
                vsel.append(i)
            unit = st.selectbox("Current unit", ["auto"] + list(pl.CURRENT_UNITS), key="iv_unit")
            iunit = pl.auto_unit(np.concatenate([x for x in vsel if x is not None]) if vsel else [1e-9], pl.CURRENT_UNITS) if unit == "auto" else unit
            xl = axis_text("x label", "Voltage (V)", "iv_xl")
            yl_def = {"none": f"Current ({iunit})"}.get(norm, "Normalised current")
            if yscale == "log |I|" and norm == "none":
                yl_def = f"|Current| ({iunit})"
            yl = axis_text("y label", yl_def, "iv_yl")
            c1, c2 = st.columns(2)
            xmin = c1.number_input("x min", value=None, key="iv_xmin")
            xmax = c2.number_input("x max", value=None, key="iv_xmax")
            ymin = c1.number_input("y min", value=None, key="iv_ymin")
            ymax = c2.number_input("y max", value=None, key="iv_ymax")
            S.panel_label = st.text_input("Panel label", "", key="iv_panel")
        with right:
            fig, ax = pl.new_fig(S)
            styles = style_maps(sel, color_by, ls_by, ls_by)
            export = []
            for n in sel:
                v, i, _ = arrays(n)
                ok = np.isfinite(v) & np.isfinite(i)
                v, i = v[ok], i[ok]
                cyc = an.assign_cycles(v)
                col, ls, mk = styles[n]
                scale = pl.CURRENT_UNITS[iunit]
                if norm != "none":
                    miv = an.mean_iv(v, i)
                    if norm == "I / |I(+Vmax)|":
                        ref = abs(an._interp_at(miv, miv["V"].max()))
                    elif norm == "I / |I(−Vmax)|":
                        ref = abs(an._interp_at(miv, miv["V"].min()))
                    else:
                        g = an.conductance(v, i, -0.1 * np.nanmax(abs(v)), 0.1 * np.nanmax(abs(v)))
                        ref = None
                    scale = 1 / ref if ref else 1
                kw = dict(color=col, ls=ls, marker=mk if markers else None, markevery=every, mfc="white" if markers else None)
                f = (lambda y: np.abs(y)) if yscale == "log |I|" else (lambda y: y)
                if mode == "All cycles":
                    for k, c in enumerate(np.unique(cyc)):
                        m = cyc == c
                        y = i[m] * scale if norm != "I / G·V (low-bias ohmic)" else i[m] / (g * v[m])
                        ax.plot(v[m], f(y), label=legend_label(n) if k == 0 else None, alpha=1 if k == 0 else 0.6, **kw)
                        export.append(pd.DataFrame({"file": n, "cycle": c, "V": v[m], "I_A": i[m]}))
                elif mode == "One cycle":
                    m = cyc == cyc_n
                    if not m.any():
                        st.warning(f"{n}: no cycle {cyc_n} (has {cyc.max() + 1}).")
                        continue
                    y = i[m] * scale if norm != "I / G·V (low-bias ohmic)" else i[m] / (g * v[m])
                    ax.plot(v[m], f(y), label=legend_label(n), **kw)
                    export.append(pd.DataFrame({"file": n, "cycle": cyc_n, "V": v[m], "I_A": i[m]}))
                else:
                    m = cyc > 0 if mode.startswith("Mean, skip") and cyc.max() > 0 else np.ones_like(cyc, bool)
                    miv = an.mean_iv(v[m], i[m]).sort_values("V")
                    if norm == "I / G·V (low-bias ohmic)":
                        with np.errstate(divide="ignore", invalid="ignore"):
                            y = miv["I"] / (g * miv["V"])
                            e = miv["I_std"] / np.abs(g * miv["V"])
                    else:
                        y, e = miv["I"] * scale, miv["I_std"] * abs(scale)
                    ax.plot(miv["V"], f(y), label=legend_label(n), **kw)
                    if yscale != "log |I|":
                        ax.fill_between(miv["V"], y - e, y + e, color=col, alpha=0.2, lw=0)
                    export.append(miv.assign(file=n))
            pl.finish_ax(ax, S, xl, yl, (xmin, xmax), (ymin, ymax), ylog=yscale == "log |I|")
            show_and_download(fig, "IV_curves", "iv", pd.concat(export) if export else None)

# ------------------------------------------------------------------------------- RR
with tabs[2]:
    sweeps = included(is_sweep)
    if not sweeps:
        st.info("No IV sweeps loaded.")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            sel = st.multiselect("Curves", sweeps, sweeps, format_func=legend_label, key="rr_sel")
            definition = st.radio("Rectification ratio definition", ["-/+", "+/-"], horizontal=True,
                                  format_func=lambda x: "RR = |I(−V)| / |I(+V)|" if x == "-/+" else "RR = |I(+V)| / |I(−V)|", key="rr_def")
            vmax_all = max(float(np.nanmax(np.abs(arrays(n)[0]))) for n in sel) if sel else 1.0
            vmag = st.number_input("|V| for RR / conductance table (V)", 0.01, 10.0, round(vmax_all, 3), 0.01, key="rr_v")
            gwin = st.number_input("Low-bias conductance window ±(V)", 0.01, 5.0, 0.1, 0.01, key="rr_gw")
            ploty = st.selectbox("Plot", ["RR vs |V|", "log10 RR vs |V|", "dI/dV vs V (differential conductance)",
                                          "I/V vs V (chord conductance)"], key="rr_plot")
            ylog = st.checkbox("Log y-axis", False, key="rr_ylog")
            c1, c2 = st.columns(2)
            color_by = c1.selectbox("Colour by", list(GROUP_OPTS), 0, format_func=GROUP_OPTS.get, key="rr_c")
            ls_by = c2.selectbox("Line style by", list(GROUP_OPTS), 5, format_func=GROUP_OPTS.get, key="rr_ls")
            markers = st.checkbox("Markers", True, key="rr_mk")
            gunit = st.selectbox("Conductance unit", list(pl.COND_UNITS), 3, key="rr_gu")
            S.panel_label = st.text_input("Panel label", "", key="rr_panel")
        with right:
            fig, ax = pl.new_fig(S)
            styles = style_maps(sel, color_by, ls_by, ls_by)
            export = []
            for n in sel:
                v, i, _ = arrays(n)
                col, ls, mk = styles[n]
                kw = dict(color=col, ls=ls, marker=mk if markers else None, ms=S.marker_size, mfc="white")
                if ploty.startswith(("RR", "log10")):
                    rc = an.rectification_curve(v, i, definition)
                    rc = rc[rc["|V| (V)"] > 0.02]
                    y = rc["RR"] if ploty.startswith("RR") else rc["log10 RR"]
                    ax.plot(rc["|V| (V)"], y, label=legend_label(n), **kw)
                    export.append(rc.assign(file=n))
                elif ploty.startswith("dI/dV"):
                    dc = an.differential_conductance(v, i)
                    ax.plot(dc["V"], dc["dI/dV (S)"] * pl.COND_UNITS[gunit], label=legend_label(n), **kw)
                    export.append(dc.assign(file=n))
                else:
                    miv = an.mean_iv(v, i).sort_values("V")
                    miv = miv[miv["V"].abs() > 0.02]
                    ax.plot(miv["V"], miv["I"] / miv["V"] * pl.COND_UNITS[gunit], label=legend_label(n), **kw)
                    export.append(miv.assign(file=n, G_S=miv["I"] / miv["V"]))
            if ploty.startswith("RR"):
                ax.axhline(1, color="0.5", lw=0.6, ls="--", zorder=0)
                xl_d, yl_d, zero = "|Voltage| (V)", "Rectification ratio", False
            elif ploty.startswith("log10"):
                xl_d, yl_d, zero = "|Voltage| (V)", r"log$_{10}$ RR", True
            else:
                xl_d, yl_d, zero = "Voltage (V)", f"Conductance ({gunit})", True
            xl = axis_text("x label", xl_d, "rr_xl")
            yl = axis_text("y label", yl_d, "rr_yl")
            pl.finish_ax(ax, S, xl, yl, ylog=ylog, zero=zero)
            show_and_download(fig, "rectification", "rr", pd.concat(export) if export else None)

        st.subheader("Summary table")
        rows = []
        for n in sel:
            v, i, _ = arrays(n)
            r = an.summarise_iv(v, i, vmag, definition, gwin)
            rows.append({"file": n, "label": legend_label(n), **{k: META.loc[n, k] for k in ("sample", "conc_mM", "electrolyte", "condition")}, **r})
        summ = pd.DataFrame(rows)
        st.session_state["summary"] = summ
        show = summ.copy()
        for c in ["G low-bias (S)", "G+ (S)", "G- (S)"]:
            show[c.replace("(S)", f"({gunit})")] = show.pop(c) * pl.COND_UNITS[gunit]
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in show.columns})
        st.download_button("Download summary CSV", summ.to_csv(index=False).encode(), "ICR_summary.csv")

        with st.expander("Conical pore tip-diameter estimate from conductance"):
            st.markdown(r"Uses $R = \dfrac{4L}{\pi\kappa dD} + \dfrac{1}{2\kappa d}$ (cone + tip access resistance), "
                        r"solved for the tip diameter $d$. Best done with **high-salt** (e.g. 1 M) data where surface "
                        r"conduction is negligible. κ defaults are approximate 25 °C literature values – replace with your measured ones.")
            c = st.columns(3)
            L = c[0].number_input("Membrane thickness L (nm)", 1.0, 1e5, 1000.0) * 1e-9
            D = c[1].number_input("Base diameter D (nm)", 1.0, 1e6, 500.0) * 1e-9
            acc = c[2].checkbox("Include access resistance", True)
            prow = []
            for _, r in summ.iterrows():
                kappa = an.CONDUCTIVITY_S_PER_M.get((r["electrolyte"], float(r["conc_mM"])) if pd.notna(r["conc_mM"]) else None, np.nan)
                prow.append({"file": r["file"], "electrolyte": r["electrolyte"], "conc_mM": r["conc_mM"],
                             "kappa (S/m)": kappa, "G low-bias (S)": r["G low-bias (S)"]})
            pt = st.data_editor(pd.DataFrame(prow), hide_index=True, width="stretch", key="pore_ed",
                                disabled=["file", "G low-bias (S)"])
            pt["tip d (nm)"] = [an.tip_diameter_conical(g, k, L, D, acc) * 1e9 for g, k in zip(pt["G low-bias (S)"], pt["kappa (S/m)"])]
            st.dataframe(pt, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4g") for c in pt.columns if c != "file"})

# ------------------------------------------------------------------------------- SUMMARY
with tabs[3]:
    summ = st.session_state.get("summary")
    if summ is None or summ.empty:
        st.info("Open the 'Rectification & conductance' tab once to compute the summary table.")
    else:
        left, right = st.columns([1, 2.2])
        metrics = ["RR", "G low-bias (S)", "G+ (S)", "G- (S)", "I(+V) (A)", "I(-V) (A)", "loop area (W)"]
        with left:
            metric = st.selectbox("y metric", metrics, key="sm_m")
            xaxis = st.selectbox("x axis", ["conc_mM", "condition", "sample", "label"],
                                 format_func={"conc_mM": "concentration (log)", "condition": "condition", "sample": "sample", "label": "file label"}.get, key="sm_x")
            series = st.selectbox("Separate series by", ["sample + condition", "condition", "sample", "electrolyte", "conc_mM", "none"], key="sm_s")
            kind = st.radio("Plot as", ["points + lines", "points", "bars"], horizontal=True, key="sm_k")
            errs = st.checkbox("Cycle-to-cycle error bars (RR only)", True, key="sm_e")
            gunit = st.selectbox("Conductance / current unit scale", ["SI", "nano (nS / nA)", "micro (µS / µA)", "pico (pS / pA)"], 1, key="sm_u")
            ylog = st.checkbox("Log y", False, key="sm_ylog")
            ref1 = st.checkbox("Dashed line at RR = 1", metric == "RR", key="sm_ref")
            S.panel_label = st.text_input("Panel label", "", key="sm_panel")
        fac = {"SI": 1, "nano (nS / nA)": 1e9, "micro (µS / µA)": 1e6, "pico (pS / pA)": 1e12}[gunit]
        pre = {"SI": "", "nano (nS / nA)": "n", "micro (µS / µA)": "µ", "pico (pS / pA)": "p"}[gunit]
        unitlab = {"RR": "", "loop area (W)": ""}.get(metric, None)
        ylab_def = {"RR": "Rectification ratio", "G low-bias (S)": f"Conductance ({pre}S)", "G+ (S)": f"$G_+$ ({pre}S)",
                    "G- (S)": f"$G_-$ ({pre}S)", "I(+V) (A)": f"$I(+V)$ ({pre}A)", "I(-V) (A)": f"$I(-V)$ ({pre}A)",
                    "loop area (W)": "Hysteresis loop area (W)"}[metric]
        with right:
            d = summ.copy()
            d["sample + condition"] = (d["sample"].astype(str) + " " + d["condition"].astype(str)).str.strip()
            y = d[metric] * (fac if metric not in ("RR", "loop area (W)") else 1)
            if metric.startswith("I(-"):
                y = y.abs()
            d["_y"] = y
            d["_e"] = d["RR std (cycles)"] if (metric == "RR" and errs) else np.nan
            groups = [("all", d)] if series == "none" else list(d.groupby(series, dropna=False, sort=False))
            cols = pl.colors_for(len(groups), S.palette)
            fig, ax = pl.new_fig(S)
            cats = list(dict.fromkeys(d[xaxis])) if xaxis != "conc_mM" else None
            width = 0.8 / max(len(groups), 1)
            for k, (g, gd) in enumerate(groups):
                lab = str(g) if series != "conc_mM" else f"{g:g} mM"
                if xaxis == "conc_mM":
                    gd = gd.sort_values("conc_mM")
                    x = gd["conc_mM"]
                else:
                    x = np.array([cats.index(c) for c in gd[xaxis]], float)
                    if kind == "bars":
                        x = x + (k - (len(groups) - 1) / 2) * width
                if kind == "bars":
                    ax.bar(x, gd["_y"], width=width if xaxis != "conc_mM" else x * 0.3, color=cols[k], label=lab,
                           yerr=gd["_e"], capsize=2, edgecolor="black", linewidth=S.axes_width * 0.7)
                else:
                    ax.errorbar(x, gd["_y"], yerr=gd["_e"], color=cols[k], label=lab, marker=pl.MARKERS[k % 9],
                                ls="-" if kind == "points + lines" else "none", capsize=2, mfc="white", mew=S.line_width)
            if cats is not None:
                ax.set_xticks(range(len(cats)))
                ax.set_xticklabels(cats, rotation=0 if max(len(str(c)) for c in cats) < 10 else 30, ha="right" if max(len(str(c)) for c in cats) >= 10 else "center")
            if ref1:
                ax.axhline(1, color="0.5", ls="--", lw=0.6, zorder=0)
            xl = axis_text("x label", "Concentration (mM)" if xaxis == "conc_mM" else "", "sm_xl")
            yl = axis_text("y label", ylab_def, "sm_yl")
            pl.finish_ax(ax, S, xl, yl, xlog=xaxis == "conc_mM", ylog=ylog, zero=False)
            if cats is not None:
                ax.xaxis.set_minor_locator(pl.plt.NullLocator())
            show_and_download(fig, f"summary_{metric.split()[0]}", "sm", d.drop(columns=["_y", "_e"]))

# ------------------------------------------------------------------------------- TIME TRACES
with tabs[4]:
    traces = included(is_trace)
    if not traces:
        st.info("No files with a time column found.")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            sel = st.multiselect("Traces", traces, [t for t in traces if not is_sweep(t)] or traces[:1], format_func=legend_label, key="tt_sel")
            tunit = st.selectbox("Time unit", ["s", "min", "h", "ms"], key="tt_tu")
            unit = st.selectbox("Current unit", ["auto"] + list(pl.CURRENT_UNITS), key="tt_iu")
            smooth = st.number_input("Rolling mean (points, 1 = raw)", 1, 10000, 1, key="tt_sm")
            maxpts = st.select_slider("Max plotted points per trace (min/max envelope)", [2000, 5000, 20000, 100000], 20000, key="tt_mp")
            show_v = st.checkbox("Show applied voltage on right axis", False, key="tt_v")
            hist = st.checkbox("Add current histogram panel", False, key="tt_h")
            offset = st.checkbox("Start each trace at t = 0", True, key="tt_off")
            bt = st.checkbox("Mark etching breakthrough (I > k × baseline)", False, key="tt_bt",
                             help="Median-smoothed |I| must stay above threshold for 20 samples. Baseline = first 10 % of the trace.")
            if bt:
                c1, c2 = st.columns(2)
                bt_k = c1.number_input("k × baseline", 1.5, 1e6, 10.0, key="tt_btk")
                bt_abs = c2.number_input("…or absolute threshold (nA)", value=None, key="tt_bta",
                                         help="If set, overrides k.")
            trange = st.text_input("Time window (in chosen unit), e.g. 100-400 (blank = all)", "", key="tt_win")
            c1, c2 = st.columns(2)
            ymin = c1.number_input("y min", value=None, key="tt_ymin")
            ymax = c2.number_input("y max", value=None, key="tt_ymax")
            S.panel_label = st.text_input("Panel label", "", key="tt_panel")
        with right:
            tf = UNIT_FACTORS[tunit if tunit != "µs" else "us"]
            alli = np.concatenate([arrays(n)[1] for n in sel]) if sel else np.array([1e-9])
            iunit = pl.auto_unit(alli[np.isfinite(alli)], pl.CURRENT_UNITS) if unit == "auto" else unit
            if hist:
                fig, (ax, axh) = pl.new_fig(S, 1, 2, sharey=True, gridspec_kw=dict(width_ratios=[4, 1], wspace=0.05))
            else:
                fig, ax = pl.new_fig(S)
            cols = style_maps(sel, "file", "none")
            export = []
            for n in sel:
                v, i, t = arrays(n)
                ok = np.isfinite(t) & np.isfinite(i)
                t2, i2 = t[ok], i[ok]
                v2 = v[ok] if v is not None else None
                if offset:
                    t2 = t2 - t2[0]
                t2 = t2 / tf
                if trange.strip():
                    try:
                        a, b = [float(x) for x in trange.replace(" ", "").split("-", 1)]
                        m = (t2 >= a) & (t2 <= b)
                        t2, i2 = t2[m], i2[m]
                        v2 = v2[m] if v2 is not None else None
                    except ValueError:
                        st.warning("Time window format: start-end")
                if smooth > 1:
                    i2 = pd.Series(i2).rolling(int(smooth), center=True, min_periods=1).mean().to_numpy()
                y = i2 * pl.CURRENT_UNITS[iunit]
                if bt and len(i2) > 20:
                    tb = an.breakthrough_time(t2, i2, bt_k, abs_threshold=bt_abs * 1e-9 if bt_abs else None)
                    if np.isfinite(tb):
                        ax.axvline(tb, color=cols[n][0], ls=":", lw=0.8)
                        ax.annotate(f"{tb:.4g} {tunit}", (tb, 0.95), xycoords=("data", "axes fraction"),
                                    ha="right", va="top", fontsize=S.font_size * 0.8, rotation=90, color=cols[n][0])
                        st.caption(f"{legend_label(n)}: breakthrough at {tb:.5g} {tunit}")
                tp, yp = an.envelope_downsample(t2, y, maxpts)
                ax.plot(tp, yp, color=cols[n][0], lw=S.line_width * 0.6, label=legend_label(n))
                if hist:
                    axh.hist(y, bins=150, orientation="horizontal", color=cols[n][0], alpha=0.6, density=True)
                if show_v and v2 is not None:
                    axv = ax.twinx()
                    axv.plot(t2, v2, color="0.5", lw=S.line_width * 0.5, ls="--")
                    axv.set_ylabel("Voltage (V)", color="0.4")
                export.append(pd.DataFrame({"file": n, f"t_{tunit}": t2, "I_A": i2}))
            xl = axis_text("x label", f"Time ({tunit})", "tt_xl")
            yl = axis_text("y label", f"Current ({iunit})", "tt_yl")
            pl.finish_ax(ax, S, xl, yl, ylim=(ymin, ymax), zero=False)
            if hist:
                axh.set_xlabel("Density")
                axh.tick_params(labelleft=False)
            show_and_download(fig, "time_trace", "tt", pd.concat(export) if export else None)

        st.subheader("Constant-voltage segments")
        st.caption("Mean current of each block of samples held at the same voltage (useful for step protocols / stability checks).")
        for n in sel:
            v, i, t = arrays(n)
            if v is not None:
                seg = an.setpoint_segments(t, v, i)
                st.markdown(f"**{legend_label(n)}**")
                st.dataframe(seg, hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(format="%.4g") for c in seg.columns})

# ------------------------------------------------------------------------------- ANY XY
with tabs[5]:
    names = included()
    left, right = st.columns([1, 2.2])
    with left:
        sel = st.multiselect("Datasets", names, names[:1], format_func=legend_label, key="xy_sel")
        allcols = list(dict.fromkeys(c for n in sel for c in DS[n].df.select_dtypes("number").columns))
        if not allcols:
            st.stop()
        kind = st.selectbox("Plot type", ["line", "scatter", "line + markers", "step", "histogram (of y)"], key="xy_k")
        xc = st.selectbox("x column", allcols, 0, key="xy_x")
        yc = st.multiselect("y column(s)", allcols, [allcols[min(1, len(allcols) - 1)]], key="xy_y")
        c1, c2 = st.columns(2)
        xs = c1.number_input("x × factor", value=1.0, format="%g", key="xy_xs")
        ys = c2.number_input("y × factor", value=1.0, format="%g", key="xy_ys")
        ytr = st.selectbox("y transform", ["none", "abs", "log10(|y|)", "derivative dy/dx", "cumulative sum"], key="xy_tr")
        c1, c2 = st.columns(2)
        xlog = c1.checkbox("log x", key="xy_xlog")
        ylog = c2.checkbox("log y", key="xy_ylog")
        bins = st.slider("Histogram bins", 10, 500, 100, key="xy_b") if kind.startswith("hist") else None
        xl = axis_text("x label", xc, "xy_xl")
        yl = axis_text("y label", ", ".join(yc) if not kind.startswith("hist") else "Count", "xy_yl")
        c1, c2 = st.columns(2)
        xmin = c1.number_input("x min", value=None, key="xy_xmin")
        xmax = c2.number_input("x max", value=None, key="xy_xmax")
        ymin = c1.number_input("y min", value=None, key="xy_ymin")
        ymax = c2.number_input("y max", value=None, key="xy_ymax")
        S.panel_label = st.text_input("Panel label", "", key="xy_panel")
    with right:
        fig, ax = pl.new_fig(S)
        series = [(n, c) for n in sel for c in yc if c in DS[n].df and xc in DS[n].df]
        cols = pl.colors_for(len(series), S.palette)
        for k, (n, c) in enumerate(series):
            df = DS[n].df[[xc, c]].dropna()
            x, y = df[xc].to_numpy() * xs, df[c].to_numpy() * ys
            if ytr == "abs":
                y = np.abs(y)
            elif ytr.startswith("log10"):
                y = np.log10(np.abs(y))
            elif ytr.startswith("derivative"):
                y = np.gradient(y, x)
            elif ytr.startswith("cumulative"):
                y = np.cumsum(y)
            lab = legend_label(n) + (f" – {c}" if len(yc) > 1 else "")
            col = META.loc[n, "colour"] or cols[k]
            if kind == "line":
                ax.plot(x, y, color=col, label=lab)
            elif kind == "scatter":
                ax.scatter(x, y, s=S.marker_size ** 2, color=col, label=lab, lw=0)
            elif kind == "line + markers":
                ax.plot(x, y, color=col, marker="o", mfc="white", label=lab)
            elif kind == "step":
                ax.step(x, y, color=col, where="mid", label=lab)
            else:
                ax.hist(y, bins=bins, color=col, alpha=0.6, label=lab, histtype="stepfilled", edgecolor=col)
        pl.finish_ax(ax, S, xl, yl, (xmin, xmax), (ymin, ymax), xlog, ylog, zero=False)
        show_and_download(fig, "xy_plot", "xy")

st.sidebar.divider()
st.sidebar.caption("PDF/SVG/EPS keep text editable (Type 42 fonts) for Illustrator / Inkscape.")
