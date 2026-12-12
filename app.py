"""NanoFig – publication-quality IV / ICR / time-trace figures for solid-state nanopore work.

Run locally:   streamlit run app.py
Deploy:        push this folder to GitHub -> share.streamlit.io -> "New app" -> app.py
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st



# ====================================================================================================
# nanoplot/io.py (inlined)
# ====================================================================================================
# """Universal loader: turns almost any tabular instrument file into a pandas DataFrame.
# 
# Supported out of the box
# ------------------------
# * Elements/Nanion/"IV_Cyclic" style CSV exports (channel,current,...,voltage)
# * Keithley 2400/2450/2600 buffer exports (metadata block, then "Reading,Unit,..." header)
# * Any CSV / TSV / TXT / DAT / ASC (delimiter sniffed; comment and metadata lines skipped)
# * Excel (.xlsx, .xls, .ods) - every sheet becomes its own dataset
# * JSON, Parquet, Feather, NumPy (.npy/.npz)
# 
# The loader never assumes column names: it *guesses* voltage / current / time columns,
# and the app lets you override every guess.
# """

import csv
import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OVERFLOW = 1e30  # Keithley writes 9.91e37 for overflow / NaN readings

UNIT_FACTORS = {  # multiply a value in this unit to get SI
    "A": 1.0, "mA": 1e-3, "µA": 1e-6, "uA": 1e-6, "nA": 1e-9, "pA": 1e-12, "fA": 1e-15,
    "V": 1.0, "mV": 1e-3, "µV": 1e-6, "uV": 1e-6,
    "s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "min": 60.0, "h": 3600.0,
}


@dataclass
class Dataset:
    name: str                     # display / file name (sheet appended for Excel)
    df: pd.DataFrame
    kind: str = "table"           # "keithley_buffer", "iv_csv", "table"
    meta: dict = field(default_factory=dict)
    v_col: str | None = None
    i_col: str | None = None
    t_col: str | None = None
    v_unit: str = "V"
    i_unit: str = "A"
    t_unit: str = "s"


# --------------------------------------------------------------------------- helpers
def clean_name(name: str) -> str:
    """Strip upload hash prefixes like '3dd101bc-' and the extension."""
    base = re.sub(r"^[0-9a-f]{8}-", "", name.split("/")[-1])
    return re.sub(r"\.(csv|tsv|txt|dat|asc|xlsx?|ods|json|parquet|feather|npy|npz)$", "", base, flags=re.I)


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "latin-1"):
        try:
            txt = raw.decode(enc)
            if enc == "utf-16" and "\x00" in txt:
                continue
            return txt
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


_num_re = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _is_num(tok: str, decimal_comma: bool = False) -> bool:
    tok = tok.strip().strip('"')
    if decimal_comma:
        tok = tok.replace(",", ".")
    return bool(_num_re.match(tok)) or tok.lower() in ("nan", "inf", "-inf")


def _split(line: str, delim: str | None) -> list[str]:
    if delim is None:
        return line.split()
    return next(csv.reader([line], delimiter=delim))


def _guess_delim(lines: list[str]) -> str | None:
    sample = "\n".join(lines[:50])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return None  # whitespace


def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == object:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().mean() > 0.8:  # mostly numeric -> numeric column
                df[c] = conv
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() > OVERFLOW)
    return df.dropna(how="all").reset_index(drop=True)


# --------------------------------------------------------------------------- parsers
def _read_keithley(text: str, header_idx: int) -> tuple[pd.DataFrame, dict]:
    lines = text.splitlines()
    meta = {}
    for l in lines[:header_idx]:
        parts = l.split(",", 1)
        if len(parts) == 2:
            meta[parts[0].strip()] = parts[1].strip()
    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])))
    # Keithley repeats 'Unit' -> pandas names them Unit, Unit.1
    ren = {"Reading": "Current (A)", "Value": "Voltage (V)", "Relative Time": "Time (s)"}
    df = df.rename(columns=ren)
    return df, meta


def _read_text_table(text: str, decimal_comma: bool = False) -> pd.DataFrame:
    lines = [l for l in text.splitlines()]
    body = [l for l in lines if l.strip() and not l.lstrip().startswith(("#", "%", "//", ";"))]
    delim = _guess_delim(body[-200:] if len(body) > 200 else body)
    if decimal_comma and delim == ",":
        delim = ";"
    # first index where 5 consecutive lines are >=60 % numeric with the same token count
    start = None
    for k in range(len(lines)):
        block = lines[k:k + 5]
        if len(block) < min(5, len(lines) - k) or not block:
            break
        toks = [_split(l, delim) for l in block if l.strip()]
        if not toks:
            continue
        n = len(toks[0])
        if n < 1 or any(len(t) != n for t in toks):
            continue
        if all(sum(_is_num(x, decimal_comma) for x in t) >= max(1, 0.6 * n) for t in toks):
            start = k
            break
    if start is None:
        raise ValueError("Could not find a numeric data block in this file.")
    n = len(_split(lines[start], delim))
    header = None
    for j in range(start - 1, -1, -1):  # nearest non-empty line above with same token count
        if lines[j].strip():
            t = _split(lines[j], delim)
            if len(t) == n and sum(_is_num(x) for x in t) < n / 2:
                header = j
            break
    skip = header if header is not None else start
    kw = dict(sep=delim if delim else r"\s+", engine="python", skiprows=skip,
              header=0 if header is not None else None, comment=None, skip_blank_lines=True)
    if decimal_comma:
        kw["decimal"] = ","
    df = pd.read_csv(io.StringIO("\n".join(lines)), **kw)
    if header is None:
        df.columns = [f"col{i + 1}" for i in range(df.shape[1])]
    return df


def read_any(name: str, raw: bytes, decimal_comma: bool = False) -> list[Dataset]:
    """Return one Dataset per table found in the file."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    base = clean_name(name)
    out: list[Dataset] = []

    if ext in ("xlsx", "xlsm", "xls", "ods"):
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        for sh, df in sheets.items():
            if df.dropna(how="all").empty:
                continue
            nm = base if len(sheets) == 1 else f"{base} [{sh}]"
            out.append(Dataset(nm, _postprocess(df)))
    elif ext == "json":
        obj = json.loads(_decode(raw))
        df = pd.json_normalize(obj) if isinstance(obj, list) else pd.DataFrame(obj)
        out.append(Dataset(base, _postprocess(df)))
    elif ext == "parquet":
        out.append(Dataset(base, _postprocess(pd.read_parquet(io.BytesIO(raw)))))
    elif ext == "feather":
        out.append(Dataset(base, _postprocess(pd.read_feather(io.BytesIO(raw)))))
    elif ext in ("npy", "npz"):
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        arrays = {k: arr[k] for k in arr.files} if ext == "npz" else {"data": arr}
        for k, a in arrays.items():
            a = np.atleast_2d(a)
            a = a.T if a.shape[0] < a.shape[1] else a
            df = pd.DataFrame(a, columns=[f"col{i + 1}" for i in range(a.shape[1])])
            out.append(Dataset(base if len(arrays) == 1 else f"{base} [{k}]", df))
    else:
        text = _decode(raw)
        lines = text.splitlines()
        kh = next((i for i, l in enumerate(lines[:300]) if l.startswith("Reading,")), None)
        if kh is not None:
            df, meta = _read_keithley(text, kh)
            out.append(Dataset(base, _postprocess(df), kind="keithley_buffer", meta=meta))
        else:
            df = _read_text_table(text, decimal_comma)
            kind = "iv_csv" if {"current", "voltage"} <= {c.lower() for c in df.columns} else "table"
            out.append(Dataset(base, _postprocess(df), kind=kind))

    for d in out:
        guess_columns(d)
        d.meta.update(parse_filename(d.name))
    return out


# --------------------------------------------------------------------------- guessing
def _unit_in_name(col: str) -> str | None:
    m = re.search(r"[\(\[]\s*([fpnuµm]?[AVs]|min|h)\s*[\)\]]", col)
    return m.group(1).replace("u", "µ") if m else None


def guess_columns(d: Dataset) -> None:
    cols = list(d.df.select_dtypes("number").columns)
    low = {c: c.lower() for c in cols}

    def pick(patterns, exclude=()):
        for p in patterns:
            for c in cols:
                if re.search(p, low[c]) and c not in exclude:
                    return c
        return None

    d.v_col = pick([r"^voltage", r"volt", r"^v\b", r"bias", r"potential", r"^e\b", r"^value$"])
    d.i_col = pick([r"^current", r"curr", r"^i\b", r"amp", r"^reading$"], exclude=(d.v_col,))
    d.t_col = pick([r"^time", r"relative time", r"\btime\b", r"^t\b", r"elapsed", r"seconds"],
                   exclude=(d.v_col, d.i_col))
    if d.v_col is None and len(cols) >= 2:
        d.v_col, d.i_col = cols[0], cols[1]
    for attr, unit_attr, default in (("v_col", "v_unit", "V"), ("i_col", "i_unit", "A"), ("t_col", "t_unit", "s")):
        c = getattr(d, attr)
        setattr(d, unit_attr, (_unit_in_name(c) if c else None) or default)


ANALYTE_FACTORS = {"aM": 1e-18, "fM": 1e-15, "pM": 1e-12, "nM": 1e-9, "uM": 1e-6, "µM": 1e-6}


def parse_filename(name: str) -> dict:
    """Pull metadata out of names like 'IV_002_10mM_NaCl_after_APTES', 'pH7_100mM_KCl',
    'BSA_100fM_cycle2', 'baseline_1'. Everything is editable in the app afterwards.
    Salt = mM / M ; analyte = aM … µM ; pH = 'pH7.4'."""
    meta = {"sample": "", "conc_mM": np.nan, "electrolyte": "", "condition": "", "pH": np.nan,
            "analyte": "", "analyte_M": np.nan, "role": "sample", "x_value": np.nan}
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mM|M)(?![a-zA-Z])", name)
    if m:
        meta["conc_mM"] = float(m.group(1)) * (1e3 if m.group(2) == "M" else 1)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(aM|fM|pM|nM|uM|µM)(?![a-zA-Z])", name)
    if m:
        meta["analyte_M"] = float(m.group(1)) * ANALYTE_FACTORS[m.group(2)]
    m = re.search(r"pH[_\- ]?(\d+(?:[.p]\d+)?)", name, re.I)
    if m:
        meta["pH"] = float(m.group(1).replace("p", "."))
    m = re.search(r"(?:IV|pore|sample|chip|mem(?:brane)?)[_\- ]?(\d+)", name, re.I)
    if m:
        meta["sample"] = f"#{m.group(1)}"
    m = re.search(r"(NaCl|KCl|LiCl|CsCl|MgCl2|CaCl2|PBS)", name, re.I)
    if m:
        meta["electrolyte"] = m.group(1)
    m = re.search(r"(BSA|H-?FABP|HSA|Hb|IgG|tau|p-?tau\d*|Abeta\d*|NfL|GFAP|alpha-?syn|exosome|EV)", name, re.I)
    if m:
        meta["analyte"] = m.group(1)
    m = re.search(r"(after|before|post|pre)[_\- ]?([A-Za-z0-9]+)", name, re.I)
    if m:
        meta["condition"] = f"{m.group(1).lower()} {m.group(2)}"
    elif re.search(r"clean", name, re.I):
        meta["condition"] = "cleaning"
    elif re.search(r"etch", name, re.I):
        meta["condition"] = "etching"
    m = re.search(r"(cycle|run|rep(?:eat)?)[_\- ]?(\d+)", name, re.I)
    if m and not meta["condition"]:
        meta["condition"] = f"{m.group(1).lower()} {m.group(2)}"
    if re.search(r"baseline|blank|buffer[_\- ]?only|(?<![\d.])0\s*[afpnu]?M(?![a-zA-Z])", name, re.I):
        meta["role"] = "baseline"
    return meta


def to_si(series: pd.Series, unit: str) -> np.ndarray:
    return series.to_numpy(dtype=float) * UNIT_FACTORS.get(unit, 1.0)

# ====================================================================================================
# nanoplot/analysis.py (inlined)
# ====================================================================================================
# """ICR / IV analysis helpers. All inputs in SI (V, A, s)."""

import numpy as np
import pandas as pd

# Approximate bulk conductivities at 25 °C (S/m). Edit in the app if you measured your own.
CONDUCTIVITY_S_PER_M = {
    ("NaCl", 1.0): 0.01185, ("NaCl", 10.0): 0.1185, ("NaCl", 100.0): 1.067, ("NaCl", 1000.0): 8.58,
    ("KCl", 1.0): 0.0147, ("KCl", 10.0): 0.1413, ("KCl", 100.0): 1.289, ("KCl", 1000.0): 11.18,
}


def assign_cycles(v: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Cycle index increments each time V crosses zero going upward (0 -> +Vmax -> 0 -> -Vmax -> 0)."""
    v = np.asarray(v, float)
    up = np.zeros_like(v, dtype=bool)
    up[1:] = (v[:-1] < -tol) & (v[1:] >= -tol)
    return np.cumsum(up)


def sweep_direction(v: np.ndarray) -> np.ndarray:
    d = np.sign(np.gradient(np.asarray(v, float)))
    return np.where(d >= 0, "forward", "reverse")


def mean_iv(v, i, cycles=None, decimals: int = 4) -> pd.DataFrame:
    """Average current at each set voltage (over cycles and sweep directions)."""
    df = pd.DataFrame({"V": np.round(np.asarray(v, float), decimals), "I": np.asarray(i, float)})
    if cycles is not None:
        df["cycle"] = cycles
    df = df.dropna()
    df["V"] = df["V"].where(df["V"].abs() > 10 ** -decimals, 0.0)
    g = df.groupby("V")["I"]
    return pd.DataFrame({"V": g.mean().index, "I": g.mean().values, "I_std": g.std().fillna(0).values,
                         "n": g.size().values})


def _interp_at(miv: pd.DataFrame, v0: float) -> float:
    s = miv.sort_values("V")
    if v0 < s["V"].min() - 1e-9 or v0 > s["V"].max() + 1e-9:
        return np.nan
    return float(np.interp(v0, s["V"], s["I"]))


def rectification_curve(v, i, definition: str = "-/+", decimals: int = 4) -> pd.DataFrame:
    """RR(|V|) for every voltage magnitude available on both polarities."""
    miv = mean_iv(v, i, decimals=decimals)
    mags = np.unique(np.abs(miv["V"][miv["V"] > 0]))
    rows = []
    for m in mags:
        ip, im = _interp_at(miv, m), _interp_at(miv, -m)
        rr = abs(im / ip) if definition == "-/+" else abs(ip / im)
        rows.append({"|V| (V)": m, "I(+V) (A)": ip, "I(-V) (A)": im, "RR": rr})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["log10 RR"] = np.log10(out["RR"])
    return out


def rr_per_cycle(v, i, vmag: float, definition: str = "-/+", decimals: int = 4) -> pd.DataFrame:
    cyc = assign_cycles(v)
    rows = []
    for c in np.unique(cyc):
        m = cyc == c
        miv = mean_iv(np.asarray(v)[m], np.asarray(i)[m], decimals=decimals)
        ip, im = _interp_at(miv, vmag), _interp_at(miv, -vmag)
        if np.isfinite(ip) and np.isfinite(im) and ip != 0 and im != 0:
            rows.append({"cycle": int(c), "I+": ip, "I-": im,
                         "RR": abs(im / ip) if definition == "-/+" else abs(ip / im)})
    return pd.DataFrame(rows)


def conductance(v, i, vmin: float, vmax: float) -> float:
    """Slope (S) of a linear fit of I vs V for vmin <= V <= vmax."""
    v, i = np.asarray(v, float), np.asarray(i, float)
    m = (v >= vmin) & (v <= vmax) & np.isfinite(i)
    if m.sum() < 3:
        return np.nan
    return float(np.polyfit(v[m], i[m], 1)[0])


def differential_conductance(v, i, decimals: int = 4) -> pd.DataFrame:
    miv = mean_iv(v, i, decimals=decimals).sort_values("V")
    g = np.gradient(miv["I"].to_numpy(), miv["V"].to_numpy())
    return pd.DataFrame({"V": miv["V"].to_numpy(), "dI/dV (S)": g})


def hysteresis_area(v, i) -> pd.DataFrame:
    """|∮ I dV| per cycle (W). Large values = memristive / capacitive loops."""
    v, i = np.asarray(v, float), np.asarray(i, float)
    cyc = assign_cycles(v)
    rows = []
    for c in np.unique(cyc):
        m = cyc == c
        if m.sum() > 10 and np.ptp(v[m]) > 0:
            rows.append({"cycle": int(c), "loop area (W)": abs(np.trapezoid(i[m], v[m]))})
    return pd.DataFrame(rows)


def summarise_iv(v, i, vmag: float, definition: str, g_window: float, decimals: int = 4) -> dict:
    curve = rectification_curve(v, i, definition, decimals)
    row = curve.iloc[(curve["|V| (V)"] - vmag).abs().argsort()[:1]] if not curve.empty else None
    per = rr_per_cycle(v, i, vmag, definition, decimals)
    hyst = hysteresis_area(v, i)
    ip = float(row["I(+V) (A)"].iloc[0]) if row is not None else np.nan
    im = float(row["I(-V) (A)"].iloc[0]) if row is not None else np.nan
    if len(per):
        lr = np.log10(np.abs(per["I+"] / per["I-"]))
        icr_c = np.maximum(np.abs(per["I+"] / per["I-"]), np.abs(per["I-"] / per["I+"]))
    else:
        lr = icr_c = pd.Series(dtype=float)
    return {
        "log10|I+/I-|": float(np.log10(abs(ip / im))) if im else np.nan,
        "log10 sd (cycles)": float(lr.std()) if len(lr) > 1 else np.nan,
        "ICR (>=1)": float(max(abs(ip / im), abs(im / ip))) if im and ip else np.nan,
        "ICR sd (cycles)": float(icr_c.std()) if len(icr_c) > 1 else np.nan,
        "|V| used (V)": float(row["|V| (V)"].iloc[0]) if row is not None else np.nan,
        "I(+V) (A)": float(row["I(+V) (A)"].iloc[0]) if row is not None else np.nan,
        "I(-V) (A)": float(row["I(-V) (A)"].iloc[0]) if row is not None else np.nan,
        "RR": float(row["RR"].iloc[0]) if row is not None else np.nan,
        "RR std (cycles)": float(per["RR"].std()) if len(per) > 1 else np.nan,
        "n cycles": int(len(per)),
        "G low-bias (S)": conductance(v, i, -g_window, g_window),
        "G+ (S)": conductance(v, i, vmag * 0.5, vmag),
        "G- (S)": conductance(v, i, -vmag, -vmag * 0.5),
        "loop area (W)": float(hyst["loop area (W)"].mean()) if len(hyst) else np.nan,
    }


def tip_diameter_conical(G: float, kappa: float, L: float, D: float, access: bool = True) -> float:
    """Tip diameter d (m) of a conical pore from its conductance G (S).
    R = 4L/(π κ d D) [+ 1/(2 κ d) tip access resistance]  ->  d = (4L/(πD) + ½)/(κ R)."""
    if not (G and kappa and L and D) or G <= 0:
        return np.nan
    R = 1.0 / G
    return (4 * L / (np.pi * D) + (0.5 if access else 0.0)) / (kappa * R)


# --------------------------------------------------------------------------- time traces
def envelope_downsample(t, y, max_points: int = 20000):
    """Min/max decimation so long traces plot fast without hiding spikes."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    n = len(t)
    if n <= max_points:
        return t, y
    k = int(np.ceil(n / (max_points / 2)))
    m = n // k * k
    tb, yb = t[:m].reshape(-1, k), y[:m].reshape(-1, k)
    imin, imax = np.nanargmin(np.where(np.isnan(yb), np.inf, yb), 1), np.nanargmax(np.where(np.isnan(yb), -np.inf, yb), 1)
    rows = np.arange(len(tb))
    first = np.minimum(imin, imax)
    second = np.maximum(imin, imax)
    tt = np.column_stack([tb[rows, first], tb[rows, second]]).ravel()
    yy = np.column_stack([yb[rows, first], yb[rows, second]]).ravel()
    return tt, yy


def setpoint_segments(t, v, i, decimals: int = 2, min_points: int = 5) -> pd.DataFrame:
    """Group consecutive samples at the same (rounded) applied voltage."""
    df = pd.DataFrame({"t": t, "V": np.round(v, decimals), "I": i}).dropna()
    seg = (df["V"].diff() != 0).cumsum()
    g = df.groupby(seg)
    out = pd.DataFrame({"V set (V)": g["V"].first(), "t start (s)": g["t"].first(), "t end (s)": g["t"].last(),
                        "mean I (A)": g["I"].mean(), "std I (A)": g["I"].std(), "n": g.size()})
    return out[out["n"] >= min_points].reset_index(drop=True)


def breakthrough_time(t, i, k: float = 10.0, baseline_frac: float = 0.1, window: int = 25,
                      sustain: int = 20, abs_threshold: float | None = None) -> float:
    """First time the median-smoothed |I| stays above threshold for `sustain` consecutive samples.
    Threshold = abs_threshold (A) if given, else k x median |I| over the first `baseline_frac` of the trace."""
    t = np.asarray(t, float)
    s = pd.Series(np.abs(np.asarray(i, float))).rolling(window, center=True, min_periods=1).median().to_numpy()
    n0 = max(window, int(len(s) * baseline_frac))
    thr = abs_threshold if abs_threshold else k * np.nanmedian(s[:n0])
    above = s > thr
    above[:n0] = False
    run = np.convolve(above.astype(int), np.ones(sustain, int), "valid")
    idx = np.flatnonzero(run == sustain)
    return float(t[idx[0]]) if len(idx) else np.nan


# --------------------------------------------------------------------------- Afrin thesis conductance model
E_CHARGE = 1.602176634e-19
N_A = 6.02214076e23


def conical_conductance(rt, rb, L, kappa, n=1, sigma=0.0, c_mM=100.0):
    """Afrin thesis Eqs. 3.4–3.7 (conical pore with surface conductance and Dukhin-corrected access):
    Gm = n [1/(Gb+Gs) + Ra,t + Ra,b]^-1,  Gb = κπ rt rb / L,
    Gs = κ (rb-rt)/ln(rb/rt) · π|σ|/(L e c),  Ra,i = 1/(κ r_i) · 1/(4 + Du_i),  Du_i = |σ|/(e c r_i).
    SI units: radii/L in m, κ in S/m, σ in C/m², c in mM (= mol/m³)."""
    c = c_mM * N_A  # m^-3
    s = abs(sigma)
    gb = kappa * np.pi * rt * rb / L
    gs = kappa * (rb - rt) / np.log(rb / rt) * np.pi * s / (L * E_CHARGE * c) if s > 0 and rb > rt else 0.0
    du_t, du_b = s / (E_CHARGE * c * rt), s / (E_CHARGE * c * rb)
    ra_t = 1 / (kappa * rt) / (4 + du_t)
    ra_b = 1 / (kappa * rb) / (4 + du_b)
    return n / (1 / (gb + gs) + ra_t + ra_b)


def tip_radius_from_G(G, rb, L, kappa, n=1, sigma=0.0, c_mM=100.0):
    """Invert conical_conductance for the tip radius (m)."""
    from scipy.optimize import brentq
    if not (np.isfinite(G) and G > 0):
        return np.nan
    f = lambda rt: conical_conductance(rt, rb, L, kappa, n, sigma, c_mM) - G
    lo, hi = 1e-11, rb * 0.999
    try:
        if f(lo) * f(hi) > 0:
            return np.nan
        return brentq(f, lo, hi, xtol=1e-13)
    except ValueError:
        return np.nan


# --------------------------------------------------------------------------- sensing (Afrin Ch. 6)
def current_at(v, i, v0: float, decimals: int = 4) -> tuple[float, float]:
    """Mean current at bias v0 over all cycles and sweep directions, and its cycle-to-cycle std."""
    miv = mean_iv(v, i, decimals=decimals)
    val = _interp_at(miv, v0)
    cyc = assign_cycles(v)
    per = []
    for c in np.unique(cyc):
        m = cyc == c
        if m.sum() > 5:
            per.append(_interp_at(mean_iv(np.asarray(v)[m], np.asarray(i)[m], decimals=decimals), v0))
    per = np.array([p for p in per if np.isfinite(p)])
    return val, (float(per.std(ddof=1)) if len(per) > 1 else np.nan)


def response(I, I0, definition: str = "(I0-I)/I0") -> float:
    if definition == "(I0-I)/I0":
        return (I0 - I) / I0
    if definition == "(I-I0)/I0":
        return (I - I0) / I0
    return abs(I - I0) / abs(I0)


def _langmuir(logc, ymax, logk):
    c, k = 10.0 ** logc, 10.0 ** logk
    return ymax * c / (k + c)


def _hill(logc, y0, ymax, logk, n):
    return y0 + (ymax - y0) / (1 + 10.0 ** (n * (logk - logc)))


def _loglin(logc, a, b):
    return a + b * logc


FIT_MODELS = {
    "Langmuir  y = ymax·C/(K_D + C)": (_langmuir, ["ymax", "log10 K_D"]),
    "Hill / sigmoidal  y = y0 + (ymax−y0)/(1+(K/C)^n)": (_hill, ["y0", "ymax", "log10 K", "n"]),
    "Log-linear  y = a + b·log10(C)": (_loglin, ["a", "b"]),
}


def fit_isotherm(c, y, model: str, sigma=None):
    """Fit in log10(C). Returns dict with params, errors, R², callable."""
    from scipy.optimize import curve_fit
    c, y = np.asarray(c, float), np.asarray(y, float)
    m = np.isfinite(c) & np.isfinite(y) & (c > 0)
    if sigma is not None:
        sigma = np.asarray(sigma, float)[m]
        sigma = None if not np.all(np.isfinite(sigma) & (sigma > 0)) else sigma
    x, y = np.log10(c[m]), y[m]
    f, names = FIT_MODELS[model]
    if len(x) < len(names) + 1:
        return None
    if f is _langmuir:
        p0 = [y.max() * 1.05, np.median(x)]
    elif f is _hill:
        p0 = [y.min(), y.max(), np.median(x), 0.3]
    else:
        p0 = [y.mean(), 0.01]
    try:
        p, cov = curve_fit(f, x, y, p0=p0, sigma=sigma, maxfev=20000)
    except Exception:
        return None
    resid = y - f(x, *p)
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2) if len(y) > 2 else np.nan
    err = np.sqrt(np.diag(cov)) if np.all(np.isfinite(cov)) else np.full(len(p), np.nan)
    return {"model": model, "params": dict(zip(names, p)), "errors": dict(zip(names, err)), "R2": r2,
            "f": lambda cc: f(np.log10(cc), *p), "logc_range": (x.min(), x.max())}


def lod_concentration(fit, y_lod, c_lowest=None, y_lowest=None):
    """Concentration LOD two ways: inversion of the fitted curve (Afrin Eq. 6.4) and the
    linear extrapolation from the lowest calibration point (Eq. 6.5)."""
    from scipy.optimize import brentq
    out = {"C_LOD fit (M)": np.nan, "C_LOD extrapolated (M)": np.nan}
    if c_lowest and y_lowest:
        out["C_LOD extrapolated (M)"] = c_lowest * y_lod / y_lowest
    if fit is not None:
        g = lambda lc: fit["f"](10.0 ** lc) - y_lod
        lo, hi = fit["logc_range"][0] - 6, fit["logc_range"][1]
        try:
            if g(lo) * g(hi) < 0:
                out["C_LOD fit (M)"] = 10 ** brentq(g, lo, hi)
        except ValueError:
            pass
    return out


def per_cycle_metrics(v, i, vmag: float, g_window: float = 0.1, decimals: int = 4) -> pd.DataFrame:
    """G(low bias), signed log10(I+/I-) and currents at ±vmag for every cycle: useful for following
    cleaning/wetting cycles (e.g. 100 sweeps in DI water after etching) or drift."""
    v, i = np.asarray(v, float), np.asarray(i, float)
    ok = np.isfinite(v) & np.isfinite(i)
    v, i = v[ok], i[ok]
    cyc = assign_cycles(v)
    rows = []
    for c in np.unique(cyc):
        m = cyc == c
        if m.sum() < 10 or v[m].min() > -0.5 * vmag or v[m].max() < 0.5 * vmag:
            continue
        miv = mean_iv(v[m], i[m], decimals=decimals)
        ip, im = _interp_at(miv, vmag), _interp_at(miv, -vmag)
        rows.append({"cycle": int(c), "G low-bias (S)": conductance(v[m], i[m], -g_window, g_window),
                     "I(+V) (A)": ip, "I(-V) (A)": im,
                     "log10|I+/I-|": np.log10(abs(ip / im)) if ip and im and np.isfinite(ip * im) else np.nan})
    return pd.DataFrame(rows)


# ====================================================================================================
# nanoplot/plotting.py (inlined)
# ====================================================================================================
# """Matplotlib styling + figure builders for publication-quality output."""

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
    "Okabe-Ito (colour-blind safe)": ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442"],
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
    zero_style: str = "thin grey"   # or "dashed black" (Origin / Afrin-thesis look)
    legend_ncol: int = 1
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
    max_ticks: int = 5
    spine_offset: float = 0.0       # pt; >0 detaches open axes slightly (clean look)
    x_margin: float = 0.02


# One-click looks. Every field can still be changed in the sidebar afterwards.
LOOKS = {
    "Clean (open axes, recommended)": dict(full_box=False, mirror_ticks=False, tick_dir="out", minor_ticks=False,
                                           grid=False, zero_lines=False, legend_frame=False, axes_width=0.6,
                                           line_width=1.2, spine_offset=3.0, max_ticks=5),
    "Boxed (classic journal)": dict(full_box=True, mirror_ticks=True, tick_dir="in", minor_ticks=True, grid=False,
                                    zero_lines=False, legend_frame=False, axes_width=0.8, line_width=1.2,
                                    spine_offset=0.0, max_ticks=6),
    "Origin-like (box + dashed zero lines)": dict(full_box=True, mirror_ticks=True, tick_dir="in", minor_ticks=True,
                                                  grid=False, zero_lines=True, zero_style="dashed black",
                                                  legend_frame=False, axes_width=1.0, line_width=1.5,
                                                  spine_offset=0.0, max_ticks=6),
    "Light grid": dict(full_box=False, mirror_ticks=False, tick_dir="out", minor_ticks=False, grid=True,
                       zero_lines=False, legend_frame=False, axes_width=0.6, line_width=1.2, spine_offset=0.0,
                       max_ticks=6),
    "Presentation (bold, large)": dict(full_box=False, mirror_ticks=False, tick_dir="out", minor_ticks=False,
                                       grid=False, zero_lines=False, legend_frame=False, axes_width=1.2,
                                       line_width=2.2, spine_offset=4.0, max_ticks=5, font_size=14, legend_fs=12,
                                       marker_size=6),
}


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
        "axes.grid": s.grid, "grid.linewidth": 0.4, "grid.alpha": 0.35, "grid.color": "0.6", "axes.axisbelow": True,
        "axes.xmargin": s.x_margin, "axes.ymargin": 0.04,
        "axes.labelpad": 3.0, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "legend.handlelength": 1.4, "legend.handletextpad": 0.5, "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.4, "legend.columnspacing": 1.0,
        "errorbar.capsize": 2, "patch.linewidth": 0.6, "hatch.linewidth": 0.5,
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


def _n_legend(ax):
    return len([l for l in ax.get_legend_handles_labels()[1] if l and not l.startswith("_")])


def finish_ax(ax, s: Style, xlabel="", ylabel="", xlim=None, ylim=None, xlog=False, ylog=False,
              zero=True, legend=True, panel_label=None, legend_title=None):
    from matplotlib.ticker import MaxNLocator
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    if not xlog:
        ax.xaxis.set_major_locator(MaxNLocator(s.max_ticks, steps=[1, 2, 2.5, 5, 10]))
    if not ylog:
        ax.yaxis.set_major_locator(MaxNLocator(s.max_ticks, steps=[1, 2, 2.5, 5, 10]))
    if s.minor_ticks:
        if not xlog:
            ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        if not ylog:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    else:
        if xlog:
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        if ylog:
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
    if xlim and None not in xlim:
        ax.set_xlim(*xlim)
    if ylim and None not in ylim:
        ax.set_ylim(*ylim)
    if zero and s.zero_lines:
        zk = dict(color="black", lw=0.8, ls=(0, (4, 3))) if s.zero_style == "dashed black" else dict(color="0.7", lw=0.5)
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if not ylog and y0 < 0 < y1:
            ax.axhline(0, zorder=0.5, **zk)
        if not xlog and x0 < 0 < x1:
            ax.axvline(0, zorder=0.5, **zk)
    if not s.full_box and s.spine_offset:
        for side in ("left", "bottom"):
            ax.spines[side].set_position(("outward", s.spine_offset))
    n = _n_legend(ax)
    if legend and s.legend and n:
        kw = dict(ncol=s.legend_ncol, title=legend_title or None, frameon=s.legend_frame,
                  edgecolor="black" if s.legend_frame else None, fancybox=False)
        loc = s.legend_loc
        if loc == "auto":
            loc = "outside right" if n > 8 else "best"
        if loc == "outside right":
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), **kw)
        elif loc == "below":
            kw["ncol"] = max(s.legend_ncol, min(n, 3))
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), **kw)
        elif loc == "above":
            kw["ncol"] = max(s.legend_ncol, min(n, 4))
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), **kw)
        else:
            ax.legend(loc=loc, **kw)
    lbl = panel_label if panel_label is not None else s.panel_label
    if lbl:
        ax.annotate(lbl, xy=(0, 1), xycoords="axes fraction", xytext=(-3.2 * s.font_size, 3),
                    textcoords="offset points", ha="left", va="bottom",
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

# ====================================================================================================
# nanoplot/etch.py (inlined)
# ====================================================================================================
# """Etch-current (conductometric etching) traces: clean-up, event detection, pore growth."""

import numpy as np
import pandas as pd



def clean_trace(t, v, i, bias_frac: float = 0.5, despike: bool = True, window: int = 11, n_sigma: float = 6.0):
    """Return a cleaned DataFrame (t, V, I, G):
    * drops NaN / instrument-overflow samples (already NaN after loading)
    * drops samples where the bias is off (|V| < bias_frac·|V_set|, V_set = median of the biased samples)
    * optional Hampel despiking (replaces isolated outliers by the rolling median)."""
    df = pd.DataFrame({"t": np.asarray(t, float), "V": np.asarray(v, float), "I": np.asarray(i, float)}).dropna()
    if df.empty:
        return df.assign(G=[]), np.nan, 0
    biased = df["V"].abs() > 1e-3
    v_set = float(np.median(df.loc[biased, "V"])) if biased.any() else np.nan
    n0 = len(df)
    if np.isfinite(v_set):
        df = df[df["V"].abs() >= bias_frac * abs(v_set)]
    n_spikes = 0
    if despike and len(df) > window:
        med = df["I"].rolling(window, center=True, min_periods=1).median()
        mad = (df["I"] - med).abs().rolling(window, center=True, min_periods=1).median() * 1.4826
        spikes = (df["I"] - med).abs() > n_sigma * mad.clip(lower=1e-15)
        # keep genuine steps: a spike is an isolated point, not a sustained change
        spikes &= ~(spikes.shift(1, fill_value=False) & spikes.shift(-1, fill_value=False))
        n_spikes = int(spikes.sum())
        df.loc[spikes, "I"] = med[spikes]
    df["G"] = df["I"] / df["V"]
    return df.reset_index(drop=True), v_set, n0 - len(df)


def etch_events(df: pd.DataFrame, k: float = 10.0, abs_threshold: float | None = None, stop_frac: float = 0.2) -> dict:
    """Breakthrough (sustained rise above k×baseline) and stop (first sustained fall below
    stop_frac × peak after the peak, e.g. stop/neutralising solution added)."""
    out = {"V set (V)": np.nan, "baseline I (A)": np.nan, "baseline G (S)": np.nan, "t breakthrough (s)": np.nan,
           "t peak (s)": np.nan, "I peak (A)": np.nan, "G peak (S)": np.nan, "t stop (s)": np.nan,
           "breakthrough→stop (s)": np.nan, "G before stop (S)": np.nan, "mean dG/dt after bt (S/s)": np.nan,
           "total duration (s)": np.nan}
    if len(df) < 30:
        return out
    t, i, g = df["t"].to_numpy(), df["I"].to_numpy(), df["G"].to_numpy()
    n0 = max(25, len(df) // 10)
    out["V set (V)"] = float(np.median(df["V"]))
    out["baseline I (A)"] = float(np.median(i[:n0]))
    out["baseline G (S)"] = float(np.median(g[:n0]))
    out["total duration (s)"] = float(t[-1] - t[0])
    tb = breakthrough_time(t, i, k, abs_threshold=abs_threshold)
    out["t breakthrough (s)"] = tb
    sgn = np.sign(out["V set (V)"]) or 1.0
    sm = pd.Series(i * sgn).rolling(25, center=True, min_periods=1).median().to_numpy()
    ipk = int(np.nanargmax(sm))
    out["t peak (s)"], out["I peak (A)"] = float(t[ipk]), float(sm[ipk] * sgn)
    out["G peak (S)"] = float(sm[ipk] * sgn / out["V set (V)"])
    after = np.flatnonzero(sm[ipk:] < stop_frac * sm[ipk])
    if len(after):
        js = ipk + after[0]
        out["t stop (s)"] = float(t[js])
        pre = slice(max(0, js - 20), max(1, js - 2))
        out["G before stop (S)"] = float(np.median(g[pre]))
    if np.isfinite(tb):
        end = out["t stop (s)"] if np.isfinite(out["t stop (s)"]) else t[-1]
        out["breakthrough→stop (s)"] = float(end - tb)
        m = (t >= tb) & (t <= end)
        if m.sum() > 5:
            out["mean dG/dt after bt (S/s)"] = float(np.polyfit(t[m], g[m], 1)[0])
    return out


def tip_growth(df: pd.DataFrame, t_from: float, t_to: float, rb: float, L: float, kappa: float, n: int = 1,
               every: int = 10) -> pd.DataFrame:
    """Tip diameter vs time from G(t) between breakthrough and stop, via the Afrin conical model (σ = 0:
    in concentrated etchant surface conduction is negligible)."""
    m = (df["t"] >= t_from) & (df["t"] <= t_to)
    sub = df[m].iloc[::max(1, every)]
    gs = sub["G"].rolling(5, center=True, min_periods=1).median()
    d = [2 * tip_radius_from_G(g, rb, L, kappa, n) for g in gs]
    return pd.DataFrame({"t (s)": sub["t"].to_numpy(), "G (S)": gs.to_numpy(), "d_tip (m)": d})

# ====================================================================================================
# nanoplot/insights.py (inlined)
# ====================================================================================================
# """Rule-based comparison insights from the IV summary table and etch events.
# 
# Every statement is computed from the numbers in the table; interpretations are worded as
# "consistent with" and list the assumption they rest on. Nothing here is a fitted model.
# """

import numpy as np
import pandas as pd


OHMIC_LOG = 0.03          # |log10 RR| below this ≈ no rectification (RR within ~7 % of 1)
NOISY_LOG_SD = 0.05       # cycle-to-cycle sd of log10 RR above this = unstable
LOOP_FRAC = 0.05          # hysteresis loop area / (Vmax·Imax) above this = noticeable hysteresis

# Afrin PhD thesis reference values (signed log10(I+/I-), mean ± SEM, N = 3), Fig. 6.2
AFRIN_REF = {"native SiO2": (-0.13, 0.10), "APTES / aminosilane": (0.98, 0.03), "antibody": (-1.26, 0.04)}


def debye_nm(c_mM: float, z: int = 1) -> float:
    """Debye length (nm) of a z:z electrolyte at 25 °C."""
    return 0.304 / np.sqrt(c_mM / 1000.0) / z if c_mM and c_mM > 0 else np.nan


def _fmt_c(c):
    return "?" if not np.isfinite(c) else (f"{c / 1000:g} M" if c >= 1000 else f"{c:g} mM")


def _g(G):
    """Format a conductance with a sensible SI prefix."""
    if not np.isfinite(G):
        return "n/a"
    for f, u in ((1e-6, "µS"), (1e-9, "nS"), (1e-12, "pS")):
        if abs(G) >= f:
            return f"{G / f:.3g} {u}"
    return f"{G:.3g} S"


def _pct(a, b):
    return 100.0 * (a - b) / abs(b) if b else np.nan


def _direction(lr):
    if not np.isfinite(lr):
        return "undetermined"
    if abs(lr) < OHMIC_LOG:
        return "essentially ohmic (no rectification)"
    return "|I(−V)| > |I(+V)|" if lr < 0 else "|I(+V)| > |I(−V)|"


def _cond_rank(cond: str) -> int:
    """Order processing steps sensibly: etched/native < APTES < crosslinker < antibody < analyte."""
    c = str(cond).lower()
    for k, kw in enumerate(["etch", "native", "clean", "plasma", "aptes", "aptms", "silan", "amin",
                            "malei", "glutar", "crosslink", "linker", "antibod", "ab", "protein", "bsa", "fabp"]):
        if kw in c:
            return k
    return 99


def iv_insights(summ: pd.DataFrame, vmag: float, compare_afrin: bool = False) -> list[tuple[str, list[str]]]:
    s = summ.copy()
    for c in ("sample", "condition", "electrolyte"):
        s[c] = s[c].fillna("").astype(str)
    s["lr"] = s["log10|I+/I-|"]
    out = []

    # ---------------------------------------------------------------- 1. per-measurement
    b = []
    for _, r in s.iterrows():
        icr = r.get("ICR (>=1)", np.nan)
        b.append(f"**{r['label']}**: log₁₀(I₊/I₋) = {r['lr']:+.3f}"
                 + (f" ± {r['log10 sd (cycles)']:.3f}" if np.isfinite(r.get("log10 sd (cycles)", np.nan)) else "")
                 + f" (ICR = {icr:.2f}), {_direction(r['lr'])}; G(low bias) = {_g(r['G low-bias (S)'])}.")
    out.append((f"Each measurement (at ±{vmag:g} V)", b))

    # ---------------------------------------------------------------- 2. before / after per sample
    b = []
    for (smp, c, el), g in s.groupby(["sample", "conc_mM", "electrolyte"], dropna=False):
        if g["condition"].nunique() < 2:
            continue
        g = g.assign(_rk=g["condition"].map(_cond_rank)).sort_values("_rk")
        rows = list(g.itertuples())
        for a, z in zip(rows[:-1], rows[1:]):
            dlr = z.lr - a.lr
            gch = _pct(g.loc[z.Index, "G low-bias (S)"], g.loc[a.Index, "G low-bias (S)"])
            ip_ch = _pct(abs(g.loc[z.Index, "I(+V) (A)"]), abs(g.loc[a.Index, "I(+V) (A)"]))
            im_ch = _pct(abs(g.loc[z.Index, "I(-V) (A)"]), abs(g.loc[a.Index, "I(-V) (A)"]))
            line = (f"**Sample {smp or '?'}, {_fmt_c(c)} {el}: {a.condition} → {z.condition}.** "
                    f"log₁₀(I₊/I₋) {a.lr:+.3f} → {z.lr:+.3f} (Δ = {dlr:+.3f}). "
                    f"Low-bias G {gch:+.0f} %; |I(+{vmag:g} V)| {ip_ch:+.0f} %, |I(−{vmag:g} V)| {im_ch:+.0f} %.")
            if np.sign(a.lr) != np.sign(z.lr) and min(abs(a.lr), abs(z.lr)) >= OHMIC_LOG:
                line += (" **Rectification direction inverted**, which is what a sign reversal of the pore-wall charge "
                         "produces in a conical pore (e.g. deprotonated silanols → protonated amines after APTES at neutral pH). "
                         "This assumes the pore orientation and electrode polarity were the same for both measurements.")
            elif abs(z.lr) < OHMIC_LOG <= abs(a.lr):
                line += " Rectification essentially vanished, consistent with the wall charge being neutralised or screened."
            elif abs(z.lr) > abs(a.lr) and np.sign(a.lr) == np.sign(z.lr):
                line += " Rectification strengthened with the same direction, consistent with a higher wall charge of the same sign or a narrower tip."
            elif np.sign(a.lr) == np.sign(z.lr):
                line += " Rectification weakened with the same direction, consistent with partial charge compensation."
            if np.isfinite(gch) and gch < -10:
                line += (" The conductance drop is consistent with a narrower tip from the added layer and/or lower surface "
                         "conductance. A 1 M measurement after the step would separate the two (surface conduction is screened at 1 M).")
            b.append(line)
    if b:
        out.append(("Before vs after each surface step (same pore, same salt)", b))

    # ---------------------------------------------------------------- 3. salt dependence
    b = []
    for (smp, cond, el), g in s.groupby(["sample", "condition", "electrolyte"], dropna=False):
        g = g.dropna(subset=["conc_mM"]).sort_values("conc_mM")
        if g["conc_mM"].nunique() < 2:
            continue
        lo, hi = g.iloc[0], g.iloc[-1]
        k_lo = CONDUCTIVITY_S_PER_M.get((el, float(lo.conc_mM)))
        k_hi = CONDUCTIVITY_S_PER_M.get((el, float(hi.conc_mM)))
        line = (f"**Sample {smp or '?'}, {cond or 'n/a'}:** log₁₀(I₊/I₋) {lo.lr:+.3f} at {_fmt_c(lo.conc_mM)} "
                f"vs {hi.lr:+.3f} at {_fmt_c(hi.conc_mM)}. Debye length ≈ {debye_nm(lo.conc_mM):.2g} nm vs {debye_nm(hi.conc_mM):.2g} nm. ")
        if abs(hi.lr) < OHMIC_LOG <= abs(lo.lr):
            line += ("Rectification only appears at low salt, as expected when the double layer is no longer screened. "
                     "The high-salt curve is ohmic, so it is the right one for geometry (tip diameter). ")
        g_ratio = lo["G low-bias (S)"] / hi["G low-bias (S)"]
        if k_lo and k_hi:
            k_ratio = k_lo / k_hi
            ex = g_ratio / k_ratio
            line += (f"G({_fmt_c(lo.conc_mM)})/G({_fmt_c(hi.conc_mM)}) = {g_ratio:.3g}, vs a bulk-conductivity ratio of {k_ratio:.3g} "
                     f"(**{ex:.1f}×** higher than bulk scaling)")
            line += (": excess conductance at low salt, consistent with surface conduction along the charged walls."
                     if ex > 1.3 else ": close to bulk scaling, so surface conduction is minor.")
        else:
            line += f"G ratio low/high salt = {g_ratio:.3g} (add κ values for this electrolyte to compare with bulk)."
        b.append(line)
    if b:
        out.append(("Salt-concentration dependence", b))

    # ---------------------------------------------------------------- 4. pore-to-pore reproducibility
    b = []
    for (cond, c, el), g in s.groupby(["condition", "conc_mM", "electrolyte"], dropna=False):
        if g["sample"].nunique() < 2:
            continue
        lr, G = g["lr"], g["G low-bias (S)"]
        b.append(f"**{cond or 'n/a'}, {_fmt_c(c)} {el}** ({g['sample'].nunique()} pores): log₁₀(I₊/I₋) = {lr.mean():+.3f} ± {lr.std():.3f} "
                 f"(range {lr.min():+.3f} … {lr.max():+.3f}); G = {_g(G.mean())} ± {_g(G.std())} "
                 f"(CV {100 * G.std() / G.mean():.0f} %)."
                 + (" Same rectification direction in all pores." if (np.sign(lr[lr.abs() >= OHMIC_LOG]).nunique() <= 1)
                    else " **Pores disagree in rectification direction.** Check pore orientation in the cell."))
    if b:
        b.append("Pore-to-pore spread in G mostly reflects tip-size differences. Compare signed log RR rather than raw currents "
                 "when pooling pores, or normalise each pore to its own pre-step measurement.")
        out.append(("Pore-to-pore reproducibility", b))

    # ---------------------------------------------------------------- 5. data quality
    b = []
    for _, r in s.iterrows():
        flags = []
        if r.get("n cycles", 0) < 3:
            flags.append(f"only {int(r.get('n cycles', 0))} full cycle(s); record ≥3 cycles or repeat sweeps to quote an error bar (Afrin reported N = 3 repeats)")
        if np.isfinite(r.get("log10 sd (cycles)", np.nan)) and r["log10 sd (cycles)"] > NOISY_LOG_SD:
            flags.append(f"cycle-to-cycle sd of log RR = {r['log10 sd (cycles)']:.3f} (unstable; the pore may still be wetting or equilibrating)")
        imax = max(abs(r.get("I(+V) (A)", np.nan)), abs(r.get("I(-V) (A)", np.nan)))
        if np.isfinite(r.get("loop area (W)", np.nan)) and imax > 0:
            frac = r["loop area (W)"] / (2 * vmag * imax)
            if frac > LOOP_FRAC:
                flags.append(f"hysteresis loop ≈ {100 * frac:.0f} % of the V·I box (capacitive/slow ion redistribution; try a slower sweep or check the first cycle)")
        if flags:
            b.append(f"**{r['label']}**: " + "; ".join(flags) + ".")
    if b:
        out.append(("Data-quality flags", b))

    # ---------------------------------------------------------------- 6. literature context
    if compare_afrin:
        b = [f"{k}: {v[0]:+.2f} ± {v[1]:.2f}" for k, v in AFRIN_REF.items()]
        b = ["Afrin PhD thesis, Fig. 6.2 (signed log₁₀ rectification, multi-pore SiO₂ membrane, N = 3): " + "; ".join(b) + "."]
        mine = s.groupby(["condition", "conc_mM", "electrolyte"], dropna=False)["lr"].agg(["mean", "std", "count"])
        for (cond, c, el), r in mine.iterrows():
            tag = ", ".join(x for x in (cond or "n/a", _fmt_c(c) if np.isfinite(c) else "", el or "") if x)
            b.append(f"Yours, **{tag}**: {r['mean']:+.3f}"
                     + (f" ± {r['std']:.3f} (sd)" if r["count"] > 1 else "") + f" (n = {int(r['count'])} pore(s)).")
        b.append("Compare signs and trends, not magnitudes: Afrin's values come from multi-pore membranes with different tip sizes, "
                 "voltage range and electrolyte, all of which change |log RR|.")
        out.append(("Context: Afrin thesis reference values", b))
    return out


def etch_insights(ev: pd.DataFrame) -> list[tuple[str, list[str]]]:
    if ev is None or ev.empty:
        return []
    b = []
    for _, r in ev.iterrows():
        line = f"**{r['label']}**: bias {r['V set (V)']:.3g} V, baseline {r['baseline I (A)'] * 1e9:.3g} nA"
        if np.isfinite(r["t breakthrough (s)"]):
            line += f"; breakthrough at {r['t breakthrough (s)']:.0f} s ({r['t breakthrough (s)'] / 60:.1f} min)"
        if np.isfinite(r["t stop (s)"]):
            line += (f"; etch stopped at {r['t stop (s)']:.0f} s, i.e. {r['breakthrough→stop (s)']:.0f} s of post-breakthrough widening; "
                     f"final G ≈ {_g(r['G before stop (S)'])}")
        if np.isfinite(r["mean dG/dt after bt (S/s)"]):
            line += f"; mean dG/dt after breakthrough {r['mean dG/dt after bt (S/s)'] * 1e9:.3g} nS/s"
        b.append(line + ".")
    if len(ev) > 1:
        tb = ev["t breakthrough (s)"].dropna()
        gf = ev["G before stop (S)"].dropna()
        if len(tb) > 1:
            b.append(f"Breakthrough times differ by {tb.max() - tb.min():.0f} s ({100 * (tb.max() - tb.min()) / tb.mean():.0f} % of the mean). "
                     "Because the cone opens at a fixed bulk etch rate, this mostly reflects membrane-thickness or etchant-activity differences "
                     "(Afrin notes that stored HF loses activity).")
        if len(gf) > 1:
            b.append(f"Final conductance spread {gf.min() * 1e6:.3g}–{gf.max() * 1e6:.3g} µS ({100 * gf.std() / gf.mean():.0f} % CV). "
                     "Stopping at a fixed conductance rather than a fixed time would make tip sizes more reproducible.")
    return [("Etching", b)]
import types as _types
_ns = _types.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith('__')})
an = et = ins = pl = _ns  # module-style access used below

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
look = st.sidebar.selectbox("Look", list(pl.LOOKS), 0, help="One-click style. Fine-tune below.")
L = {**pl.Style().__dict__, **pl.LOOKS[look]}
k_ = "_" + str(list(pl.LOOKS).index(look))  # widget keys per look so its defaults apply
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
    S.font_size = st.slider("Font size (pt)", 5.0, 18.0, float(L["font_size"]), 0.5, key="fs" + k_)
    S.line_width = st.slider("Data line width", 0.3, 4.0, float(L["line_width"]), 0.1, key="lw" + k_)
    S.marker_size = st.slider("Marker size", 1.0, 10.0, float(L["marker_size"]), 0.5, key="ms" + k_)
    S.axes_width = st.slider("Axes/tick width", 0.3, 2.0, float(L["axes_width"]), 0.1, key="aw" + k_)
with st.sidebar.expander("Axes & legend"):
    S.tick_dir = st.radio("Tick direction", ["in", "out", "inout"], ["in", "out", "inout"].index(L["tick_dir"]),
                          horizontal=True, key="td" + k_)
    S.full_box = st.checkbox("Closed box (all four spines)", L["full_box"], key="fb" + k_)
    S.mirror_ticks = st.checkbox("Ticks on all sides", L["mirror_ticks"], key="mt" + k_)
    S.minor_ticks = st.checkbox("Minor ticks", L["minor_ticks"], key="mn" + k_)
    S.max_ticks = st.slider("Max major ticks per axis", 3, 10, int(L["max_ticks"]), key="mx" + k_)
    S.spine_offset = st.slider("Detach open axes (pt)", 0.0, 8.0, float(L["spine_offset"]), 0.5, key="so" + k_)
    S.grid = st.checkbox("Grid", L["grid"], key="gr" + k_)
    S.zero_lines = st.checkbox("Lines at x=0, y=0", L["zero_lines"], key="zl" + k_)
    S.zero_style = L.get("zero_style", "thin grey")
    S.legend = st.checkbox("Legend", True)
    S.legend_loc = st.selectbox("Legend position", ["auto", "best", "outside right", "below", "above", "upper left",
                                                    "upper right", "lower left", "lower right", "center left",
                                                    "center right", "upper center", "lower center"],
                                help="auto = inside if ≤8 entries, otherwise outside on the right")
    S.legend_ncol = st.number_input("Legend columns", 1, 6, 1)
    S.legend_frame = st.checkbox("Legend frame", L["legend_frame"], key="lf" + k_)
    S.legend_fs = st.slider("Legend font (pt)", 4.0, 16.0, float(L["legend_fs"]), 0.5, key="lfs" + k_)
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

def fmt_molar(c):
    for f, u in ((1, "M"), (1e-3, "mM"), (1e-6, "µM"), (1e-9, "nM"), (1e-12, "pM"), (1e-15, "fM"), (1e-18, "aM")):
        if c >= f * 0.999:
            return f"{c / f:g} {u}"
    return f"{c:g} M"


def default_label(d):
    m = d.meta
    parts = [m.get("sample", "")]
    if pd.notna(m.get("conc_mM")):
        c = m["conc_mM"]
        parts.append(f"{c / 1000:g} M" if c >= 1000 else f"{c:g} mM")
    parts.append(m.get("condition", ""))
    if m.get("role") == "baseline":
        parts.append("baseline" + (f" {re.search(r'(\d+)$', d.name).group(1)}" if re.search(r'(\d+)$', d.name) else ""))
    elif pd.notna(m.get("analyte_M")):
        parts.append(f"{m.get('analyte', '')} {fmt_molar(m['analyte_M'])}".strip())
    elif m.get("pH") == m.get("pH"):
        parts.append(f"pH {m['pH']:g}")
    lab = ", ".join(p for p in parts if p)
    if not lab and d.kind == "keithley_buffer" and d.meta.get("Base Time"):
        m_ = re.search(r"(\d{1,2}:\d{2})", d.meta["Base Time"])
        lab = f"Etch run {m_.group(1)}" if m_ else ""
    return lab or d.name


for d in datasets:
    st.session_state.meta.setdefault(d.name, {
        "include": True, "label": default_label(d), "sample": d.meta.get("sample", ""),
        "conc_mM": d.meta.get("conc_mM", np.nan), "electrolyte": d.meta.get("electrolyte", ""),
        "condition": d.meta.get("condition", ""), "pH": d.meta.get("pH", np.nan),
        "analyte": d.meta.get("analyte", ""), "analyte_M": d.meta.get("analyte_M", np.nan),
        "role": d.meta.get("role", "sample"), "colour": "", "order": len(st.session_state.meta)})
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
    lab = META.loc[name, "label"] or name
    if (META["label"] == lab).sum() > 1:  # keep selector options unique
        lab = f"{lab} [{name}]"
    return lab


def style_maps(names, color_by, ls_by, marker_by="none"):
    """Return {name: (colour, linestyle, marker)}."""
    def key(n, by):
        if by == "file":
            return n
        if by == "none":
            return None
        return META.loc[n, by]

    ckeys = list(dict.fromkeys(key(n, color_by) for n in names))
    if color_by in ("conc_mM", "analyte_M", "pH"):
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


GROUP_OPTS = {"file": "each file", "conc_mM": "salt concentration", "condition": "condition",
              "sample": "sample", "electrolyte": "electrolyte", "none": "nothing",
              "analyte_M": "analyte concentration", "pH": "pH", "role": "baseline / sample"}


def show_and_download(fig, basename: str, key: str, extra_csv: pd.DataFrame | None = None):
    st.image(pl.preview_png(fig), width=min(1000, int(S.width_mm * 6)))
    c1, c2, c3 = st.columns([1, 1, 1])
    fmt = c1.selectbox("Format", ["pdf", "svg", "png", "tiff", "eps"], key=f"{key}_fmt", label_visibility="collapsed")
    c2.download_button(f"⬇ Figure ({fmt.upper()})", pl.fig_bytes(fig, fmt, S), f"{basename}.{fmt}",
                       key=f"{key}_dl", width="stretch")
    if extra_csv is not None:
        c3.download_button("⬇ Plotted data (CSV)", extra_csv.to_csv(index=False).encode(), f"{basename}_data.csv",
                           key=f"{key}_csv", width="stretch")
    pl.plt.close(fig)


def axis_text(label, default, key):
    return st.text_input(label, default, key=key, help="Matplotlib mathtext works, e.g. $I$ (nA), $\\mu$S, $V_{bias}$")


# =============================================================================== tabs
tabs = st.tabs(["📂 Data", "〰️ IV curves", "↔️ Rectification & conductance", "📈 Summary plots",
                "⚗️ Etch & cleaning", "🧪 Sensing ΔI/I₀", "💡 Insights", "🧩 Any X–Y plot"])

# ------------------------------------------------------------------------------- DATA
with tabs[0]:
    st.subheader("Files & labels")
    st.caption("Edit labels / concentrations / conditions here – they drive legends, colours, summary plots and insights. "
               "`order` controls legend order. Leave colour blank to use the palette. For sensing, set `analyte (M)` "
               "(e.g. 1e-15 for 1 fM) and mark buffer-only runs as `baseline`. Filenames like `BSA_10fM.csv` / `baseline_1.csv` are parsed automatically.")
    edited = st.data_editor(
        META.reset_index(names="file"), hide_index=True, width="stretch", key="meta_editor",
        disabled=["file"],
        column_config={
            "include": st.column_config.CheckboxColumn("use"),
            "conc_mM": st.column_config.NumberColumn("conc (mM)", format="%.4g"),
            "colour": st.column_config.TextColumn("colour (hex)"),
            "order": st.column_config.NumberColumn("order", step=1),
            "analyte_M": st.column_config.NumberColumn("analyte (M)", format="%.3g"),
            "role": st.column_config.SelectboxColumn("role", options=["sample", "baseline"]),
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
                        ax.fill_between(miv["V"], y - e, y + e, color=col, alpha=0.15, lw=0, zorder=1)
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
            ploty = st.selectbox("Plot", ["RR vs |V|", "log10 RR vs |V|", "signed log10(I₊/I₋) vs |V| (Afrin)",
                                          "dI/dV vs V (differential conductance)",
                                          "I/V vs V (chord conductance)"], key="rr_plot")
            ylog = st.checkbox("Log y-axis", False, key="rr_ylog")
            c1, c2 = st.columns(2)
            color_by = c1.selectbox("Colour by", list(GROUP_OPTS), 0, format_func=GROUP_OPTS.get, key="rr_c")
            ls_by = c2.selectbox("Line style by", list(GROUP_OPTS), 5, format_func=GROUP_OPTS.get, key="rr_ls")
            markers = st.checkbox("Markers", False, key="rr_mk")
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
                if ploty.startswith("signed"):
                    rc = an.rectification_curve(v, i, "+/-")
                    rc = rc[rc["|V| (V)"] > 0.02]
                    ax.plot(rc["|V| (V)"], rc["log10 RR"], label=legend_label(n), **kw)
                    export.append(rc.assign(file=n))
                elif ploty.startswith(("RR", "log10")):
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
            elif ploty.startswith("signed"):
                xl_d, yl_d, zero = "|Voltage| (V)", r"log$_{10}$($I_+/I_-$)", True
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
            rows.append({"file": n, "label": legend_label(n), **{k: META.loc[n, k] for k in ("sample", "conc_mM", "electrolyte", "condition", "pH", "analyte", "analyte_M", "role")}, **r})
        summ = pd.DataFrame(rows)
        st.session_state["summary"] = summ
        st.session_state["summary_vmag"] = vmag
        show = summ.copy()
        for c in ["G low-bias (S)", "G+ (S)", "G- (S)"]:
            show[c.replace("(S)", f"({gunit})")] = show.pop(c) * pl.COND_UNITS[gunit]
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in show.columns})
        st.download_button("Download summary CSV", summ.to_csv(index=False).encode(), "ICR_summary.csv")

        with st.expander("Tip diameter from conductance – full conical model (Afrin thesis Eqs. 3.4–3.7)"):
            st.markdown(r"$G_m = n\left[\dfrac{1}{G_b+G_s} + R_{a,t} + R_{a,b}\right]^{-1}$, "
                        r"$G_b=\kappa\pi r_t r_b/L$, $G_s=\kappa\dfrac{r_b-r_t}{\ln(r_b/r_t)}\dfrac{\pi|\sigma|}{Lec}$, "
                        r"$R_{a,i}=\dfrac{1}{\kappa r_i}\dfrac{1}{4+\mathrm{Du}_i}$, $\mathrm{Du}_i=|\sigma|/(ecr_i)$. "
                        "Solved numerically for $r_t$. Set σ = 0 for high-salt data. At low salt, σ matters: either use a "
                        "known σ or fit σ so the 10 mM and 1 M measurements give the same tip. κ defaults are approximate 25 °C literature "
                        "values (edit them).")
            c = st.columns(4)
            L = c[0].number_input("Pore length L (nm)", 1.0, 1e5, 1000.0, key="pm_L") * 1e-9
            D = c[1].number_input("Base diameter D (nm)", 1.0, 1e6, 500.0, key="pm_D") * 1e-9
            npores = c[2].number_input("Number of pores n", 1, 10_000_000, 1, key="pm_n")
            sigma = c[3].number_input("|σ| (mC/m²)", 0.0, 1000.0, 0.0, key="pm_s") * 1e-3
            prow = []
            for _, r in summ.iterrows():
                kappa = an.CONDUCTIVITY_S_PER_M.get((r["electrolyte"], float(r["conc_mM"])) if pd.notna(r["conc_mM"]) else None, np.nan)
                prow.append({"file": r["file"], "electrolyte": r["electrolyte"], "conc_mM": r["conc_mM"],
                             "kappa (S/m)": kappa, "G low-bias (S)": r["G low-bias (S)"]})
            pt = st.data_editor(pd.DataFrame(prow), hide_index=True, width="stretch", key="pore_ed",
                                disabled=["file", "G low-bias (S)"])
            pt["tip d, σ=0 (nm)"] = [2e9 * an.tip_radius_from_G(g, D / 2, L, k, npores, 0.0, c) for g, k, c in
                                      zip(pt["G low-bias (S)"], pt["kappa (S/m)"], pt["conc_mM"])]
            if sigma > 0:
                pt["tip d, with σ (nm)"] = [2e9 * an.tip_radius_from_G(g, D / 2, L, k, npores, sigma, c) for g, k, c in
                                            zip(pt["G low-bias (S)"], pt["kappa (S/m)"], pt["conc_mM"])]
            pt["simple model d (nm)"] = [an.tip_diameter_conical(g / npores, k, L, D) * 1e9 for g, k in zip(pt["G low-bias (S)"], pt["kappa (S/m)"])]
            st.dataframe(pt, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4g") for c in pt.columns if c != "file"})
            st.session_state["pore_table"] = pt

# ------------------------------------------------------------------------------- SUMMARY
with tabs[3]:
    summ = st.session_state.get("summary")
    if summ is None or summ.empty:
        st.info("Open the 'Rectification & conductance' tab once to compute the summary table.")
    else:
        left, right = st.columns([1, 2.2])
        metrics = ["log10|I+/I-|", "ICR (>=1)", "RR", "G low-bias (S)", "G+ (S)", "G- (S)", "I(+V) (A)", "I(-V) (A)", "loop area (W)"]
        with left:
            metric = st.selectbox("y metric", metrics, key="sm_m")
            xaxis = st.selectbox("x axis", ["conc_mM", "condition", "sample", "label"],
                                 format_func={"conc_mM": "concentration (log)", "condition": "condition", "sample": "sample", "label": "file label"}.get, key="sm_x")
            series = st.selectbox("Separate series by", ["sample + condition", "condition", "sample", "electrolyte", "conc_mM", "none"], key="sm_s")
            kind = st.radio("Plot as", ["points + lines", "points", "bars"], horizontal=True, key="sm_k")
            errs = st.radio("Error bars (cycle-to-cycle)", ["SEM", "sd", "none"], horizontal=True, key="sm_e",
                            help="Afrin used SEM of N = 3 repeats. Here N = number of full cycles in each file.")
            gunit = st.selectbox("Conductance / current unit scale", ["SI", "nano (nS / nA)", "micro (µS / µA)", "pico (pS / pA)"], 1, key="sm_u")
            ylog = st.checkbox("Log y", False, key="sm_ylog")
            ref1 = st.checkbox("Reference line (RR = 1 / log RR = 0)", metric in ("RR", "ICR (>=1)", "log10|I+/I-|"), key="sm_ref")
            S.panel_label = st.text_input("Panel label", "", key="sm_panel")
        fac = {"SI": 1, "nano (nS / nA)": 1e9, "micro (µS / µA)": 1e6, "pico (pS / pA)": 1e12}[gunit]
        pre = {"SI": "", "nano (nS / nA)": "n", "micro (µS / µA)": "µ", "pico (pS / pA)": "p"}[gunit]
        unitlab = {"RR": "", "loop area (W)": ""}.get(metric, None)
        ylab_def = {"log10|I+/I-|": r"log$_{10}$($I_+/I_-$)", "ICR (>=1)": "Ion current rectification",
                    "RR": "Rectification ratio", "G low-bias (S)": f"Conductance ({pre}S)", "G+ (S)": f"$G_+$ ({pre}S)",
                    "G- (S)": f"$G_-$ ({pre}S)", "I(+V) (A)": f"$I(+V)$ ({pre}A)", "I(-V) (A)": f"$I(-V)$ ({pre}A)",
                    "loop area (W)": "Hysteresis loop area (W)"}[metric]
        with right:
            d = summ.copy()
            d["sample + condition"] = (d["sample"].astype(str) + " " + d["condition"].astype(str)).str.strip()
            unitless = ("RR", "loop area (W)", "log10|I+/I-|", "ICR (>=1)")
            y = d[metric] * (fac if metric not in unitless else 1)
            if metric.startswith("I(-"):
                y = y.abs()
            d["_y"] = y
            err_col = {"RR": "RR std (cycles)", "log10|I+/I-|": "log10 sd (cycles)", "ICR (>=1)": "ICR sd (cycles)"}.get(metric)
            d["_e"] = d[err_col] if (err_col and errs != "none") else np.nan
            if err_col and errs == "SEM":
                d["_e"] = d["_e"] / np.sqrt(d["n cycles"].clip(lower=1))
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
                ax.axhline(0 if metric == "log10|I+/I-|" else 1, color="0.5" if kind != "bars" else "black",
                           ls="--" if kind != "bars" else "-", lw=0.6, zorder=0)
            xl = axis_text("x label", "Concentration (mM)" if xaxis == "conc_mM" else "", "sm_xl")
            yl = axis_text("y label", ylab_def, "sm_yl")
            pl.finish_ax(ax, S, xl, yl, xlog=xaxis == "conc_mM", ylog=ylog, zero=False)
            if cats is not None:
                ax.xaxis.set_minor_locator(pl.plt.NullLocator())
            show_and_download(fig, f"summary_{metric.split()[0]}", "sm", d.drop(columns=["_y", "_e"]))

# ------------------------------------------------------------------------------- ETCH & CLEANING
with tabs[4]:
    st.subheader("Etch-current traces")
    st.caption("Current at constant bias during track etching (e.g. Keithley `defbuffer` files). Samples with the bias off "
               "and instrument overflow values are removed; isolated spikes can be replaced by the local median.")
    traces = included(lambda n: is_trace(n) and not is_sweep(n)) or included(is_trace)
    if not traces:
        st.info("No constant-bias time traces found.")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            sel = st.multiselect("Traces", traces, traces, format_func=legend_label, key="et_sel")
            yq = st.radio("Plot", ["Current", "Conductance I/V"], horizontal=True, key="et_y")
            tunit = st.selectbox("Time unit", ["s", "min", "h"], 1, key="et_tu")
            unit = st.selectbox("Current / conductance unit", ["auto", "nA / nS", "µA / µS", "pA / pS"], key="et_u")
            clean = st.checkbox("Drop bias-off samples", True, key="et_clean")
            despike = st.checkbox("Remove isolated spikes (Hampel filter)", True, key="et_spk")
            smooth = st.number_input("Rolling mean (points, 1 = raw)", 1, 10000, 1, key="et_sm")
            ylog = st.checkbox("Log y", False, key="et_ylog")
            offset = st.checkbox("Start each trace at t = 0", True, key="et_off")
            mark = st.checkbox("Mark breakthrough / peak / stop", False, key="et_mark")
            c1, c2 = st.columns(2)
            bt_k = c1.number_input("Breakthrough: k × baseline", 1.5, 1e6, 10.0, key="et_k",
                                   help="Median-smoothed |I| must stay above k × baseline (first 10 % of the trace) for 20 samples.")
            bt_abs = c2.number_input("…or absolute threshold (nA)", value=None, key="et_abs")
            stop_frac = st.slider("Stop = current falls below this fraction of the peak", 0.01, 0.9, 0.2, key="et_stop")
            hist = st.checkbox("Add histogram panel", False, key="et_h")
            trange = st.text_input("Time window (chosen unit), e.g. 5-15 (blank = all)", "", key="et_win")
            S.panel_label = st.text_input("Panel label", "", key="et_panel")
        tf = {"s": 1, "min": 60, "h": 3600}[tunit]
        prepared, events = {}, []
        for n in sel:
            v, i, t = arrays(n)
            if clean or despike:
                df, vset, ndrop = et.clean_trace(t, v if v is not None else np.ones_like(i), i,
                                                 bias_frac=0.5 if clean else 0.0, despike=despike)
            else:
                df = pd.DataFrame({"t": t, "V": v, "I": i}).dropna()
                df["G"] = df["I"] / df["V"].replace(0, np.nan)
            if offset and len(df):
                df["t"] = df["t"] - df["t"].iloc[0]
            prepared[n] = df
            ev = et.etch_events(df, bt_k, bt_abs * 1e-9 if bt_abs else None, stop_frac)
            events.append({"file": n, "label": legend_label(n), **ev})
        events = pd.DataFrame(events)
        st.session_state["etch_events"] = events
        with right:
            col_name = "I" if yq == "Current" else "G"
            allv = np.concatenate([prepared[n][col_name].to_numpy() for n in sel]) if sel else np.array([1e-9])
            if unit == "auto":
                u = pl.auto_unit(allv[np.isfinite(allv)], pl.CURRENT_UNITS)
                fac = pl.CURRENT_UNITS[u]
                ulab = u if col_name == "I" else u.replace("A", "S")
            else:
                ulab = unit.split(" / ")[0 if col_name == "I" else 1]
                fac = {"n": 1e9, "µ": 1e6, "p": 1e12}[ulab[0]]
            if hist:
                fig, (ax, axh) = pl.new_fig(S, 1, 2, sharey=True, gridspec_kw=dict(width_ratios=[4, 1], wspace=0.05))
            else:
                fig, ax = pl.new_fig(S)
            cols = style_maps(sel, "file", "none")
            export = []
            for n in sel:
                df = prepared[n]
                tt, yy = df["t"].to_numpy() / tf, df[col_name].to_numpy()
                if smooth > 1:
                    yy = pd.Series(yy).rolling(int(smooth), center=True, min_periods=1).mean().to_numpy()
                if trange.strip():
                    try:
                        a, b = [float(x) for x in trange.replace(" ", "").split("-", 1)]
                        m = (tt >= a) & (tt <= b)
                        tt, yy = tt[m], yy[m]
                    except ValueError:
                        st.warning("Time window format: start-end")
                y = yy * fac
                tp, yp = an.envelope_downsample(tt, np.abs(y) if ylog else y, 20000)
                ax.plot(tp, yp, color=cols[n][0], lw=S.line_width * 0.7, label=legend_label(n))
                if hist:
                    axh.hist(y[np.isfinite(y)], bins=150, orientation="horizontal", color=cols[n][0], alpha=0.6, density=True)
                if mark:
                    ev = events.set_index("file").loc[n]
                    for key_, ls_ in (("t breakthrough (s)", ":"), ("t peak (s)", "-."), ("t stop (s)", "--")):
                        if np.isfinite(ev[key_]):
                            ax.axvline(ev[key_] / tf, color=cols[n][0], ls=ls_, lw=0.7, alpha=0.8)
                export.append(pd.DataFrame({"file": n, f"t_{tunit}": tt, col_name + "_SI": yy}))
            if mark:
                st.caption("Markers: dotted = breakthrough, dash-dot = peak, dashed = stop.")
            xl = axis_text("x label", f"Time ({tunit})", "et_xl")
            yl = axis_text("y label", ("Current" if col_name == "I" else "Conductance") + f" ({ulab})", "et_yl")
            pl.finish_ax(ax, S, xl, yl, ylog=ylog, zero=False)
            if hist:
                axh.set_xlabel("Density")
                axh.tick_params(labelleft=False)
            show_and_download(fig, "etch_trace", "et", pd.concat(export) if export else None)
        show = events.drop(columns=["file"]).copy()
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4g") for c in show.columns if c != "label"})
        st.download_button("Download etch events CSV", events.to_csv(index=False).encode(), "etch_events.csv")

        with st.expander("Tip diameter growing after breakthrough (conical model, σ = 0)"):
            st.caption("Converts G(t) between breakthrough and stop into a tip diameter with Afrin Eq. 3.4. Needs the etchant "
                       "conductivity κ (in the cell, not bulk HF tables), the final base diameter and the membrane thickness. "
                       "Treat it as a trend, because κ and the base diameter also change during etching.")
            c = st.columns(4)
            kap = c[0].number_input("Etchant κ (S/m)", 0.001, 200.0, 10.0, key="tg_k")
            Lm = c[1].number_input("Thickness L (nm)", 10.0, 1e5, 1000.0, key="tg_L") * 1e-9
            Db = c[2].number_input("Base diameter D (nm)", 10.0, 1e6, 500.0, key="tg_D") * 1e-9
            npo = c[3].number_input("Pores n", 1, 10_000_000, 1, key="tg_n")
            if st.checkbox("Compute", False, key="tg_go"):
                fig, ax = pl.new_fig(S)
                exp = []
                for n in sel:
                    ev = events.set_index("file").loc[n]
                    if not np.isfinite(ev["t breakthrough (s)"]):
                        continue
                    end = ev["t stop (s)"] if np.isfinite(ev["t stop (s)"]) else prepared[n]["t"].iloc[-1]
                    tg = et.tip_growth(prepared[n], ev["t breakthrough (s)"], end, Db / 2, Lm, kap, npo)
                    ax.plot(tg["t (s)"] / tf, tg["d_tip (m)"] * 1e9, color=cols[n][0], label=legend_label(n))
                    exp.append(tg.assign(file=n))
                pl.finish_ax(ax, S, f"Time ({tunit})", "Tip diameter (nm)", zero=False)
                show_and_download(fig, "tip_growth", "tg", pd.concat(exp) if exp else None)

    st.divider()
    st.subheader("Cleaning / equilibration cycles")
    st.caption("Per-cycle conductance and rectification for multi-cycle IV files (e.g. the 100 sweeps in DI water used to "
               "clean pores after etching, or repeated sweeps before a measurement). Shows when the pore has stabilised.")
    sweeps = included(is_sweep)
    if not sweeps:
        st.info("No IV sweeps loaded.")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            ncyc = {n: int(an.assign_cycles(arrays(n)[0][np.isfinite(arrays(n)[0])]).max() + 1) for n in sweeps}
            default = [n for n in sweeps if "clean" in str(META.loc[n, "condition"]).lower()] or \
                      [n for n in sweeps if ncyc[n] >= 3] or sweeps[:1]
            sel = st.multiselect("IV files", sweeps, default, format_func=lambda n: f"{legend_label(n)} ({ncyc[n]} cycles)", key="cl_sel")
            vmx = max(float(np.nanmax(np.abs(arrays(n)[0]))) for n in sel) if sel else 1.0
            vm = st.number_input("|V| for currents / rectification (V)", 0.01, 10.0, round(vmx, 3), key="cl_v")
            met = st.selectbox("y metric", ["G low-bias (S)", "log10|I+/I-|", "I(+V) (A)", "I(-V) (A)"], key="cl_m")
            norm = st.checkbox("Normalise to last cycle", False, key="cl_n")
            S.panel_label = st.text_input("Panel label", "", key="cl_panel")
        with right:
            fig, ax = pl.new_fig(S)
            cols = style_maps(sel, "file", "none")
            exp, stab = [], []
            for n in sel:
                v, i, _ = arrays(n)
                pc = an.per_cycle_metrics(v, i, vm)
                if pc.empty:
                    continue
                y = pc[met].to_numpy(float)
                if met.startswith("I(-"):
                    y = np.abs(y)
                if met != "log10|I+/I-|":
                    y = y * (1e9 if not norm else 1)
                if norm and y[-1]:
                    y = y / y[-1]
                ax.plot(pc["cycle"] + 1, y, color=cols[n][0], marker="o", mfc="white", label=legend_label(n))
                exp.append(pc.assign(file=n))
                g = pc["G low-bias (S)"].to_numpy()
                k = max(2, len(g) // 5)
                drift = 100 * (g[-1] - g[-k]) / abs(g[-k]) if len(g) >= 4 and g[-k] else np.nan
                stab.append({"label": legend_label(n), "cycles": len(pc), "G first (S)": g[0], "G last (S)": g[-1],
                             "G change first→last (%)": 100 * (g[-1] - g[0]) / abs(g[0]) if g[0] else np.nan,
                             f"G drift over last {k} cycles (%)": drift,
                             "log RR first": pc["log10|I+/I-|"].iloc[0], "log RR last": pc["log10|I+/I-|"].iloc[-1]})
            ylab = {"G low-bias (S)": "Conductance (nS)", "log10|I+/I-|": r"log$_{10}$($I_+/I_-$)",
                    "I(+V) (A)": f"$I(+{vm:g}$ V) (nA)", "I(-V) (A)": f"$|I(-{vm:g}$ V)| (nA)"}[met]
            if norm:
                ylab = "Normalised to last cycle"
            xl = axis_text("x label", "Cycle", "cl_xl")
            yl = axis_text("y label", ylab, "cl_yl")
            pl.finish_ax(ax, S, xl, yl, zero=False)
            show_and_download(fig, "cleaning_cycles", "cl", pd.concat(exp) if exp else None)
        stab = pd.DataFrame(stab)
        st.session_state["cleaning"] = stab
        if not stab.empty:
            st.dataframe(stab, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4g") for c in stab.columns if c != "label"})

# ------------------------------------------------------------------------------- SENSING
with tabs[5]:
    st.subheader("Biosensing response ΔI/I₀ (Afrin thesis, Ch. 6)")
    st.caption("Set `analyte (M)` for each IV file and mark buffer-only runs as `baseline` in the Data tab (e.g. `HFABP_100fM.csv`, "
               "`baseline_1.csv` are parsed automatically). Response is read at one bias, usually the high-conductance side (Afrin: −0.6 V).")
    sweeps = included(is_sweep)
    if not sweeps:
        st.info("No IV sweeps loaded.")
    else:
        left, right = st.columns([1, 2.2])
        with left:
            base_def = [n for n in sweeps if META.loc[n, "role"] == "baseline"]
            bases = st.multiselect("Baseline (blank) file(s)", sweeps, base_def or sweeps[:1], format_func=legend_label, key="sn_b",
                                   help="With ≥2 baseline files, σ_I is their file-to-file std (as in Afrin Eq. 6.3); with one, the cycle-to-cycle std.")
            samp_def = [n for n in sweeps if n not in bases and pd.notna(META.loc[n, "analyte_M"]) and META.loc[n, "analyte_M"] > 0]
            samples = st.multiselect("Sample files", [n for n in sweeps if n not in bases], samp_def, format_func=legend_label, key="sn_s")
            v0 = st.number_input("Read current at bias (V)", -10.0, 10.0, -0.6, 0.05, key="sn_v")
            rdef = st.selectbox("Response", ["(I0-I)/I0", "(I-I0)/I0", "|I-I0|/|I0|"], key="sn_r",
                                help="Afrin Eq. 6.1 uses (I0 − I)/I0.")
            mode = st.radio("Plot", ["Calibration (vs concentration)", "Bars (selectivity / per file)"], key="sn_mode")
            model = st.selectbox("Fit model", ["none"] + list(an.FIT_MODELS), 2, key="sn_fit") if mode.startswith("Cal") else "none"
            names_ = [str(META.loc[n, "analyte"]) for n in samples if str(META.loc[n, "analyte"]) not in ("", "nan")]
            target = st.selectbox("Target analyte (fitted)", ["all"] + sorted(set(names_), key=names_.count, reverse=True),
                                  1 if names_ else 0, key="sn_tg")
            pct = st.checkbox("Show response in %", False, key="sn_pct")
            S.panel_label = st.text_input("Panel label", "", key="sn_panel")
        if not samples or not bases:
            st.info("Choose at least one baseline and one sample file.")
        else:
            bvals = [an.current_at(*arrays(b)[:2], v0) for b in bases]
            I0 = float(np.mean([b[0] for b in bvals]))
            sigI = float(np.std([b[0] for b in bvals], ddof=1)) if len(bvals) > 1 else bvals[0][1]
            rows = []
            for n in samples:
                I, sd = an.current_at(*arrays(n)[:2], v0)
                y = an.response(I, I0, rdef)
                rows.append({"file": n, "label": legend_label(n), "analyte": META.loc[n, "analyte"],
                             "analyte_M": META.loc[n, "analyte_M"], "I (A)": I, "y": y,
                             "y err (cycles)": abs(sd / I0) if np.isfinite(sd) else np.nan})
            res = pd.DataFrame(rows)
            scale = 100 if pct else 1
            fit = None
            with right:
                fig, ax = pl.new_fig(S)
                if mode.startswith("Cal"):
                    ok = res[res["analyte_M"] > 0].sort_values("analyte_M")
                    groups = list(ok.groupby("analyte", sort=False)) if ok["analyte"].astype(str).str.len().any() else [("", ok)]
                    cols = pl.colors_for(len(groups), S.palette)
                    for k, (an_name, g) in enumerate(groups):
                        ax.errorbar(g["analyte_M"], g["y"] * scale, yerr=g["y err (cycles)"] * scale, ls="none",
                                    marker=pl.MARKERS[k % 9], color=cols[k], mfc="white", mew=S.line_width, capsize=2,
                                    label=an_name or "data")
                    okf = ok if target == "all" else ok[ok["analyte"].astype(str) == target]
                    if model != "none" and len(okf) >= 3:
                        fit = an.fit_isotherm(okf["analyte_M"], okf["y"], model)
                        if fit:
                            cc = np.logspace(fit["logc_range"][0] - 0.5, fit["logc_range"][1] + 0.5, 300)
                            ax.plot(cc, fit["f"](cc) * scale, color=cols[0], lw=S.line_width, label="fit")
                    ylod = 3 * abs(sigI / I0) if np.isfinite(sigI) and I0 else np.nan
                    if np.isfinite(ylod):
                        ax.axhline(ylod * scale, color="0.4", ls="--", lw=0.7, label=r"3$\sigma$ blank")
                    xl = axis_text("x label", "Concentration (M)", "sn_xl")
                    yl = axis_text("y label", r"$\Delta I/I_0$" + (" (%)" if pct else ""), "sn_yl")
                    pl.finish_ax(ax, S, xl, yl, xlog=True, zero=False)
                else:
                    cols = pl.colors_for(len(res), S.palette)
                    ax.bar(range(len(res)), res["y"] * scale, yerr=res["y err (cycles)"] * scale, capsize=2,
                           color=[META.loc[n, "colour"] or cols[k] for k, n in enumerate(res["file"])],
                           edgecolor="black", linewidth=S.axes_width * 0.7)
                    ax.set_xticks(range(len(res)))
                    ax.set_xticklabels(res["label"], rotation=30, ha="right")
                    ax.axhline(0, color="black", lw=0.6)
                    xl = axis_text("x label", "", "sn_xl")
                    yl = axis_text("y label", r"$\Delta I/I_0$" + (" (%)" if pct else ""), "sn_yl")
                    pl.finish_ax(ax, S, xl, yl, zero=False)
                    ax.xaxis.set_minor_locator(pl.plt.NullLocator())
                show_and_download(fig, "sensing_response", "sn", res)
            st.markdown(f"**Baseline** I₀({v0:g} V) = {I0:.4g} A from {len(bases)} file(s); σ_I = {sigI:.3g} A "
                        f"→ y_LOD = 3σ_I/|I₀| = {3 * abs(sigI / I0):.3g}" if np.isfinite(sigI) else
                        f"**Baseline** I₀({v0:g} V) = {I0:.4g} A (no σ: add repeat baselines or more cycles for a LOD).")
            st.dataframe(res, hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4g") for c in ("analyte_M", "I (A)", "y", "y err (cycles)")})
            lod = {}
            if fit:
                st.markdown("**Fit:** " + ", ".join(f"{k} = {v:.4g} ± {fit['errors'][k]:.2g}" for k, v in fit["params"].items())
                            + f"; R² = {fit['R2']:.3f}")
            if np.isfinite(sigI) and mode.startswith("Cal"):
                ok = res[(res["analyte_M"] > 0) & (res["y"] > 0)].sort_values("analyte_M")
                if target != "all":
                    ok = ok[ok["analyte"].astype(str) == target]
                if len(ok):
                    lod = an.lod_concentration(fit, 3 * abs(sigI / I0), ok["analyte_M"].iloc[0], ok["y"].iloc[0])
                    fit_txt = (f"{lod['C_LOD fit (M)']:.3g} M" if np.isfinite(lod['C_LOD fit (M)']) else
                               "not reached (the fitted curve stays above y_LOD within 6 decades below the lowest point)")
                    st.markdown(f"**LOD (3σ):** from fit inversion {fit_txt}; "
                                f"linear extrapolation from lowest point (Afrin Eq. 6.5) {lod['C_LOD extrapolated (M)']:.3g} M. "
                                "Values below your lowest measured concentration are extrapolations.")
            st.session_state["sensing"] = dict(res=res, I0=I0, sigI=sigI, v0=v0, fit=fit, lod=lod, rdef=rdef, target=target)

# ------------------------------------------------------------------------------- INSIGHTS
with tabs[6]:
    st.subheader("Comparison insights")
    st.caption("Generated from the numbers in the other tabs (open the Rectification tab once). Each statement shows the values "
               "it rests on. Interpretations are physically motivated hypotheses to check, not conclusions.")
    summ = st.session_state.get("summary")
    afr = st.checkbox("Compare with Afrin thesis reference values (Fig. 6.2)", True, key="in_afr")
    sections = []
    if summ is not None and not summ.empty:
        sections += ins.iv_insights(summ, st.session_state.get("summary_vmag", 1.0), afr)
    ev = st.session_state.get("etch_events")
    if ev is not None and not ev.empty:
        sections += ins.etch_insights(ev)
    cl = st.session_state.get("cleaning")
    if cl is not None and not cl.empty:
        b = []
        for _, r in cl.iterrows():
            dcol = [c for c in cl.columns if c.startswith("G drift")][0]
            d = r[dcol]
            b.append(f"**{r['label']}** ({int(r['cycles'])} cycles): G changed {r['G change first→last (%)']:+.1f} % from first to last cycle; "
                     f"drift over the final cycles {d:+.1f} %"
                     + (" → stable." if np.isfinite(d) and abs(d) < 2 else " → still changing; run more cycles before measuring." if np.isfinite(d) else ".")
                     + f" log₁₀(I₊/I₋) {r['log RR first']:+.3f} → {r['log RR last']:+.3f}.")
        sections.append(("Cleaning / equilibration", b))
    sn = st.session_state.get("sensing")
    if sn:
        res = sn["res"]
        b = [f"Response {sn['rdef']} at {sn['v0']:g} V relative to I₀ = {sn['I0']:.3g} A."]
        if len(res):
            top = res.loc[res["y"].abs().idxmax()]
            b.append(f"Largest response: **{top['label']}**, y = {top['y']:+.3g}.")
            if np.isfinite(sn["sigI"]):
                ylod = 3 * abs(sn["sigI"] / sn["I0"])
                above = res[res["y"].abs() > ylod]
                b.append(f"{len(above)} of {len(res)} samples exceed the 3σ blank level (y_LOD = {ylod:.3g}).")
            tg = sn.get("target", "all")
            nont = res[(res["analyte"].astype(str) != "") & (res["analyte"].astype(str) != tg)] if tg != "all" else res.iloc[0:0]
            if len(nont):
                b.append("Non-target controls: " + "; ".join(f"{r['label']} y = {r['y']:+.3g}" for _, r in nont.iterrows())
                         + ". Selectivity holds if these stay below y_LOD while the target exceeds it at lower concentration.")
        if sn["fit"]:
            p = sn["fit"]["params"]
            b.append(f"Fit ({sn['fit']['model'].split()[0]}): R² = {sn['fit']['R2']:.3f}; " + ", ".join(f"{k} = {v:.3g}" for k, v in p.items()) + ".")
        if sn["lod"]:
            cf = sn['lod']['C_LOD fit (M)']
            b.append(f"LOD ≈ {(f'{cf:.3g} M' if np.isfinite(cf) else 'n/a')} (fit inversion) / {sn['lod']['C_LOD extrapolated (M)']:.3g} M (extrapolated from lowest point). "
                     "Afrin reported ≈ 0.4 aM for H-FABP with the extrapolation method; quote which method you used.")
        sections.append(("Sensing", b))
    if not sections:
        st.info("Load IV sweeps and/or etch traces and visit the analysis tabs first.")
    md = []
    for title, bullets in sections:
        st.markdown(f"#### {title}")
        st.markdown("\n".join(f"- {x}" for x in bullets))
        md.append(f"## {title}\n" + "\n".join(f"- {x}" for x in bullets))
    if md:
        st.download_button("Download insights (Markdown)", ("# NanoFig insights\n\n" + "\n\n".join(md)).encode(), "insights.md")

# ------------------------------------------------------------------------------- ANY XY
with tabs[7]:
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
