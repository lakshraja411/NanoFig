"""Universal loader: turns almost any tabular instrument file into a pandas DataFrame.

Supported out of the box
------------------------
* Elements/Nanion/"IV_Cyclic" style CSV exports (channel,current,...,voltage)
* Keithley 2400/2450/2600 buffer exports (metadata block, then "Reading,Unit,..." header)
* Any CSV / TSV / TXT / DAT / ASC (delimiter sniffed; comment and metadata lines skipped)
* Excel (.xlsx, .xls, .ods) - every sheet becomes its own dataset
* JSON, Parquet, Feather, NumPy (.npy/.npz)

The loader never assumes column names: it *guesses* voltage / current / time columns,
and the app lets you override every guess.
"""
from __future__ import annotations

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


def parse_filename(name: str) -> dict:
    """Pull sample id / concentration / condition out of names like
    'IV_002_10mM_NaCl_after_APTES'. Everything is editable in the app afterwards."""
    meta = {"sample": "", "conc_mM": np.nan, "electrolyte": "", "condition": ""}
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mM|uM|µM|nM|M)(?![a-zA-Z])", name)
    if m:
        val, u = float(m.group(1)), m.group(2)
        meta["conc_mM"] = val * {"M": 1e3, "mM": 1, "uM": 1e-3, "µM": 1e-3, "nM": 1e-6}[u]
    m = re.search(r"(?:IV|pore|sample|chip)[_\- ]?(\d+)", name, re.I)
    if m:
        meta["sample"] = f"#{m.group(1)}"
    m = re.search(r"(NaCl|KCl|LiCl|CsCl|MgCl2|CaCl2|PBS)", name, re.I)
    if m:
        meta["electrolyte"] = m.group(1)
    m = re.search(r"(after|before|post|pre)[_\- ]?([A-Za-z0-9]+)", name, re.I)
    if m:
        meta["condition"] = f"{m.group(1).lower()} {m.group(2)}"
    return meta


def to_si(series: pd.Series, unit: str) -> np.ndarray:
    return series.to_numpy(dtype=float) * UNIT_FACTORS.get(unit, 1.0)
