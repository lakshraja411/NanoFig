"""ICR / IV analysis helpers. All inputs in SI (V, A, s)."""
from __future__ import annotations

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
    return {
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
