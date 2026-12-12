# NanoFig – nanopore figure studio

A Streamlit web app that turns raw nanopore electrical data into publication-ready figures
(PDF / SVG / EPS with editable text, PNG / TIFF at up to 1200 dpi). It is built for ion-current-rectification (ICR) work on conical
track-etched pores, but the *Any X–Y plot* tab handles any table.

## What it does

| Tab | What you get |
|---|---|
| **Data** | Auto-parsed files, an editable label/metadata table (sample, concentration, electrolyte, condition, colour, legend order), and per-file column and unit mapping |
| **IV curves** | Cyclic IVs: mean ± std band, all cycles, one cycle, or skip the first cycle. Normalised current (to I(±Vmax) or the ohmic line). Optional log\|I\| axis. Colour and line style can follow concentration, condition or sample |
| **Rectification & conductance** | RR(\|V\|) or log₁₀RR (either convention), dI/dV, chord conductance I/V. Summary table: RR at chosen V with cycle-to-cycle std, low-bias G, G₊/G₋, hysteresis loop area. Also a conical-pore tip-diameter estimate |
| **Summary plots** | RR / G / I vs concentration (log axis) or vs condition/sample, as points, lines or bars with error bars, e.g. before vs after APTES |
| **Time traces** | Long Keithley I–t recordings with min/max decimation, rolling mean, V(t) on a twin axis, current histogram, etching-breakthrough marker, and mean current per constant-voltage block |
| **Any X–Y plot** | Any column against any column, from any file: line, scatter, step, histogram, abs/log/derivative/cumulative transforms |

Global style (sidebar): journal size presets, font, font size, line widths, tick style, closed or open axes,
legend placement, colour-blind-safe palettes, DPI and transparency. Each plot also has an editable
axis label (mathtext is supported, e.g. `$I$ (nA)`), axis limits, a panel letter, and a CSV download of the plotted data.

## Supported files
* Your `IV_Cyclic_…` CSV exports (`channel,current,…,voltage`)
* Keithley 2450/2400/2600 `defbuffer` CSVs (metadata header; overflow values of 9.9e37 are removed)
* Any CSV / TSV / TXT / DAT / ASC (delimiter sniffed; comment and metadata lines skipped; decimal-comma option)
* Excel `.xlsx/.xls/.ods` (each sheet becomes a dataset), JSON, Parquet, Feather, NumPy `.npy/.npz`

Sample IDs, concentrations (`10mM`, `1M`, `500uM`), electrolytes and conditions (`after_APTES`) are read from
file names. Edit anything that is guessed wrong in the Data tab.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
When running locally, *More loading options → local folder* loads a whole measurement folder without uploading.

## Put it on the web (free)
1. Create a GitHub repo and push this folder (`app.py`, `nanoplot/`, `requirements.txt`, `packages.txt`, `.streamlit/`).
2. Go to <https://share.streamlit.io>, sign in with GitHub, click **New app**, pick the repo and `app.py`.
3. The app gets a URL like `https://<name>.streamlit.app`. Make the repo private if the data or code is unpublished.
   Uploaded files are processed in memory only and are not stored.

`packages.txt` installs Liberation Sans (metric-compatible with Arial) on Streamlit Cloud so the Arial setting renders correctly.

## Notes on the physics defaults
* **RR** uses the mean current over all cycles and both sweep directions at ±|V|. The convention is selectable
  (|I(−V)/I(+V)| or its inverse). Error bars are the std of per-cycle RR values.
* **Cycles** are split at each upward zero crossing of V (0 → +V → 0 → −V → 0).
* **Tip diameter** uses R = 4L/(πκdD) + 1/(2κd). Use high-salt data. The built-in κ values (NaCl, KCl at 1, 10, 100, 1000 mM)
  are approximate 25 °C literature values: replace them with your measured conductivities.
* **Breakthrough** is the first time the median-smoothed |I| stays above k × baseline (or an absolute threshold) for 20 samples.

## Extending
All loading is in `nanoplot/io.py`, analysis in `nanoplot/analysis.py`, and styling in `nanoplot/plotting.py`.
To add a plot, add a tab in `app.py`: call `pl.new_fig(S)`, draw on `ax`, then `pl.finish_ax(...)` and `show_and_download(...)`.
It then picks up every global style setting automatically.
