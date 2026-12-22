# NP-Hurdle-CP: Neyman–Pearson Event-Conditional Conformal Prediction for Zero-Inflated Time Series

Code, frozen live-API benchmark snapshots, experimental CSV outputs, LaTeX manuscript sources, and SHA-256 checksums accompanying the manuscript:

> **When Marginal Coverage Misses Rare Events: Neyman–Pearson Event-Conditional Conformal Prediction for Zero-Inflated Time Series**  
> Chunjie Yan, Jingjing Fan  
> *School of Information Engineering, Hebei University of Architecture; Hebei Key Laboratory of Smart City Perception and Intelligent Computing, Zhangjiakou, 075000, Hebei, China*  
> Submitted to *Neurocomputing*

- **GitHub Repository:** https://github.com/chunjieyan/np-hurdle-cp-zero-inflated
- **Zenodo Archive (v1.0.0):** https://doi.org/10.5281/zenodo.25509234

---

## Repository Structure

```text
.
├── src/                  # Python source code (fetchers, models, conformal wrappers, tests, plots/tables)
├── data/                 # Frozen compact snapshots: RainDaily, USGSQuakes, and CarParts
│   ├── car_parts/car_parts_dataset_without_missing_values.tsf
│   ├── quakes/quakes_daily.npz
│   └── rain/rain_daily.npz
├── results_pilot/        # Exploratory pilot outputs (CSVs, JSON, PNG)
├── results_gate/         # Gate-test outputs (CSVs, PNG)
├── results_phase2/       # Main multi-backbone outputs and manuscript figures
├── results_rev1/ ... results_rev8/, results_rev10/
│                         # Fair baselines, bootstraps, ablations, GRU-NB, and sensitivity outputs
├── paper/                # LaTeX sources (main.tex, supplementary.tex, refs.bib, tables/, figs/) & PDFs
├── SHA256SUMS.txt        # SHA-256 checksums for all tracked bundle files
├── LICENSE               # MIT License
└── README.md
```

---

## Data Sources

All five benchmarks are publicly accessible without authentication:

1. **CarParts** (2,674 × 51, monthly, discrete): included as `data/car_parts/car_parts_dataset_without_missing_values.tsf` (Monash Time Series Forecasting Repository: https://huggingface.co/datasets/Monash-University/monash_tsf).
2. **M5** (1,500 × 730, daily, discrete): reproduced via `src/fetch_m5.py` from https://huggingface.co/datasets/kashif/M5.
3. **USGSQuakes** (168 × 2,922, daily, discrete): frozen snapshot included as `data/quakes/quakes_daily.npz` (USGS FDSNWS API: https://earthquake.usgs.gov/fdsnws/event/1/query; fetcher: `src/fetch_quakes.py`).
4. **RainDaily** (150 × 2,557, daily, continuous mm/day): frozen snapshot included as `data/rain/rain_daily.npz` (Open-Meteo ERA5 API: https://archive-api.open-meteo.com/v1/archive; fetcher: `src/fetch_phase2_data.py`).
5. **SolarHourly** (137 × 4,392, hourly, continuous MW, simulated NREL 2006): reproduced via `src/fetch_phase2_data.py` from Monash `solar_10_minutes_dataset.zip` (https://huggingface.co/datasets/Monash-University/monash_tsf).

---

## Quick Verification & Reproduction

### Verify Integrity (SHA-256)

Linux / macOS:
```bash
sha256sum -c SHA256SUMS.txt
```

Windows (PowerShell):
```powershell
Get-Content SHA256SUMS.txt | ForEach-Object {
  $hash, $path = $_ -split '\s+', 2
  $actual = (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower()
  if ($actual -ne $hash.ToLower()) { Write-Error "Mismatch: $path" }
}
```

### Key Scripts

- **Zero-leakage unit tests:** `python src/test_phase2_leakage.py`
- **Main experiments (Phase 2):** `python src/phase2_runner.py`
- **Extended baselines & Event-Clock diagnostics:** `src/rev1_experiments.py`, `src/rev2_experiments.py`, `src/rev3_experiments.py`, `src/rev4_fast_gbdt.py`, `src/rev4_grunb_kexact.py`, `src/rev5_dense_boot_and_checks.py`, `src/rev5_gru_nb_3seed.py`, `src/rev6_gbdt_dense_and_ablations.py`, `src/rev6_neural_dense.py`, `src/rev7_env_baselines_and_checks.py`, `src/rev7_grunb_ext.py`, `src/rev8_experiments.py`, `src/rev10_rain_thresholds_strat.py`
- **Table & figure generation:** `src/plot_phase2.py`, `src/plot_fig5_usgs_hist.py`, `src/make_paper_tables.py`, `src/make_rev1_tables.py`–`src/make_rev8_tables.py`

> **Note:** Several experimental scripts define absolute output paths from the original Windows workstation (`OUT_DIR`). Update `OUT_DIR` (or run from a working copy with relative paths) if re-executing full training pipelines on a different machine.

---

## Citation

If you use this code or archived data, please cite:

```bibtex
@software{yan2026nphurdlecp,
  author  = {Yan, Chunjie and Fan, Jingjing},
  title   = {{NP-Hurdle-CP}: Code and Reproducibility Bundle for ``When Marginal Coverage Misses Rare Events: Neyman--Pearson Event-Conditional Conformal Prediction for Zero-Inflated Time Series''},
  year    = {2026},
  version = {v1.0.0},
  doi     = {10.5281/zenodo.25509234},
  url     = {https://github.com/chunjieyan/np-hurdle-cp-zero-inflated}
}
```

## License

This repository is released under the [MIT License](LICENSE). Third-party benchmark datasets remain subject to their original source terms.
