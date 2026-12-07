# Reproducing the Donut report

These are the scripts and recorded audit data behind [`reports/donut/`](../../reports/donut/).
They were run on USC CARC and are included **as run**, so they still contain the original CARC
paths (`/project2/...`, `/scratch1/...`). Change those paths to your own before running.

## Order

1. **`audit/audit.py`** reads the three completed Donut validation runs
   (`donut_paper_full_validation_v1`, `donut_paper_full_eps8_16_validation_v1`,
   `donut_paper_full_eps2_4_validation_v1`), checks file hashes, coverage, pixel bounds and
   provenance, and writes `audit.json`, `combined_attacks.csv` and `summary.csv`.
2. **`report/build_notebook.py`** generates the analysis notebook
   (`notebooks/05_attack_analysis.ipynb`) from the audit output.
3. **`report/execute_notebook.py`** runs that notebook and writes the figures, CSVs and
   `05_attack_analysis.html` into `reports/final/donut/` (published here as `reports/donut/`).

## What is included

| File | What it is |
|---|---|
| `audit/audit.py` | audit script described above |
| `audit/audit.json` | its audit output: run hashes, record counts and checks |
| `audit/combined_attacks.csv` | one row per attack (605 in total) |
| `audit/summary.csv` | success rate, SSIM, LPIPS and runtime by epsilon and dataset |
| `report/build_notebook.py` | builds the analysis notebook |
| `report/execute_notebook.py` | executes it and exports the HTML report |

## What is not included

The analysis reads only saved results. Re-running it end to end also needs the original run
folders (per-attack records and attacked images, in the two `kbali-donut` worktrees on CARC) and
the processed CORD and SROIE validation data. Those are large and stay on CARC. To regenerate
them, rerun the Donut attacks with the configs in `configs/donut_attack/` and the stages in
`src/stages/donut_attack.py`, then run the three steps above.

The numbers in `reports/donut/` can be checked against `audit/summary.csv` without CARC access.
