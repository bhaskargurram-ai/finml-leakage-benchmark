# How much of financial machine learning is leakage?

Code, results and literature audit for the paper *"How much of financial machine learning is leakage? A critical survey, factorial benchmark and point-in-time walk-forward protocol"* by Bhaskar Gurram (Independent Researcher).

The study measures how much of the reported out-of-sample performance of machine-learning forecasts in finance comes from look-ahead leakage and test-set selection. Everything runs on a CPU from public data.

## What is here
| Folder | Contents |
|---|---|
| `code/` | The full pipeline. `run_all.sh` reproduces every table and figure on a 4-core CPU in about 3–4 hours. |
| `results/` | CSV and JSON outputs behind every number in the paper. Large intermediate `.pkl` files are not included; `run_all.sh` regenerates them. |
| `lit/` | The journal audit: `openalex_ml.json` (1,818 ML articles from nine journals, 2015–2026), `audit_coded.csv` (239 coded abstracts), `fulltext_codes.jsonl` and `fulltext_eligible.csv` (26-paper full-text coding). |
| `data/proc/provenance_sha256.json` | SHA-256 checksums of every raw input used in the paper. |
| `paper/` | LaTeX source, generated tables (`tab_*.tex`), figures and the bibliography. |
| `tooling/` | Patches used to run PaperOrchestra and PaperVizAgent with OpenAI models (used only for draft critique and one schematic figure; no AI tool generated data or results). |

## Design in one paragraph
Two arenas. **Arena A** forecasts the US equity premium (Goyal–Welch–Zafirov 2024 predictors, out of sample 1957–2024; R²_OS, Clark–West, CER). **Arena B** ranks 49 Fama–French industries weekly (1991–2026, long/short, 10 bp costs; Sharpe, IC, DSR, PBO). In each arena five leakage channels are switched on and off in a full 2^5 factorial, and Shapley values attribute the inflation to each channel. Null worlds built by permutation show how much "skill" the same pipelines find in pure noise. Moving-block bootstraps, regime splits (NBER, VIX, eras) and cost sensitivity complete the analysis.

## Reproduce
```bash
pip install numpy pandas scikit-learn lightgbm matplotlib joblib scipy
bash code/run_all.sh        # run from the repository root
```
`code/download_data.sh` fetches the Kenneth R. French Data Library and FRED series. The Goyal–Welch–Zafirov (2024) monthly predictor file must be downloaded from Amit Goyal's website and saved as `data/raw/gw2024.csv` (see the comment in the script). Raw data are not redistributed here; check your downloads against `data/proc/provenance_sha256.json`.

## Main numbers
- **Arena A.** Clean R²_OS ranges from −3.7% to 1.0% (combination forecast 1.00%, Clark–West p = 0.005). With every channel on, the validation-selected "best" forecast moves from −4.07% to 3.62%: an inflation of 7.7 points, 95% block-bootstrap CI 3.2–13.0. Test-set selection and two-sided detrending dominate; full-sample scaling contributes about zero.
- **Arena B.** Clean ML earns a gross Sharpe ratio of about 0.46 and breaks even at about 8 bp. Shuffled cross-validation inflates LightGBM's validation IC to 14.7% against 2.2% out of sample. A one-bar timing error (ALIGN) gives a net Sharpe ratio of 7.8 that passes the deflated Sharpe ratio test.
- **Placebo.** In 100 null worlds for Arena A, the leaky pipeline has positive R²_OS in 84% and a 5% Clark–West rejection in 31%. In five null worlds for Arena B, the four subtle channels raise the gross Sharpe ratio from 0.01 to 0.19 on average.

## Citation
Software archive: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25221422.svg)](https://doi.org/10.5281/zenodo.25221422)

If you use this code, please cite the Zenodo archive above and the paper (paper citation will be added on publication).

## License
Code: MIT (see `LICENSE`). Data belong to their providers (Kenneth R. French Data Library, Amit Goyal, FRED) and are subject to their terms.
