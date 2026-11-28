# CBAN: Conformalized Bayesian Attention Networks for Calibrated Regression

Supplementary code for the manuscript. This repository reproduces all tables and figures in the main text and Supplementary Material.

## Environment

Python 3.10+, PyTorch 2.x, NumPy, SciPy, Matplotlib.

```bash
pip install -r requirements.txt
```

## Data

All six datasets are public. Download instructions are in [data/README.md](data/README.md). Place each dataset under `data/` with the filename specified in the corresponding `configs/config_<dataset>.json`.

## Reproducing Tables and Figures

| Output | Script | Notes |
|---|---|---|
| Table 1 (PICP/MPIW) | `scripts/04_evaluate.py` | Reads per-split outputs from step 03 |
| Table 2 (conditional diagnostics) | `scripts/04_evaluate.py` | Calls decile and tail metrics |
| Table 3 / S3 (ablation) | `scripts/04_evaluate.py` | Runs three score designs |
| Table 5 (SNR and lambda) | `scripts/02_select_lambda.py` + `04_evaluate.py` | |
| Figure 2 / 5 | `scripts/05_generate_figures.py` | |

## Run Order

```bash
python scripts/01_train_rba.py --config configs/config_yacht.json
python scripts/02_select_lambda.py --config configs/config_yacht.json
python scripts/03_compute_calibration.py --config configs/config_yacht.json
python scripts/04_evaluate.py --config configs/config_yacht.json
python scripts/05_generate_figures.py --config configs/config_yacht.json
```

## License

MIT. See [LICENSE](LICENSE).
