# Datasets

All six datasets are publicly available from the UCI Machine Learning Repository.
Download each dataset and place it in this folder with the filename expected by the
corresponding config file in `configs/`.

| Dataset | Config | File name | n_total | Target column | UCI link |
|---|---|---|---|---|---|
| California Housing | `config_california.json` | `california.csv` | 20640 | `MedHouseVal` | https://archive.ics.uci.edu/dataset/577/california+housing |
| Energy Efficiency | `config_energy.json` | `energy.xlsx` | 768 | `Heating_Load` | https://archive.ics.uci.edu/dataset/242/energy+efficiency |
| Concrete Compressive Strength | `config_concrete.json` | `concrete.csv` | 1030 | `strength` | https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength |
| Combined Cycle Power Plant | `config_powerplant.json` | `powerplant.csv` | 9568 | `PE` | https://archive.ics.uci.edu/dataset/294/combined+cycle+power+plant |
| Airfoil Self-Noise | `config_airfoil.json` | `airfoil.csv` | 1503 | `Scaled_Sound_Pressure_Level` | https://archive.ics.uci.edu/dataset/203/airfoil+self+noise |
| Yacht Hydrodynamics | `config_yacht.json` | `yacht.csv` | 308 | `resistance` | https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics |

Notes:

- Column names in the raw UCI files may differ from the `target_col` values above;
  rename the target column accordingly, or update `target_col` in the config.
- `n_total` is used by the scripts to sanity-check the loaded data size.
- Data files are git-ignored (`data/*.csv`, `data/*.xlsx`).
