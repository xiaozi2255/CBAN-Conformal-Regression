import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.conformal import construct_interval
from src.metrics import decile_conditional_coverage, mpiw, picp, tail_miss_rates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = json.load(f)

    data = np.load(f"outputs/{cfg['dataset']}/calibration.npz")
    y_test, mu_test = data['y_test'], data['mu_test']
    sigma_eff_test, q_hat = data['sigma_eff_test'], data['q_hat']

    # Construct intervals.
    lower, upper = construct_interval(mu_test, sigma_eff_test, q_hat)

    # Compute metrics.
    coverage = picp(y_test, lower, upper)
    width = mpiw(lower, upper)
    r_minus, r_plus = tail_miss_rates(y_test, lower, upper)
    _, delta_cond, cce = decile_conditional_coverage(y_test, lower, upper, sigma_eff_test)

    results = pd.DataFrame([{
        "Dataset": cfg['dataset'],
        "PICP": round(coverage, 3),
        "MPIW": round(width, 3),
        "Lower_Miss": round(r_minus, 3),
        "Upper_Miss": round(r_plus, 3),
        "Delta_Cond": round(delta_cond, 3),
        "CCE": round(cce, 3)
    }])

    results.to_csv(f"outputs/{cfg['dataset']}/metrics.csv", index=False)
    print(f"Evaluation complete for {cfg['dataset']}:")
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
