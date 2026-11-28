import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.lambda_selection import select_lambda


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = json.load(f)

    print(f"Selecting lambda for {cfg['dataset']}...")

    # Mock validation data.
    n_val = 100
    y_val = np.random.randn(n_val)
    mu_val = np.random.randn(n_val)
    var_val = np.abs(np.random.randn(n_val)) + 1.0
    offdiag_val = np.abs(np.random.randn(n_val, 20)) * 0.1  # 20 = reference set size

    best_lam = select_lambda(y_val, mu_val, var_val, offdiag_val, cfg['lambda_grid'], cfg['alpha'])

    with open(f"outputs/{cfg['dataset']}/selected_lambda.json", 'w') as f:
        json.dump({"best_lambda": best_lam}, f)
    print(f"Selected lambda: {best_lam}")


if __name__ == '__main__':
    main()
