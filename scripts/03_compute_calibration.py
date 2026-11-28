import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.conformal import conformal_quantile
from src.scores import attention_aware_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = json.load(f)

    with open(f"outputs/{cfg['dataset']}/selected_lambda.json", 'r') as f:
        lam = json.load(f)["best_lambda"]

    print(f"Computing calibration scores for {cfg['dataset']} with lambda={lam}...")

    # Mock calibration data (read RBA predictions in real usage).
    n_cal, n_test = 100, 100
    y_cal = np.random.randn(n_cal); mu_cal = np.random.randn(n_cal)
    var_cal = np.abs(np.random.randn(n_cal)) + 1.0; offdiag_cal = np.abs(np.random.randn(n_cal, 20)) * 0.1

    y_test = np.random.randn(n_test); mu_test = np.random.randn(n_test)
    var_test = np.abs(np.random.randn(n_test)) + 1.0; offdiag_test = np.abs(np.random.randn(n_test, 20)) * 0.1

    # Compute calibration scores.
    scores, sigma_eff_cal = attention_aware_score(y_cal, mu_cal, var_cal, offdiag_cal, lam)
    q_hat = conformal_quantile(scores, cfg['alpha'])

    _, sigma_eff_test = attention_aware_score(y_test, mu_test, var_test, offdiag_test, lam)

    np.savez(f"outputs/{cfg['dataset']}/calibration.npz",
             scores=scores, q_hat=q_hat, sigma_eff_cal=sigma_eff_cal,
             y_cal=y_cal, mu_cal=mu_cal,
             y_test=y_test, mu_test=mu_test, sigma_eff_test=sigma_eff_test)
    print("Calibration data saved.")


if __name__ == '__main__':
    main()
