import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = json.load(f)

    data = np.load(f"outputs/{cfg['dataset']}/calibration.npz")
    scores = data['scores']

    # Figure 2 logic (histogram of attention-aware nonconformity scores).
    plt.figure(figsize=(8, 5))
    plt.hist(scores, bins=30, color='#8da0cb', edgecolor='white')
    plt.axvline(data['q_hat'], color='red', linestyle='--', label=f"q_hat={float(data['q_hat']):.3f}")
    plt.xlabel('Attention-aware nonconformity score')
    plt.ylabel('Frequency')
    plt.title(f'Score Distribution ({cfg["dataset"]})')
    plt.legend()

    os.makedirs('outputs/figures', exist_ok=True)
    plt.savefig(f"outputs/figures/{cfg['dataset']}_scores.png", dpi=300, bbox_inches='tight')
    print(f"Figure saved to outputs/figures/{cfg['dataset']}_scores.png")


if __name__ == '__main__':
    main()
