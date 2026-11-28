import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.rba_model import RBAModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = json.load(f)

    os.makedirs(f"outputs/{cfg['dataset']}", exist_ok=True)
    print(f"Training RBA on {cfg['dataset']}...")

    # Mock training: load the csv and use a DataLoader in real usage.
    input_dim = 10
    model = RBAModel(input_dim, cfg['rba']['hidden_widths'], cfg['rba']['depth'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['rba']['lr'])

    # Dummy 5-epoch loop and weight saving.
    model.train()
    for epoch in range(5):
        optimizer.zero_grad()
        x = torch.randn(32, input_dim)
        y = torch.randn(32, 1)
        mu, var = model(x)
        loss = torch.mean((mu - y) ** 2)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1}/5, Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), f"outputs/{cfg['dataset']}/model.pth")
    print("Model saved successfully.")


if __name__ == '__main__':
    main()
