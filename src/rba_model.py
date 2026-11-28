import torch
import torch.nn as nn


class RBAModel(nn.Module):
    def __init__(self, input_dim, hidden_widths=[64, 64, 32], depth=3):
        super(RBAModel, self).__init__()
        # Replace with the real RBA architecture (Bayesian feed-forward layers
        # + attention). This is a simplified skeleton that outputs mean and variance.
        layers = []
        prev_dim = input_dim
        for w in hidden_widths:
            layers.append(nn.Linear(prev_dim, w))
            layers.append(nn.ReLU())
            prev_dim = w
        self.feature_extractor = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev_dim, 1)
        self.var_head = nn.Linear(prev_dim, 1)  # corresponds to Sigma(x, x)

    def forward(self, x):
        features = self.feature_extractor(x)
        mu = self.mu_head(features)
        var = torch.exp(self.var_head(features)) + 1e-6
        return mu, var
