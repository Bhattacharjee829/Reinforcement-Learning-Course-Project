"""dqn_network.py — Q-Network architecture (online + target share this class)."""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Fully-connected Q-network.
    Input:  observation vector  (obs_dim,)
    Output: Q-value per action  (n_actions,)
    """
    def __init__(self, obs_dim, n_actions, hidden=(128, 128, 64)):
        super().__init__()
        layers, in_dim = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim   = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)
