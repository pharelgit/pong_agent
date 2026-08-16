"""
Réseau de neurones utilisé par l'agent DQN.

Entrée (4 valeurs) -> le state renvoyé par FlappyGame.get_state() :
    bird_y, bird_velocity, pipe_dist_x, pipe_gap_y_diff

Sortie (2 valeurs) -> la Q-value estimée pour chaque action :
    Q(s, "ne rien faire"), Q(s, "flap")
"""

import torch.nn as nn


class QNet(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)
