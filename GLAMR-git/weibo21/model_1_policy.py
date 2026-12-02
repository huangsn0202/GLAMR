# -*- coding: utf-8 -*-
"""停止梯度观测上的策略网络与价值网络。"""

from torch import Tensor, nn


class PolicyNetwork(nn.Module):
    def __init__(self, observation_dim: int, hidden_dim: int, num_actions: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, observation: Tensor) -> Tensor:
        return self.network(observation.detach())


class ValueNetwork(nn.Module):
    def __init__(self, observation_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, observation: Tensor) -> Tensor:
        return self.network(observation.detach()).squeeze(-1)

