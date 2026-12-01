import torch
import torch.nn as nn


class SimpleFlow(nn.Module):

    def __init__(self, dim=3, cond=4, h=64):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1 + dim + cond, h),  # t + dim + cond
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, h),
            nn.ReLU(),
            nn.Linear(h, dim),
        )

    def forward(self, t, x, c):

        t = t.expand(len(x), 1)
        x = torch.cat((t, x, c), -1)
        v = self.net(x)
        return v
