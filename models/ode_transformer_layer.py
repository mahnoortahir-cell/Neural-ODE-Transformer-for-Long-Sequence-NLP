import torch.nn as nn
from models.continuous_attention import ContinuousAttention
from models.ode_block import ODEBlock
from models.adaptive_time import AdaptiveTime

class ODETransformerLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.att = ContinuousAttention(dim)
        self.time = AdaptiveTime(dim)
        self.ode = ODEBlock(dim)

    def forward(self, x):
        T = self.time(x).squeeze()   # compute integration time
        att = self.att(x)
        out = self.ode(att, T)
        return out
