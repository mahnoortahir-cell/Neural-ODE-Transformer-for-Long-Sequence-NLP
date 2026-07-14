import torch
import torch.nn as nn
from models.ode_transformer_layer import ODETransformerLayer

class ODETransformer(nn.Module):
    def __init__(self, vocab, dim, depth, num_classes):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([ODETransformerLayer(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)

    def forward(self, x):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        pooled = h.mean(dim=1)
        return self.fc(pooled)
