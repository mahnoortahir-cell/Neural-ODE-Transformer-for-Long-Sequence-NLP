import torch
from models.ode_transformer import ODETransformerLayer

model = ODETransformerLayer(64)   # hidden size 64

# batch=1, sequence length=10, hidden size=64
x = torch.randn(1, 10, 64)

# forward pass
y = model(x)

print("Input shape:", x.shape)
print("Output shape:", y.shape)
