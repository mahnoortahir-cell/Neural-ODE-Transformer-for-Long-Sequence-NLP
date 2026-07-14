import torch
from models.ode_transformer_attnnode import ODEAttnTransformer

model = ODEAttnTransformer(
    vocab_size=2000,
    d_model=64,
    n_layers=1,
    n_heads=2,
    max_len=128
)

x = torch.randint(0, 2000, (1, 32))  # batch=1, seq=32
y = model(x)

print("Output shape:", y.shape)
