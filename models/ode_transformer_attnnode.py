# models/ode_transformer_attnnode.py
import math
import torch
import torch.nn as nn
from models.ode_attention_block import JointAttnODEBlock  # make sure this supports solver='euler'

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=256):  # shorter max_len for speed
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :].to(x.device)


class AttnODELayer(nn.Module):
    """
    One layer of attention + ODE block
    """
    def __init__(self, d_model, n_heads, dropout=0.1, ode_solver='euler'):
        super().__init__()
        self.odeblock = JointAttnODEBlock(d_model, n_heads, solver='euler', use_checkpoint=True)  # Euler for speed
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # integrate ODE
        h1, A1 = self.odeblock(x, None)

        # compute V(h1)
        b, seq, d = h1.size()
        func = self.odeblock.func
        V = func.v_proj(h1).view(b, seq, func.n_heads, func.d_head).permute(0, 2, 1, 3)

        # attention output
        attn_out = torch.matmul(A1, V)  # (b, heads, seq, d_head)
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(b, seq, d)
        attn_out = self.out_proj(attn_out)

        # residual + norm
        x = x + self.dropout(attn_out)
        x = self.norm1(x)

        x = x + self.dropout(h1 - x)
        x = self.norm2(x)
        return x


class ODEAttnTransformer(nn.Module):
    """
    Full Transformer model with AttnODE layers
    """
    def __init__(self, vocab_size, d_model=128, n_layers=3, n_heads=4, max_len=256, dropout=0.1):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        self.layers = nn.ModuleList([AttnODELayer(d_model, n_heads, dropout, ode_solver='euler')
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids):
        # Embed tokens + scale
        x = self.token_emb(input_ids) * math.sqrt(self.token_emb.embedding_dim)
        x = self.pos(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        logits = self.head(x)
        return logits

