# models/continuous_attention.py
import torch
import torch.nn as nn
import math

class MultiHeadContinuousAttention(nn.Module):
    """
    Multi-head scaled dot-product attention (used as continuous attention block).
    This is still computed discretely per forward pass but can be embedded inside ODE flow if desired.
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.d_head ** -0.5

    def forward(self, x, mask=None):
        # x: (batch, seq_len, d_model)
        b, seq, _ = x.size()
        qkv = self.qkv_proj(x)  # (b, seq, 3*d_model)
        qkv = qkv.view(b, seq, 3, self.n_heads, self.d_head)  # (b, seq, 3, heads, d_head)
        q, k, v = qkv.unbind(dim=2)  # each: (b, seq, heads, d_head)
        # permute to (b, heads, seq, d_head)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (b, heads, seq, seq)
        if mask is not None:
            # mask shape expected (b, 1, 1, seq) or broadcastable
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        attn = torch.matmul(weights, v)  # (b, heads, seq, d_head)
        attn = attn.permute(0, 2, 1, 3).contiguous()  # (b, seq, heads, d_head)
        attn = attn.view(b, seq, self.d_model)  # (b, seq, d_model)
        out = self.out_proj(attn)
        return out
