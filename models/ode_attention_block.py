# models/ode_attention_block.py
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
from torchdiffeq import odeint_adjoint as odeint  # adjoint for memory efficiency

# -----------------------------
# Continuous Feedforward for ODE
# -----------------------------
class ContinuousFFN(nn.Module):
    def __init__(self, d_model, hidden_ff=None):
        super().__init__()
        if hidden_ff is None:
            hidden_ff = d_model * 4
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_ff),
            nn.GELU(),
            nn.Linear(hidden_ff, d_model)
        )

    def forward(self, t, h):
        return self.net(h)

# -----------------------------
# Joint Attention ODE Function
# -----------------------------
class JointAttnODEFunc(nn.Module):
    def __init__(self, d_model, n_heads, proj_scale=True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ffn = ContinuousFFN(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.scale = self.d_head ** -0.5
        self.proj_scale = proj_scale

    def forward(self, t, state):
        h, A = state
        # dh/dt from FFN
        dh_dt = self.ffn(t, h)

        # compute Q,K,V from current h
        b, seq, _ = h.size()
        Q = self.q_proj(h).view(b, seq, self.n_heads, self.d_head).permute(0,2,1,3)
        K = self.k_proj(h).view(b, seq, self.n_heads, self.d_head).permute(0,2,1,3)
        V = self.v_proj(h).view(b, seq, self.n_heads, self.d_head).permute(0,2,1,3)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        S = torch.softmax(scores, dim=-1)  # (b, heads, seq, seq)

        # dA/dt = S - A
        dA_dt = S - A

        return dh_dt, dA_dt

# -----------------------------
# Joint Attention ODE Block
# -----------------------------
class JointAttnODEBlock(nn.Module):
    def __init__(self, d_model, n_heads, solver='rk4', rtol=1e-3, atol=1e-4, use_checkpoint=False):
        super().__init__()
        self.func = JointAttnODEFunc(d_model, n_heads)
        self.solver = solver
        self.rtol = rtol
        self.atol = atol
        self.use_checkpoint = use_checkpoint

    def forward(self, h0, A0=None):
        if self.use_checkpoint:
            return cp.checkpoint(self._forward_core, h0, A0)
        else:
            return self._forward_core(h0, A0)

    def _forward_core(self, h0, A0=None):
        device = h0.device
        b, seq, d = h0.size()
        heads = self.func.n_heads

        # initialize A0 if not provided
        if A0 is None:
            with torch.no_grad():
                Q = self.func.q_proj(h0).view(b, seq, heads, self.func.d_head).permute(0,2,1,3)
                K = self.func.k_proj(h0).view(b, seq, heads, self.func.d_head).permute(0,2,1,3)
                scores = torch.matmul(Q, K.transpose(-2, -1)) * self.func.scale
                A0 = torch.softmax(scores, dim=-1)

        t = torch.tensor([0.0, 1.0], device=device)

        # Euler solver support
        if self.solver.lower() == 'euler':
            h, A = h0, A0
            dt = t[1] - t[0]
            dh_dt, dA_dt = self.func(0, (h, A))
            h1 = h + dt * dh_dt
            A1 = A + dt * dA_dt
        else:
            out = odeint(self.func, (h0, A0), t, method=self.solver, rtol=self.rtol, atol=self.atol)
            h_states, A_states = out
            h1 = h_states[1]
            A1 = A_states[1]

        return h1, A1
