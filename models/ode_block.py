# models/ode_block.py
import torch
import torch.nn as nn
from torchdiffeq import odeint_adjoint as odeint  # adjoint for memory efficiency
from torch.utils.checkpoint import checkpoint

class ODEFunc(nn.Module):
    """
    Feed-forward network for Neural ODE.
    """
    def __init__(self, hidden_size, hidden_ff=None):
        super().__init__()
        if hidden_ff is None:
            hidden_ff = hidden_size * 4

        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_ff),
            nn.GELU(),
            nn.Linear(hidden_ff, hidden_size)
        )

    def forward(self, t, h):
        # h shape: (batch, seq_len, hidden)
        return self.net(h)

class ODEBlock(nn.Module):
    """
    Continuous-depth feed-forward block using Neural ODE.
    Optimized for fast training using Euler solver.
    """
    def __init__(self, hidden_size, solver='euler', rtol=1e-3, atol=1e-4, use_checkpoint=False):
        super().__init__()
        self.func = ODEFunc(hidden_size)
        self.solver = solver          # now defaults to 'euler' for speed
        self.rtol = rtol
        self.atol = atol
        self.use_checkpoint = use_checkpoint

    def forward(self, x):
        """
        x: (batch, seq_len, hidden)
        Returns: same shape as x
        """
        device = x.device
        t = torch.tensor([0.0, 1.0], device=device)

        # optionally wrap ODEFunc with checkpointing to save memory
        func = self.func
        if self.use_checkpoint:
            def func_ckpt(t, h):
                return checkpoint(func, t, h)
            func = func_ckpt

        out = odeint(func, x, t, method=self.solver, rtol=self.rtol, atol=self.atol)[1]
        return out
