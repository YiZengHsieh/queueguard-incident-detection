"""QueueGuard and neural baselines.  Every model maps residuals (B,T,N) to
per-sensor, per-step logits (B,T,N), is causal, and shares weights across
sensors, so no model gains from a pooling rule that matches the label."""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _cusum(x: torch.Tensor, lam: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    s = torch.zeros_like(x[0])
    out = []
    keep = lam * gate
    for k, u in zip(keep.unbind(0), x.unbind(0)):
        s = torch.relu(k * s + u)
        out.append(s)
    return torch.stack(out)


class ResetCusum(nn.Module):
    """s_t = ReLU( lam * (1-g_t) * s_{t-1} + r_t - delta ),  g_t = sigmoid(a (b - r_t)).

    lam in (0,1): forgetting; g_t -> 1 when the residual recovers below b: reset.
    lam=1, g=0 is Page's recursion."""

    def __init__(self, n, leak=True, reset=True):
        super().__init__()
        self.leak, self.reset = leak, reset
        self.d0 = nn.Parameter(torch.tensor(0.10)); self.dj = nn.Parameter(torch.zeros(n))
        self.l0 = nn.Parameter(torch.tensor(2.2)); self.lj = nn.Parameter(torch.zeros(n))
        self.a = nn.Parameter(torch.tensor(3.0)); self.b = nn.Parameter(torch.tensor(0.0))

    def params(self):
        lam = torch.sigmoid(self.l0 + self.lj) if self.leak else torch.ones_like(self.lj)
        return self.d0 + self.dj, lam, F.softplus(self.a) * 4, self.b

    def gate(self, r):
        _, _, a, b = self.params()
        return torch.sigmoid(a * (b - r)) if self.reset else torch.zeros_like(r)

    def forward(self, r):                                   # (B,T,N)
        d, lam, _, _ = self.params()
        x = (r - d).transpose(0, 1)
        return _cusum(x, lam, (1 - self.gate(r)).transpose(0, 1)).transpose(0, 1)


class LagDiffusion(nn.Module):
    """d_{j,t} = sum_l kappa_l sum_i A_{ji} s_{i,t-l};  kappa on the simplex."""

    def __init__(self, A, lags=6, use_lag=True):
        super().__init__()
        self.register_buffer("A", torch.as_tensor(A, dtype=torch.float32))
        self.L = lags if use_lag else 1
        self.k = nn.Parameter(torch.zeros(self.L))

    def forward(self, s):
        z = torch.einsum("btn,mn->btm", s, self.A)
        k = torch.softmax(self.k, 0)
        out = 0
        for l in range(self.L):
            out = out + k[l] * (F.pad(z, (0, 0, l, 0))[:, :z.shape[1]] if l else z)
        return out


class CausalTCN(nn.Module):
    def __init__(self, ch, hid, dil=(1, 2, 4), k=3, drop=0.1):
        super().__init__()
        self.inp = nn.Conv1d(ch, hid, 1)
        self.convs = nn.ModuleList([nn.Conv1d(hid, hid, k, dilation=d) for d in dil])
        self.pad = [(k - 1) * d for d in dil]; self.drop = nn.Dropout(drop)

    def forward(self, x):                                   # (M,C,T)
        h = self.inp(x)
        for c, p in zip(self.convs, self.pad):
            h = h + self.drop(F.relu(c(F.pad(h, (p, 0)))))
        return F.relu(h)


def per_sensor(chs):                                        # list (B,T,N) -> (B*N,C,T)
    x = torch.stack(chs, 1); B, C, T, N = x.shape
    return x.permute(0, 3, 1, 2).reshape(B * N, C, T), B, T, N


class Head(nn.Module):
    def __init__(self, hid, prior=0.005):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(hid, hid, 1), nn.ReLU(), nn.Conv1d(hid, 1, 1))
        nn.init.constant_(self.net[-1].bias, math.log(prior / (1 - prior)))

    def forward(self, h, B, T, N):
        return self.net(h).reshape(B, N, T).transpose(1, 2)


class QueueGuard(nn.Module):
    """Causal window encoder over four normalised channels
        [ r,  s = ResetCusum(r),  D r,  D s,  U r,  U s ],
    D = lagged diffusion from downstream sensors, U = the same from upstream sensors.
    Accumulated evidence is added to the residual, never substituted for it.
    Ablations keep the channel count and the encoder size: cusum=False feeds r in place
    of s; graph=False feeds the undiffused signals in place of the diffused ones."""

    def __init__(self, n, A, hid=64, W=12, cusum=True, graph=True, leak=True, reset=True,
                 lag=True, norm=True, both=True, lags=6, prior=0.005, drop=0.1):
        super().__init__()
        self.use_cusum, self.use_graph, self.W, self.norm = cusum, graph, W, norm
        self.cs = ResetCusum(n, leak, reset); self.df = LagDiffusion(A, lags, lag)
        A = torch.as_tensor(A, dtype=torch.float32); U = A.T / A.T.sum(1, keepdim=True).clamp(min=1e-6)
        self.uf = LagDiffusion(U, lags, lag) if both else None; self.C = 6 if both else 4
        self.bn = nn.BatchNorm1d(self.C * W) if norm else nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(self.C * W, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Dropout(drop), nn.Linear(hid, 1))
        nn.init.constant_(self.mlp[-1].bias, math.log(prior / (1 - prior)))

    def channels(self, r):                                   # (B,T,N) -> (B,T,N,C)
        s = torch.log1p(self.cs(r)) if self.use_cusum else r
        dr, ds = (self.df(r), self.df(s)) if self.use_graph else (r, s)
        c = [r, s, dr, ds]
        if self.uf is not None:
            c += [self.uf(r), self.uf(s)] if self.use_graph else [r, s]
        return torch.stack(c, -1)

    def points(self, r, idx):                                # idx = (b,t,n) index tensors
        c = self.channels(r); b, t, n = idx
        w = torch.stack([c[b, (t - l).clamp(min=0), n] for l in range(self.W)], 1)
        return self.mlp(self.bn(w.reshape(len(b), -1))).squeeze(-1)

    def forward(self, r):
        c = self.channels(r); B, T, N, C = c.shape
        p = F.pad(c.permute(0, 2, 3, 1).reshape(B * N, C, T), (self.W - 1, 0), mode="replicate").unfold(2, self.W, 1).flip(-1)
        w = p.permute(0, 2, 3, 1).reshape(-1, self.W * C)
        return self.mlp(self.bn(w)).reshape(B, N, T).transpose(1, 2)


class TCN(nn.Module):
    nodewise = True

    def __init__(self, n, hid=32, dil=(1, 2, 4)):
        super().__init__(); self.bn = nn.BatchNorm1d(1); self.enc = CausalTCN(1, hid, dil); self.head = Head(hid)

    def forward(self, r):
        x, B, T, N = per_sensor([r]); return self.head(self.enc(self.bn(x)), B, T, N)


class GRU(nn.Module):
    nodewise = True

    def __init__(self, n, hid=32):
        super().__init__(); self.g = nn.GRU(1, hid, batch_first=True); self.head = Head(hid)

    def forward(self, r):
        x, B, T, N = per_sensor([r]); h, _ = self.g(x.transpose(1, 2))
        return self.head(h.transpose(1, 2), B, T, N)


class STGCN(nn.Module):
    """Causal per-step variant of STGCN: gated temporal conv - graph conv - gated temporal conv."""

    def __init__(self, n, A, hid=32):
        super().__init__()
        S = torch.as_tensor(A + A.T + 0.0); S = S + torch.eye(n); D = S.sum(1).rsqrt()
        self.register_buffer("S", (D[:, None] * S * D[None]).float())
        self.t1 = nn.Conv1d(1, 2 * hid, 3); self.th = nn.Linear(hid, hid); self.t2 = nn.Conv1d(hid, 2 * hid, 3)
        self.t3 = nn.Conv1d(hid, 2 * hid, 3, dilation=4); self.res = nn.Linear(hid, hid); self.head = Head(hid)

    def tc(self, c, x, p):
        return F.glu(c(F.pad(x, (p, 0))), dim=1)

    def forward(self, r):
        x, B, T, N = per_sensor([r]); h = self.tc(self.t1, x, 2); M, C, _ = h.shape
        g = h.reshape(B, N, C * T); g = torch.matmul(self.S, g).reshape(M, C, T)
        h = F.relu(self.th(g.transpose(1, 2)) + self.res(h.transpose(1, 2))).transpose(1, 2)
        return self.head(self.tc(self.t3, self.tc(self.t2, h, 2), 8), B, T, N)


class GWNet(nn.Module):
    """Compact Graph WaveNet: gated dilated TCN with forward/backward/adaptive diffusion."""

    def __init__(self, n, A, hid=24, emb=10, dil=(1, 2, 4)):
        super().__init__()
        rn = lambda M: M / np_max(M.sum(1, keepdims=True))
        import numpy as np
        np_max = lambda v: np.maximum(v, 1e-6)
        self.register_buffer("P1", torch.as_tensor(rn(A)).float()); self.register_buffer("P2", torch.as_tensor(rn(A.T)).float())
        self.e1 = nn.Parameter(torch.randn(n, emb) * .1); self.e2 = nn.Parameter(torch.randn(emb, n) * .1)
        self.inp = nn.Conv1d(1, hid, 1); self.dil = dil
        self.tc = nn.ModuleList([nn.Conv1d(hid, 2 * hid, 2, dilation=d) for d in dil])
        self.gc = nn.ModuleList([nn.Conv1d(4 * hid, hid, 1) for _ in dil])
        self.bn = nn.ModuleList([nn.BatchNorm1d(hid) for _ in dil]); self.head = Head(hid)

    def forward(self, r):
        x, B, T, N = per_sensor([r]); h = self.inp(x); skip = 0
        Ad = torch.softmax(F.relu(self.e1 @ self.e2), 1)
        for c, g, b, d in zip(self.tc, self.gc, self.bn, self.dil):
            u, v = c(F.pad(h, (d, 0))).chunk(2, 1); z = torch.tanh(u) * torch.sigmoid(v); C = z.shape[1]
            zz = z.reshape(B, N, C * T)
            m = [z] + [torch.matmul(P, zz).reshape(B * N, C, T) for P in (self.P1, self.P2, Ad)]
            h = b(h + g(torch.cat(m, 1))); skip = skip + h
        return self.head(F.relu(skip), B, T, N)
