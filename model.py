"""QueueGuard: unrolled CUSUM + graph-diffused residual incident detector.

Pipeline (mirrors Algorithm 1 of the paper):
  1. Robust residual r_t = (profile - speed) / profile  (computed in data.py).
  2. Learnable CUSUM layer: s_t = relu(s_{t-1} + r_t - drift), per sensor,
     with learnable drift and scale (unrolled over the window).
  3. Graph diffusion: one propagation step of the CUSUM state over the
     correlation adjacency (spillback spreads to neighbours).
  4. Temporal encoder: shared 1-D convolution over [r, s, diffused s].
  5. Pooling over sensors + MLP head -> window-level onset probability.
Ablation switches: use_cusum, use_graph, each remove the named component.
Baselines: GRU classifier on raw residuals; TCN-lite (dilated conv stack).
"""
import torch
import torch.nn as nn


class CusumLayer(nn.Module):
    def __init__(self, n_nodes):
        super().__init__()
        self.drift = nn.Parameter(torch.full((n_nodes,), 0.05))
        self.scale = nn.Parameter(torch.ones(n_nodes))

    def forward(self, r):  # r: (B, T, N)
        s = torch.zeros_like(r[:, 0])
        outs = []
        for t in range(r.shape[1]):
            s = torch.relu(s + r[:, t] - self.drift)
            outs.append(s * torch.sigmoid(self.scale))
        return torch.stack(outs, dim=1)


class QueueGuard(nn.Module):
    def __init__(self, n_nodes, adj, hidden=48, use_cusum=True, use_graph=True):
        super().__init__()
        self.use_cusum = use_cusum
        self.use_graph = use_graph
        self.cusum = CusumLayer(n_nodes)
        self.register_buffer("adj", torch.tensor(adj))
        ch = 3 if use_cusum else 1
        self.conv = nn.Sequential(
            nn.Conv1d(ch, hidden, 3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, 1))

    def forward(self, x):  # x: (B, T, N) residuals
        feats = [x]
        if self.use_cusum:
            s = self.cusum(x)
            if self.use_graph:
                s = torch.einsum("btn,nm->btm", s, self.adj)
            feats += [s, s - x]
        B, T, N = x.shape
        per = []
        for c in range(len(feats)):
            f = feats[c].transpose(1, 2)         # (B, N, T)
            f = f.reshape(B * N, 1, T)
            per.append(f)
        inp = torch.cat(per, dim=1)              # (B*N, ch, T)
        h = self.conv(inp)                       # (B*N, hidden, T)
        h = h.reshape(B, N, h.shape[1], T)
        pooled = torch.cat([h.mean(dim=3), h.max(dim=3).values], dim=2)  # (B,N,2H)
        pooled = pooled.max(dim=1).values        # (B, 2H)
        return self.head(pooled).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, n_nodes, hidden=64):
        super().__init__()
        self.gru = nn.GRU(n_nodes, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)


class TCNLite(nn.Module):
    def __init__(self, n_nodes, hidden=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_nodes, hidden, 3, padding=2, dilation=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=4, dilation=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 3, padding=8, dilation=4), nn.ReLU())
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(h.mean(dim=2)).squeeze(-1)
