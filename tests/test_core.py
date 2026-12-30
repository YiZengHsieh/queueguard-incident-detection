"""Fast checks that need no data: causality, sampled = full evaluation, and Propositions 1-3."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from queueguard import models as M
from queueguard.metrics import event_stats

N = 9; A = np.zeros((N, N), np.float32); A[np.arange(1, N), np.arange(N - 1)] = 1


def nets():
    return [M.QueueGuard(N, A), M.QueueGuard(N, A, leak=False, reset=False), M.TCN(N), M.GRU(N), M.STGCN(N, A), M.GWNet(N, A)]


def test_causal():
    x = torch.randn(2, 60, N); y = x.clone(); y[:, 40:] += 1
    for m in nets():
        m.eval(); assert (m(x)[:, :40] - m(y)[:, :40]).abs().max() < 1e-6


def test_points_match_forward():
    m = M.QueueGuard(N, A).eval(); x = torch.randn(2, 60, N); i = (torch.tensor([0, 1]), torch.tensor([12, 59]), torch.tensor([3, 8]))
    assert (m.points(x, i) - m(x)[i]).abs().max() < 1e-5


def test_page_is_special_case():
    r = torch.rand(1, 50, N) - .4; c = M.ResetCusum(N, leak=False, reset=False); s = c(r)[0].detach().numpy(); q = np.zeros(N)
    for t in range(50):
        q = np.maximum(0, q + r[0, t].numpy() - .1); assert np.allclose(q, s[t], atol=1e-5)


def test_propositions():
    g = np.random.default_rng(0)
    for _ in range(2000):
        lam, mu, c, L = g.uniform(.3, .98), g.uniform(.02, .8), g.uniform(.01, .5), int(g.integers(1, 200)); a = lam * g.uniform(.05, 1); s = 0.
        for _ in range(L): s = lam * s + mu
        assert s <= mu / (1 - lam) + 1e-9
        n = 0
        while s > 0: s = max(0., a * s - c); n += 1
        assert n <= math.ceil(math.log(1 + mu / c * (1 - a) / (1 - lam)) / math.log(1 / a) - 1e-9)
        h = g.uniform(.01, .95) * mu / (1 - lam); s, t = 0., 0
        while s < h - 1e-12: s = lam * s + mu; t += 1
        assert t == math.ceil(math.log(1 - h * (1 - lam) / mu) / math.log(lam) - 1e-9)


def test_event_accounting():
    s = np.zeros((50, 1)); s[10] = s[30] = 1; r = event_stats(s, np.ones((50, 1), bool), [(12, 0)], .5, h=3)
    assert r["dr"] == 1 and r["fa"] == 1 and r["lead"] == 2


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
