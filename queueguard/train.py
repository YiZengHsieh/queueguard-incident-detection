"""Training on day-long sequences (all sensors, causal, per-step loss)."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import rank

SPD = 288
WARM = 24                       # warm-up steps carried in front of each day


def predict(model, r, bs=8):
    model.eval(); T, N = r.shape; days = T // SPD; out = np.zeros((T, N), np.float32)
    R = torch.as_tensor(np.concatenate([np.zeros((WARM, N), np.float32), r]))
    with torch.no_grad():
        for d in range(0, days, bs):
            x = torch.stack([R[k * SPD:(k + 1) * SPD + WARM] for k in range(d, min(d + bs, days))])
            p = torch.sigmoid(model(x)[:, WARM:]).numpy()
            for i, k in enumerate(range(d, min(d + bs, days))):
                out[k * SPD:(k + 1) * SPD] = p[i]
    return out


def fit(make, net, seed, epochs=12, days_per_epoch=36, bs=2, lr=3e-3, wpos=5.0, neg_frac=0.1):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tr, va = net.split; r = net.r; N = r.shape[1]
    R = torch.as_tensor(np.concatenate([np.zeros((WARM, N), np.float32), r[:va]]))
    Y = torch.as_tensor(net.y[:tr].astype(np.float32)); K = torch.as_tensor(net.risk[:tr].astype(np.float32))
    model = make(); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    nd = tr // SPD; steps = epochs * (days_per_epoch // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.2)
    best, state, hist = -1, None, []; t0 = time.time()
    order = np.concatenate([rng.permutation(nd) for _ in range(epochs * days_per_epoch // nd + 2)])
    c = 0
    for ep in range(epochs):
        model.train(); tot = 0
        for _ in range(days_per_epoch // bs):
            ds = order[c:c + bs]; c += bs
            nodes = slice(None)
            if getattr(model, "nodewise", False):           # no cross-sensor mixing: 5x the days, a fifth of the sensors
                ds = rng.choice(nd, bs * 5, replace=False); nodes = torch.as_tensor(rng.choice(N, max(N // 5, 1), replace=False))
            x = torch.stack([R[d * SPD:(d + 1) * SPD + WARM] for d in ds])[:, :, nodes]
            y = torch.stack([Y[d * SPD:(d + 1) * SPD] for d in ds])[:, :, nodes]; k = torch.stack([K[d * SPD:(d + 1) * SPD] for d in ds])[:, :, nodes]
            if hasattr(model, "points"):                    # all positives + a random share of negatives, reweighted
                keep = (k > 0) & ((y > 0) | (torch.rand_like(y) < neg_frac)); idx = keep.nonzero(as_tuple=True)
                z = model.points(x, (idx[0], idx[1] + WARM, idx[2])); yy = y[idx]
                w = torch.where(yy > 0, wpos, 1 / neg_frac)
                l = F.binary_cross_entropy_with_logits(z, yy, weight=w, reduction="sum") / k.sum()
            else:
                z = model(x)[:, WARM:]
                l = F.binary_cross_entropy_with_logits(z, y, weight=k * (1 + (wpos - 1) * y), reduction="sum") / k.sum()
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
            tot += l.item()
        if ep >= epochs // 3 and (ep % 2 or ep == epochs - 1):
            pv = predict(model, r[tr:va]); ap = rank(pv, net.y[tr:va], net.risk[tr:va])[1]
            hist.append((ep, tot / (days_per_epoch // bs), ap))
            if ap > best:
                best, state = ap, copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model, best, hist, time.time() - t0


def evidence(model, r):
    """Learned evidence channels s, D s, U s for every step (days evaluated independently)."""
    model.eval(); T, N = r.shape; out = []
    R = torch.as_tensor(np.concatenate([np.zeros((WARM, N), np.float32), r]))
    with torch.no_grad():
        for k in range(T // SPD):
            c = model.channels(R[k * SPD:(k + 1) * SPD + WARM][None])[0, WARM:]
            out.append(c[..., [1, 3, 5]].numpy())
    return np.concatenate(out)
