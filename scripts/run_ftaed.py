"""FT-AED: 5-fold day-grouped cross-validation with real crash reports.
Every model gives per-station logits that are pooled by the same log-mean-exp, so the
pooling rule is common to all rows.  No hyper-parameter was tuned on this dataset: the
architecture is the one frozen on the proxy benchmarks.
usage: python scripts/run_ftaed.py OUT.npz --models full,tcn --seeds 0,1,2,3,4 [--split official]"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from queueguard import classical as C, ftaed as X, models as M

OFFICIAL = (10, 11, 15, 16, 25)


def folds(days, official):
    if official:
        t = [i for i, d in enumerate(days) if d in OFFICIAL]
        return [([i for i, d in enumerate(days) if d not in OFFICIAL and d != 17], t)]
    p = np.random.default_rng(0).permutation(len(days))
    return [([i for i in range(len(days)) if i not in set(te)], sorted(te)) for te in np.array_split(p, 5)]


def pool(z):                                   # (B,T,N) -> (B,T)
    return torch.logsumexp(z, -1) - np.log(z.shape[-1])


def fit(make, r, y, tr, seed, epochs=60, bs=4, lr=3e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = make()
    R = torch.as_tensor(r[tr]); Y = torch.as_tensor(y[tr].astype(np.float32)); K = (Y >= 0).float(); Y = Y.clamp(min=0)
    w = float((K.sum() - Y.sum()) / Y.sum()); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * int(np.ceil(n / bs)), pct_start=.2)
    for _ in range(epochs):
        m.train(); o = rng.permutation(n)
        for i in range(0, n, bs):
            b = o[i:i + bs]; yy, k = Y[b], K[b]
            if hasattr(m, "points"):                         # a random quarter of the minutes, all stations
                q = ((torch.rand_like(yy) < .25) & (k > 0)).nonzero(); N = R.shape[-1]
                ix = q.repeat_interleave(N, 0); n_ = torch.arange(N).repeat(len(q))
                z = pool(m.points(R[b], (ix[:, 0], ix[:, 1], n_)).reshape(len(q), N)); yy = yy[q[:, 0], q[:, 1]]; k = torch.ones_like(yy)
            else:
                z = pool(m(R[b]))
            l = F.binary_cross_entropy_with_logits(z, yy, weight=k * (1 + (w - 1) * yy), reduction="sum") / k.sum()
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
    m.eval(); return m


def day_ecdf(train, s):
    """Map scores to the training-score quantile so that folds share one threshold scale."""
    return np.searchsorted(np.sort(train.ravel()), s, side="right") / train.size


def corridor_feats(r, occ_r, A):
    f = []
    for d in range(len(r)):
        g = C.tab_features(r[d], A); f.append(np.concatenate([g.max(1), g.mean(1), np.sort(g, 1)[:, -5]], -1))
    return np.stack(f)


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--models", default="full"); p.add_argument("--seeds", default="0")
    p.add_argument("--signal", default="speed"); p.add_argument("--split", default="cv"); p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args(); torch.set_num_threads(1)
    D = X.load(); y = X.labels(D["events"]); A = X.graph(D["mm"]); n = X.N; sp, occ = D["speed"], D["occ"]
    q = lambda G=A, **k: (lambda: M.QueueGuard(n, G, prior=.1, **k)); up = A.T / np.maximum(A.T.sum(1, keepdims=True), 1e-6); sym = (A + up) / 2
    mk = {"full": q(), "no_cusum": q(cusum=False), "no_graph": q(graph=False), "neither": q(cusum=False, graph=False), "page": q(leak=False, reset=False),
          "no_lag": q(lag=False), "down_only": q(both=False), "no_leak": q(leak=False), "no_reset": q(reset=False), "sym_graph": q(sym),
          "tcn": lambda: M.TCN(n), "gru": lambda: M.GRU(n), "stgcn": lambda: M.STGCN(n, A), "gwnet": lambda: M.GWNet(n, A)}
    out = dict(np.load(a.out)) if os.path.exists(a.out) else {}
    for m in a.models.split(","):
        det = m in ("clock", "residual", "snd", "cusum_rule", "california")
        for sd in ([0] if det else map(int, a.seeds.split(","))):
            key = f"{m}_{sd}"
            if key in out: continue
            t0 = time.time(); S = np.full(y.shape, np.nan)
            for tr, te in folds(D["days"], a.split == "official"):
                r = X.residual(sp, tr)[0] if a.signal == 'speed' else X.occ_residual(occ, tr); ytr = y[tr]
                ev_tr = [(tr.index(e[0]), e[1], e[2]) for e in D["events"] if e[0] in tr]
                auc = lambda s: X.at_far(s[tr], ytr, ev_tr, .5)["dr"]            # classical constants: training-fold DR at 0.5 FA/h
                if m == "clock":
                    h = np.stack([np.convolve((ytr == 1).mean(0), np.ones(31) / 31, "same")] * len(y)); s = h
                elif m == "residual": s = r.max(-1)
                elif m == "snd": s = max((np.stack([C.snd(sp[d], w).max(-1) for d in range(len(y))]) for w in (5, 10, 20)), key=auc)
                elif m == "cusum_rule": s = max((np.stack([C.page_cusum(r[d], dl).max(-1) for d in range(len(y))]) for dl in (.05, .1, .2, .3, .5)), key=auc)
                elif m == "california": s = max((X.california(occ, t2, t3, pr) for t2 in (.2, .4, .6) for t3 in (10, 15, 20, 30) for pr in (2, 5)), key=auc)
                elif m in ("gbdt", "gbdt_ev"):
                    f = corridor_feats(r, None, A); k = ytr >= 0
                    if m == "gbdt_ev":                       # same trees plus the evidence channels of QueueGuard fitted on this fold
                        q_ = fit(mk["full"], r, y, tr, sd, a.epochs)
                        with torch.no_grad(): c = torch.cat([q_.channels(torch.as_tensor(r[d:d + 1])) for d in range(len(y))])[..., [1, 3, 5]].numpy()
                        f = np.concatenate([f, c.max(2), c.mean(2), np.sort(c, 2)[:, :, -5]], -1)
                    c = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=sd)
                    c.fit(f[tr][k], ytr[k]); s = c.predict_proba(f.reshape(-1, f.shape[-1]))[:, 1].reshape(y.shape)
                else:
                    mod = fit(mk[m], r, y, tr, sd, a.epochs)
                    with torch.no_grad(): s = torch.cat([pool(mod(torch.as_tensor(r[d:d + 1]))) for d in range(len(y))]).numpy()
                S[te] = day_ecdf(s[tr], s[te])
            out[key] = S; np.savez_compressed(a.out, **out); print(key, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
