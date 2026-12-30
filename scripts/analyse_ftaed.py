"""Summarise FT-AED out-of-fold scores: DR and MTTD at fixed FAR, AUROC, day-block bootstrap, chance reference."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from queueguard import ftaed as X

TARGETS = (0.25, 0.5, 1.0)


def chance(y, events, rate, n=400, seed=0):
    """Detection rate of alarms placed at random at `rate` per hour (same refractory rule)."""
    rng = np.random.default_rng(seed); dr = []
    for _ in range(n):
        s = (rng.random(y.shape) < rate / 60).astype(float); dr.append(X.evaluate(s, y, events, .5)["dr"])
    return float(np.mean(dr))


def summarise(path, days=None):
    D = X.load(); y = X.labels(D["events"]); Z = np.load(path); rep = [e for e in D["events"] if e[2] == "report"]; man = [e for e in D["events"] if e[2] == "manual"]
    days = list(range(20)) if days is None else days
    rep = [e for e in rep if e[0] in days]; man = [e for e in man if e[0] in days]
    out = {}
    for k in Z.files:
        m, sd = k.rsplit("_", 1); s = Z[k]; kn = y[days] >= 0
        r = dict(auroc=roc_auc_score(y[days][kn], s[days][kn]), auprc=average_precision_score(y[days][kn], s[days][kn]))
        cR, cA = X.curve(s, y, rep, days), X.curve(s, y, rep + man, days)
        for t in TARGETS:
            i = np.where(cR[:, 1] <= t)[0]; b = i[np.argmax(cR[i, 2])] if len(i) else None
            r[f"dr{t}"] = cR[b, 2] if b is not None else 0.0; r[f"mttd{t}"] = cR[b, 3] if b is not None else np.nan
            i = np.where(cA[:, 1] <= t)[0]; r[f"all{t}"] = cA[i, 2].max() if len(i) else 0.0
        out.setdefault(m, []).append(r)
    return out, y, D, rep, man


if __name__ == "__main__":
    out, y, D, rep, man = summarise(sys.argv[1])
    print("reports", len(rep), "manual", len(man), "clean hours", (y == 0).sum() / 60, "positive minutes", (y == 1).mean())
    ks = ["auroc", "auprc"] + [f"{a}{t}" for t in TARGETS for a in ("dr", "mttd", "all")]
    for m, v in out.items():
        print(f"{m:12s} n={len(v)} " + " ".join(f"{k}={np.nanmean([x[k] for x in v]):.3f}±{np.nanstd([x[k] for x in v]):.3f}" for k in ks))
    print("chance", {t: round(chance(y, rep, t), 3) for t in TARGETS})
