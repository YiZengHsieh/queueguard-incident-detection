"""Aggregate the onset-warning runs (JSON lines) into mean and SD per dataset and model."""
import glob, json, sys
import numpy as np


def load(paths):
    R = {}
    for p in paths:
        for l in open(p):
            r = json.loads(l); R[(r["data"], r["model"], r["seed"], r["drop"], r["h"])] = r
    return list(R.values())


def table(rows, keys, drop=.45, h=3):
    out = {}
    for r in rows:
        if r["drop"] == drop and r["h"] == h: out.setdefault((r["data"], r["model"]), []).append(r)
    g = lambda r, k: r[k] if "." not in k or k in r else r[k.rsplit(".", 1)[0]][k.rsplit(".", 1)[1]]
    return {k: {q: (np.mean([g(r, q) for r in v]), np.std([g(r, q) for r in v], ddof=1) if len(v) > 1 else 0.0, len(v)) for q in keys} for k, v in out.items()}


if __name__ == "__main__":
    rows = load(sys.argv[1:]); ks = ["val_ap", "ap", "auroc", "mt0.05.dr", "mt0.1.dr", "mt0.1.lead", "op0.1.dr", "op0.1.far_sensor_day", "sec"]
    T = table(rows, ks)
    for (d, m), v in sorted(T.items(), key=lambda x: (x[0][0], -x[1]["ap"][0])):
        print(f"{d:8s}{m:11s}n={v['ap'][2]} " + " ".join(f"{k}={v[k][0]:.4f}±{v[k][1]:.4f}" for k in ks))
