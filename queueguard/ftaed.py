"""FT-AED (I-24, October 2023): real crash reports, corridor-level labels, day-grouped cross-validation.

Labelling follows the dataset authors' evaluation code: a crash report at t_e makes
[t_e-15, t_e+15] min anomalous (reports arrive late); a manually labelled event makes
[t_e, t_e+30] min anomalous; the remainder up to t_e+105 min is undetermined and is
excluded from both training and false-alarm counting."""
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("QG_DATA", "data")
SPD, N = 480, 49                 # 1-min steps, 04:00-12:00; stations
REFR = 15                        # min between repeated alarms


def load():
    f = pd.read_csv(f"{ROOT}/ftaed.csv").sort_values(["day", "unix_time", "milemarker"])
    g = lambda k: f[[f"lane{i}_{k}" for i in range(1, 5)]].values.reshape(20, 960, N, 4).mean(-1).reshape(20, SPD, 2, N).mean(2)
    lab = lambda c: f[c].values.reshape(20, 960, N)[:, :, 0]
    ev = [(d, t / 2.0, "report") for d, t in zip(*np.where(lab("crash_record")))] + \
         [(d, t / 2.0, "manual") for d, t in zip(*np.where(lab("human_label")))]
    return dict(days=f.day.unique(), mm=np.sort(f.milemarker.unique()), speed=g("speed"), occ=g("occ"), events=sorted(ev))


def window(e):
    return (e[1] - 15, e[1] + 15) if e[2] == "report" else (e[1], e[1] + 30)


def labels(events, nd=20):
    y = np.zeros((nd, SPD), int); m = np.arange(SPD)
    for d, t, k in events:
        y[d, (m >= t) & (m <= t + 105) & (y[d] == 0)] = -1
    for e in events:
        a, b = window(e); y[e[0], (m >= a) & (m <= b)] = 1
    return y


def residual(speed, train_days, half=5):
    x = speed[train_days]; p = np.zeros(speed.shape[1:])
    for t in range(SPD):
        p[t] = np.median(x[:, max(t - half, 0):t + half + 1].reshape(-1, N), 0)
    return ((p - speed) / np.maximum(p, 5.0)).astype(np.float32), p


def occ_residual(occ, train_days):
    """Occupancy counterpart of the speed residual: positive = denser than usual (used post hoc only)."""
    p = residual(occ, train_days)[1]
    return np.clip((occ - p) / np.maximum(p, 10.0), -1, 3).astype(np.float32)


def graph(mm, k=2):
    """Traffic runs towards lower mile markers, so downstream of station j are j-1, j-2."""
    A = np.zeros((N, N), np.float32)
    for j in range(1, N):
        c = [i for i in range(j - 1, max(j - 1 - k, -1), -1)]
        w = np.exp(-((mm[j] - mm[c]) * 1.609 / 2.0) ** 2) + 1e-3; A[j, c] = w / w.sum()
    return A


def alarms(s, thr):
    """Alarm issue times (min) for one day of corridor scores, re-issued every REFR min while s>=thr."""
    out, last = [], -10**9
    for t in np.where(s >= thr)[0]:
        if t - last >= REFR:
            out.append(int(t)); last = t
    return out


def evaluate(score, y, events, thr, days=None):
    days = range(len(score)) if days is None else days
    fa, hrs, det = 0, 0.0, []
    for d in days:
        a = alarms(score[d], thr); fa += sum(y[d, t] == 0 for t in a); hrs += (y[d] == 0).sum() / 60
        for e in events:
            if e[0] == d:
                lo, hi = window(e); h = [t for t in a if lo <= t <= hi]
                det.append((e, h[0] - e[1] if h else None))
    ok = [x for _, x in det if x is not None]
    return dict(dr=len(ok) / max(len(det), 1), far=fa / max(hrs, 1e-9), mttd=float(np.mean(ok)) if ok else np.nan, det=det, fa=fa, hours=hrs)


def curve(score, y, events, days=None):
    """Operating curve over all distinct thresholds (score quantiles)."""
    v = score[list(days)] if days is not None else score
    th = np.unique(np.quantile(v, np.linspace(0, 1, 400)))
    r = [evaluate(score, y, events, t, days) for t in th]
    return np.array([[t, q["far"], q["dr"], q["mttd"]] for t, q in zip(th, r)])


def at_far(score, y, events, target, days=None):
    c = curve(score, y, events, days); k = c[:, 1] <= target
    if not k.any():
        return dict(far=0.0, dr=0.0, mttd=np.nan, thr=np.inf)
    i = np.where(k)[0]; b = i[np.argmax(c[i, 2])]
    return dict(thr=c[b, 0], far=c[b, 1], dr=c[b, 2], mttd=c[b, 3])


def california(occ, t2, t3, persist=2):
    """California #7 structure: spatial occupancy difference, gated by relative difference and
    downstream occupancy, with a persistence requirement.  Upstream station j, downstream j-1."""
    up, dn = occ[..., 1:], occ[..., :-1]
    df = up - dn; ok = (df / np.maximum(up, 1e-3) >= t2) & (dn <= t3); s = np.where(ok, df, 0.0)
    q = s.copy()
    for l in range(1, persist):
        q[:, l:] = np.minimum(q[:, l:], s[:, :-l]); q[:, :l] = 0
    return q.max(-1) / 100
