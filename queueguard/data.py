"""Archives, robust residuals, episode labels and directed road graphs (proxy benchmarks).

Task on METR-LA / PEMS-BAY / PEMS08 (full networks, full time span)
------------------------------------------------------------------
residual   r[t,j] = (p - v) / p, p = training-period median speed for the
           sensor, day type (weekday/weekend) and 5-min slot.
episode    onset = first of >= MIN_RUN consecutive observed steps with r > DROP;
           the episode closes after QUIET steps without r > DROP.
at risk    observed steps that are outside every episode.
target     y[t,j] = 1 iff an onset at sensor j falls in (t, t+H].
The target lies strictly in the future of the input, so it cannot be computed
from the input by re-applying the labelling rule.
"""
import os
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd

ROOT = os.environ.get("QG_DATA", "data")
SPD = 288                      # steps per day
DROP, MIN_RUN, QUIET, H = 0.45, 3, 6, 3
MAX_FFILL = 6


@dataclass
class Net:
    name: str
    r: np.ndarray              # (T,N) residual, causally filled
    obs: np.ndarray            # (T,N) observed flag
    y: np.ndarray
    risk: np.ndarray
    onsets: list               # [(t,j)]
    A: np.ndarray              # A[j,i]>0: i is immediately downstream of j
    split: tuple               # (train_end, val_end) steps
    speed: np.ndarray
    prof: np.ndarray


def load_speed(name):
    if name == "metrla":
        with h5py.File(f"{ROOT}/metr-la.h5", "r") as f:
            return f["df/block0_values"][:].astype(np.float64), 3      # Thu 2012-03-01
    if name == "pemsbay":
        return pd.read_csv(f"{ROOT}/bay_vel.csv", header=None).values.astype(np.float64), 6  # Sun 2017-01-01
    if name == "pems08":
        return np.load(f"{ROOT}/pems08.npz")["data"][:, :, 2].astype(np.float64), 4  # Fri 2016-07-01
    raise ValueError(name)


def road_distance(name, n):
    """(N,N) directed road distance i->j in metres (inf where not listed)."""
    d = np.full((n, n), np.inf)
    if name == "pems08":
        e = pd.read_csv(f"{ROOT}/pems08_distance.csv")
        d[e["from"].values, e["to"].values] = e["cost"].values
        return d
    if name == "metrla":
        ids = open(f"{ROOT}/ids_la.txt").read().strip().split(",")
        e = pd.read_csv(f"{ROOT}/dist_la.csv")
        e.columns = ["a", "b", "c"]
    else:
        ids = [str(x) for x in pd.read_csv(f"{ROOT}/loc_bay.csv", header=None)[0]]
        e = pd.read_csv(f"{ROOT}/dist_bay.csv", header=None, names=["a", "b", "c"])
    pos = {s: i for i, s in enumerate(ids)}
    a = e.a.astype(int).astype(str).map(pos); b = e.b.astype(int).astype(str).map(pos)
    k = a.notna() & b.notna()
    d[a[k].astype(int), b[k].astype(int)] = e.c[k]
    return d


def downstream_graph(d, k=2, max_m=5000.0):
    """Row j weights its k nearest sensors reachable by driving forward from j,
    skipping sensors that are as close backwards (opposite carriageway)."""
    n = len(d); A = np.zeros((n, n), np.float32)
    for j in range(n):
        fwd = d[j].copy(); fwd[j] = np.inf
        ok = fwd <= max_m
        back = d[:, j]
        ok &= ~(np.isfinite(back) & (back <= fwd))
        c = np.where(ok)[0]
        c = c[np.argsort(fwd[c])][:k]
        if len(c):
            w = np.exp(-(fwd[c] / 2000.0) ** 2) + 1e-3
            A[j, c] = w / w.sum()
    return A


def corr_graph(r, k=4):
    C = np.nan_to_num(np.corrcoef(r.T)); np.fill_diagonal(C, 0)
    A = np.zeros_like(C, dtype=np.float32)
    for i in range(len(C)):
        t = np.argsort(-np.abs(C[i]))[:k]; A[i, t] = np.abs(C[i, t])
    return A / np.maximum(A.sum(1, keepdims=True), 1e-6)


def symmetrise(A):
    B = A + A.T
    return B / np.maximum(B.sum(1, keepdims=True), 1e-6)


def profile(v, obs, dow0, n_train, smooth=1):
    T, N = v.shape
    day = np.arange(T) // SPD; wk = ((day + dow0) % 7) >= 5; slot = np.arange(T) % SPD
    x = np.where(obs, v, np.nan)
    P = np.zeros((2, SPD, N))
    allmed = np.nanmedian(x[:n_train], axis=0)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in (0, 1):
            days = [d for d in range(n_train // SPD) if ((d + dow0) % 7 >= 5) == bool(w)]
            z = np.stack([x[d * SPD:(d + 1) * SPD] for d in days])
            stack = np.concatenate([np.roll(z, s, axis=1) for s in range(-smooth, smooth + 1)])
            P[w] = np.nanmedian(stack, axis=0)
    P = np.where(np.isfinite(P), P, allmed)
    return P[wk.astype(int), slot]


def episodes(r, obs, drop=DROP, min_run=MIN_RUN, quiet=QUIET):
    T, N = r.shape
    low = (r > drop) & obs
    inside = np.zeros((T, N), bool); onsets = []
    for j in range(N):
        t = 0; l = low[:, j]
        while t < T:
            if l[t] and t + min_run <= T and l[t:t + min_run].all():
                onsets.append((t, j)); last = t + min_run - 1; u = last + 1
                while u < T and u - last <= quiet:
                    if l[u]:
                        last = u
                    u += 1
                inside[t:min(last + quiet + 1, T), j] = True
                t = last + quiet + 1
            else:
                t += 1
    return onsets, inside


def load_net(name, drop=DROP, h=H, min_run=MIN_RUN):
    v, dow0 = load_speed(name)
    T = (len(v) // SPD) * SPD; v = v[:T]; N = v.shape[1]
    obs = v > 0
    days = T // SPD
    tr, va = int(round(.6 * days)) * SPD, int(round(.8 * days)) * SPD
    p = np.maximum(profile(v, obs, dow0, tr), 5.0)
    raw = np.where(obs, (p - v) / p, np.nan)
    r = pd.DataFrame(raw).ffill(limit=MAX_FFILL).fillna(0.0).values
    onsets, inside = episodes(raw, obs, drop, min_run)
    y = np.zeros((T, N), bool)
    for t, j in onsets:
        y[max(t - h, 0):t, j] = True
    risk = obs & ~inside
    y &= risk
    d = road_distance(name, N)
    return Net(name, r.astype(np.float32), obs, y, risk, onsets, downstream_graph(d), (tr, va), v, p)
