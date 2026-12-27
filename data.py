"""Data loading and proxy-incident labelling for QueueGuard experiments.

Datasets (public benchmarks, downloaded beforehand):
  METR-LA  : speed (mph), 207 sensors, 34272 steps at 5 min (h5).
  PEMS-BAY : speed (mph), 325 sensors, 52128 steps at 5 min (h5).
  PEMS08   : flow / occupancy / speed, 170 sensors, 17856 steps at 5 min (npz);
             channel 2 (speed) is used here.

Subset: 32 evenly spaced sensors, first 8640 steps (30 days).
Proxy incident labels (weak labels, disclosed in the paper): for each sensor
and time-of-day slot (288 slots/day), a robust median profile is estimated
from the TRAIN period only.  A step is 'congested-anomalous' when the observed
speed falls below 0.55 x profile for at least 3 consecutive steps.  A window
(past WIN steps, all sensors) is positive when an anomaly ONSET (first step of
a run) occurs at the target sensor within the window's last step; the
multi-sensor variant labels a window positive when any onset occurs.
Zeros in speed series are treated as missing and forward-filled per sensor.
"""
import h5py
import numpy as np

DATA_ROOT = "/home/hatch/workspace/goals/ieee-t-its/hidden_files/data"
N_NODES = 32
N_STEPS = 8640
WIN = 12
DROP_RATIO = 0.55
MIN_RUN = 3


def load_series(name):
    if name == "metrla":
        with h5py.File(f"{DATA_ROOT}/metr_la/metr_la.h5", "r") as f:
            arr = f["data/block0_values"][:].astype(np.float64)
    elif name == "pemsbay":
        with h5py.File(f"{DATA_ROOT}/pems_bay/pems_bay.h5", "r") as f:
            arr = f["data/block0_values"][:].astype(np.float64)
    elif name == "pems08":
        arr = np.load(f"{DATA_ROOT}/pems08/pems08.npz")["data"][:, :, 2].astype(np.float64)
    else:
        raise ValueError(name)
    idx = np.linspace(0, arr.shape[1] - 1, N_NODES).round().astype(int)
    return arr[:N_STEPS, idx]


def ffill(arr):
    out = arr.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        valid = col > 0
        if not valid.any():
            col[:] = np.nanmean(arr[arr > 0]) if (arr > 0).any() else 0.0
            continue
        last = col[valid][0]
        for i in range(len(col)):
            if valid[i]:
                last = col[i]
            else:
                col[i] = last
        out[:, j] = col
    return out


def tod_profile(train):
    """Median speed per (slot-of-day, sensor) from train segment."""
    T, N = train.shape
    days = T // 288
    prof = np.zeros((288, N))
    seg = train[: days * 288].reshape(days, 288, N)
    prof = np.median(seg, axis=0)
    return prof


def residual_and_labels(series, prof):
    T, N = series.shape
    slots = np.arange(T) % 288
    base = prof[slots]
    resid = (base - series) / np.maximum(base, 1.0)  # positive = slower than usual
    low = series < DROP_RATIO * base
    # runs of >= MIN_RUN
    active = np.zeros_like(low)
    for j in range(N):
        run = 0
        for t in range(T):
            run = run + 1 if low[t, j] else 0
            if run >= MIN_RUN:
                active[t - MIN_RUN + 1: t + 1, j] = True
    onset = np.zeros_like(active)
    onset[1:] = active[1:] & ~active[:-1]
    onset[0] = active[0]
    return resid, active, onset


def make_windows(resid, onset):
    """X: (W, WIN, N) residuals; y: 1 if any onset at final step."""
    T = resid.shape[0]
    starts = np.arange(0, T - WIN)
    X = np.stack([resid[s: s + WIN] for s in starts])
    y = onset[WIN - 1: WIN - 1 + len(starts)].any(axis=1).astype(np.int64)
    y_node = onset[WIN - 1: WIN - 1 + len(starts)].astype(np.int64)
    return X, y, y_node


def build_adjacency(resid_train, k=4):
    C = np.corrcoef(resid_train.T)
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 0.0)
    A = np.zeros_like(C)
    for i in range(C.shape[0]):
        top = np.argsort(-np.abs(C[i]))[:k]
        A[i, top] = np.abs(C[i, top])
    A = A + np.eye(A.shape[0])
    return (A / A.sum(axis=1, keepdims=True)).astype(np.float32)


def load_dataset(name):
    series = ffill(load_series(name))
    n_train = int(0.6 * N_STEPS)
    prof = tod_profile(series[:n_train])
    resid, active, onset = residual_and_labels(series, prof)
    X, y, y_node = make_windows(resid, onset)
    A = build_adjacency(resid[:n_train])
    n = len(X)
    itr, iva, ite = int(0.6 * n), int(0.8 * n), n
    return {
        "X": X.astype(np.float32), "y": y, "y_node": y_node,
        "resid": resid, "active": active, "onset": onset, "A": A,
        "split": (itr, iva, ite), "prof": prof, "series": series,
    }
