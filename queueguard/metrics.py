"""Ranking and event-level metrics for the onset-warning task."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def to_alarms(score, risk, thr, refractory=6):
    """First-alarm logic: a sensor that has alarmed is silent for `refractory` steps
    unless it leaves the at-risk state first.  Returns arrays (t,j)."""
    T, N = score.shape; over = (score >= thr) & risk
    last = np.full(N, -10**9); at, aj = [], []
    for t in np.where(over.any(1))[0]:
        j = np.where(over[t] & (t - last >= refractory))[0]
        if len(j):
            last[j] = t; at.append(np.full(len(j), t)); aj.append(j)
    if not at:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(at), np.concatenate(aj)


def event_stats(score, risk, onsets, thr, h=3, refractory=6):
    """DR: onsets preceded by an alarm raised within h steps. FA: alarms with no onset in (t,t+h]."""
    T, N = score.shape
    nxt = np.full((T + 1, N), 10**9)
    on = np.zeros((T, N), bool)
    for t, j in onsets:
        on[t, j] = True
    for t in range(T - 1, -1, -1):
        nxt[t] = np.where(on[t], t, nxt[t + 1])
    at, aj = to_alarms(score, risk, thr, refractory)
    lead = nxt[np.minimum(at + 1, T), aj] - at if len(at) else np.zeros(0)
    good = lead <= h
    hit = {}
    for t, j, l in zip(at[good], aj[good], lead[good]):
        key = (int(t + l), int(j)); hit[key] = max(hit.get(key, 0), int(l))
    return dict(dr=len(hit) / max(len(onsets), 1), fa=int((~good).sum()),
                far_sensor_day=float((~good).sum() / (N * T / 288)), far_net_hour=float((~good).sum() / (T / 12)),
                lead=float(np.mean(list(hit.values()))) if hit else float("nan"), hits=hit)


def thr_at_far(score, risk, onsets, target, h=3, it=18):
    """Smallest threshold whose false-alarm rate (per sensor-day) does not exceed target."""
    v = score[risk]; lo, hi = 0.0, 1.0
    best = float(v.max()) + 1e-6
    for _ in range(it):
        q = (lo + hi) / 2; thr = float(np.quantile(v, 1 - (1 - q) ** 3)) if q < 1 else best
        if event_stats(score, risk, onsets, thr, h)["far_sensor_day"] <= target:
            best = thr; hi = q
        else:
            lo = q
    return best


def rank(score, y, risk):
    s, t = score[risk], y[risk]
    return float(roc_auc_score(t, s)), float(average_precision_score(t, s))
