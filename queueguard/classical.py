"""Classical and tabular detectors.  All return a score per (t, sensor); higher = more alarming."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

squash = lambda s: 1 / (1 + np.exp(-s))


def residual_rule(r):
    return squash(4 * r)


def page_cusum(r, delta, day=None):
    """Page recursion with fixed drift; `day` = steps per day (state restarts daily) or None."""
    s = np.zeros_like(r); c = np.zeros(r.shape[1:], r.dtype)
    for t in range(len(r)):
        if day and t % day == 0:
            c = np.zeros_like(c)
        c = np.maximum(0, c + r[t] - delta); s[t] = c
    return np.log1p(s) / 10


def snd(speed, win):
    """Standard normal deviate of speed against its trailing window (Dudek et al.)."""
    d = pd.DataFrame(speed); m = d.rolling(win, min_periods=3).mean().shift(1); s = d.rolling(win, min_periods=3).std().shift(1)
    return squash(((m - d) / (s + 1.0)).fillna(0).values / 2)


def lag(x, l):
    return np.concatenate([np.repeat(x[:1], l, 0), x[:-l]]) if l else x


def tab_features(r, A, lags=(0, 1, 2, 3, 6, 11)):
    """Own residual history plus the same history at downstream and upstream neighbours."""
    up = A.T / np.maximum(A.T.sum(1, keepdims=True), 1e-6)
    f = []
    for x in (r, r @ A.T, r @ up.T):
        f += [lag(x, l) for l in lags]
        z = np.stack([lag(x, l) for l in range(12)]); f += [z.mean(0), z.max(0), z.std(0)]
    return np.stack(f, -1).astype(np.float32)


def fit_tab(kind, net, seed, max_neg=200_000, extra=None):
    rng = np.random.default_rng(seed); tr, _ = net.split
    X = tab_features(net.r, net.A)
    if extra is not None:
        X = np.concatenate([X, extra], -1)
    k = net.risk[:tr]; y = net.y[:tr][k]; Xt = X[:tr][k]
    neg = np.where(~y)[0]; neg = rng.choice(neg, min(max_neg, len(neg)), replace=False); idx = np.concatenate([np.where(y)[0], neg])
    m = (make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)) if kind == "logreg" else
         HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=31, l2_regularization=1.0,
                                        early_stopping=True, random_state=seed))
    m.fit(Xt[idx], y[idx])
    T, N, C = X.shape; return m.predict_proba(X.reshape(-1, C))[:, 1].reshape(T, N)
