"""Train QueueGuard + baselines on the three subsets; save results/results.json.

Settings: seed 42, CPU single thread, Adam lr 1e-3, 25 epochs, batch 256,
class-weighted BCE (pos_weight from train split).  Classical baselines:
logistic regression and random forest on window statistics, plus a fixed
CUSUM threshold rule.  Metrics: AUROC, AUPRC, F1 (threshold tuned on val),
false alarms per hour (network level, 5-min steps), mean detection delay
(steps from onset until first alarm within the active run, test period).
"""
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
torch.set_num_threads(1)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             roc_auc_score)

from data import load_dataset
from model import GRUClassifier, QueueGuard, TCNLite

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "results")
DS = ["metrla", "pemsbay", "pems08"]
SEED = 42
EPOCHS = 25
BS = 256


def stats_features(X):
    m = X.mean(axis=1); mx = X.max(axis=1); sd = X.std(axis=1)
    last = X[:, -1]; slope = X[:, -1] - X[:, 0]
    return np.concatenate([m, mx, sd, last, slope], axis=1)


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.0,
        "auprc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "far_per_hour": float(pred[y == 0].mean() * 12) if (y == 0).any() else 0.0,
    }


def best_thr(y, p):
    ths = np.quantile(p, np.linspace(0.5, 0.999, 60))
    return float(max(ths, key=lambda t: f1_score(y, (p >= t).astype(int), zero_division=0)))


def train_torch(make_model, D, seed=SEED):
    torch.manual_seed(seed); np.random.seed(seed)
    X, y, (itr, iva, ite) = D["X"], D["y"], D["split"]
    mu, sd = X[:itr].mean(), X[:itr].std() + 1e-6
    Xn = (X - mu) / sd
    model = make_model()
    pw = torch.tensor([(y[:itr] == 0).sum() / max((y[:itr] == 1).sum(), 1)], dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xn); yt = torch.tensor(y, dtype=torch.float32)
    hist = []
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(itr)
        tot = 0.0
        for i in range(0, itr, BS):
            b = perm[i: i + BS]
            opt.zero_grad()
            out = model(Xt[b])
            loss = lossf(out, yt[b])
            loss.backward(); opt.step()
            tot += float(loss) * len(b)
        hist.append(tot / itr)
    model.eval()
    with torch.no_grad():
        pv = torch.sigmoid(model(Xt[itr:iva])).numpy()
        pt = torch.sigmoid(model(Xt[iva:])).numpy()
    return pv, pt, hist


def cusum_rule(D):
    """Fixed CUSUM on residuals with drift 0.05, threshold tuned on val."""
    X, y, (itr, iva, ite) = D["X"], D["y"], D["split"]
    s = np.maximum.accumulate(np.cumsum(np.maximum(X - 0.05, -0.02), axis=1), axis=1)
    score = s.max(axis=(1, 2))
    return score[itr:iva], score[iva:]


def detection_delay(D, alarm_series):
    """alarm_series: bool per test step (network). Delay in steps for onsets
    whose active run receives an alarm; missed runs counted separately."""
    _, iva, _ = D["split"]
    onset = D["onset"][ite - 1:] if False else D["onset"]
    active = D["active"]
    T = active.shape[0]
    delays, missed = [], 0
    # scan runs per sensor on the full timeline, keep runs starting in test part
    test_start = iva
    for j in range(active.shape[1]):
        t = 0
        while t < T:
            if active[t, j] and (t == 0 or not active[t - 1, j]):
                start = t
                while t < T and active[t, j]:
                    t += 1
                end = t
                if start >= test_start - 12:
                    seg = alarm_series[max(start, 0): end]
                    hits = np.where(seg)[0]
                    if len(hits):
                        delays.append(int(hits[0]))
                    else:
                        missed += 1
            else:
                t += 1
    return (float(np.mean(delays)) if delays else float("nan"),
            int(missed), int(len(delays)))


def main():
    os.makedirs(RES, exist_ok=True)
    R = {"seed": SEED, "epochs": EPOCHS, "datasets": {}}
    for name in DS:
        t0 = time.time()
        D = load_dataset(name)
        X, y, (itr, iva, ite) = D["X"], D["y"], D["split"]
        entry = {"n_windows": int(len(X)), "pos_rate": float(y.mean()),
                 "n_nodes": int(X.shape[2]), "models": {}}
        # classical baselines
        F = stats_features(X)
        mu, sd = F[:itr].mean(0), F[:itr].std(0) + 1e-6
        Fn = (F - mu) / sd
        for cname, clf in [("logreg", LogisticRegression(max_iter=500, class_weight="balanced")),
                           ("rf", RandomForestClassifier(n_estimators=200, n_jobs=1,
                                                         class_weight="balanced", random_state=SEED))]:
            clf.fit(Fn[:itr], y[:itr])
            pv = clf.predict_proba(Fn[itr:iva])[:, 1]
            pt = clf.predict_proba(Fn[iva:])[:, 1]
            thr = best_thr(y[itr:iva], pv)
            entry["models"][cname] = {"val": metrics(y[itr:iva], pv, thr),
                                      "test": metrics(y[iva:], pt, thr), "thr": thr}
        sv, st = cusum_rule(D)
        thr = best_thr(y[itr:iva], sv)
        entry["models"]["cusum_rule"] = {"val": metrics(y[itr:iva], sv, thr),
                                         "test": metrics(y[iva:], st, thr), "thr": float(thr)}
        # torch models
        makers = {
            "queueguard": lambda: QueueGuard(X.shape[2], D["A"]),
            "qg_no_cusum": lambda: QueueGuard(X.shape[2], D["A"], use_cusum=False),
            "qg_no_graph": lambda: QueueGuard(X.shape[2], D["A"], use_graph=False),
            "gru": lambda: GRUClassifier(X.shape[2]),
            "tcn": lambda: TCNLite(X.shape[2]),
        }
        test_probs = {}
        for mname, mk in makers.items():
            pv, pt, hist = train_torch(mk, D)
            thr = best_thr(y[itr:iva], pv)
            entry["models"][mname] = {"val": metrics(y[itr:iva], pv, thr),
                                      "test": metrics(y[iva:], pt, thr), "thr": thr,
                                      "history": hist}
            test_probs[mname] = pt
            np.savez(os.path.join(RES, f"pred_{name}_{mname}.npz"),
                     y=y[iva:], p=pt)
        # detection delay for queueguard vs cusum rule (window alarms -> step alarms)
        alarm = np.zeros(D["active"].shape[0], dtype=bool)
        thr = entry["models"]["queueguard"]["thr"]
        ends = np.arange(iva, iva + len(test_probs["queueguard"])) + 11
        alarm[ends] = test_probs["queueguard"] >= thr
        dly, missed, found = detection_delay(D, alarm)
        entry["delay_queueguard"] = {"mean_steps": dly, "missed_runs": missed, "found_runs": found}
        entry["seconds"] = time.time() - t0
        R["datasets"][name] = entry
        print(name, "done", entry["seconds"], flush=True)
    with open(os.path.join(RES, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    print("ALL DONE")


if __name__ == "__main__":
    main()
