"""Generate >=20 paper figures (PDF+PNG) from results/results.json."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from data import load_dataset

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "results")
DS = ["metrla", "pemsbay", "pems08"]
LBL = {"metrla": "METR-LA", "pemsbay": "PEMS-BAY", "pems08": "PEMS08"}
COL = {"queueguard": "#0b6e4f", "gru": "#b23a48", "tcn": "#284b8f",
       "logreg": "#888888", "rf": "#e07a1f", "cusum_rule": "#6a4c93",
       "qg_no_cusum": "#c1666b", "qg_no_graph": "#4c956c"}


def save(fig, name, outdir):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(RES, "results.json")) as f:
        R = json.load(f)
    n = 0

    def emit(fig, name):
        nonlocal n
        save(fig, name, outdir); n += 1

    # 1-3: training curves per dataset
    for d in DS:
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for m in ["queueguard", "gru", "tcn"]:
            ax.plot(R["datasets"][d]["models"][m]["history"], label=m, color=COL[m], lw=1.2)
        ax.set_title(f"{LBL[d]} training loss"); ax.set_xlabel("epoch")
        ax.set_ylabel("weighted BCE"); ax.legend(fontsize=7); ax.grid(alpha=.3)
        emit(fig, f"fig_train_{d}")
    # 4-6: ROC curves
    for d in DS:
        z = {m: np.load(os.path.join(RES, f"pred_{d}_{m}.npz")) for m in ["queueguard", "gru", "tcn"]}
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for m, zz in z.items():
            fpr, tpr, _ = roc_curve(zz["y"], zz["p"])
            ax.plot(fpr, tpr, label=m, color=COL[m], lw=1.2)
        ax.plot([0, 1], [0, 1], "k--", lw=.7)
        ax.set_title(f"{LBL[d]} ROC (test)"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=7); ax.grid(alpha=.3)
        emit(fig, f"fig_roc_{d}")
    # 7-9: PR curves
    for d in DS:
        z = {m: np.load(os.path.join(RES, f"pred_{d}_{m}.npz")) for m in ["queueguard", "gru", "tcn"]}
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        for m, zz in z.items():
            pr, rc, _ = precision_recall_curve(zz["y"], zz["p"])
            ax.plot(rc, pr, label=m, color=COL[m], lw=1.2)
        ax.set_title(f"{LBL[d]} PR (test)"); ax.set_xlabel("recall"); ax.set_ylabel("precision")
        ax.legend(fontsize=7); ax.grid(alpha=.3)
        emit(fig, f"fig_pr_{d}")
    # 10: AUPRC comparison bars (all models, grouped by dataset)
    models = ["logreg", "rf", "cusum_rule", "gru", "tcn", "queueguard"]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    x = np.arange(len(models)); w = 0.27
    for i, d in enumerate(DS):
        vals = [R["datasets"][d]["models"][m]["test"]["auprc"] for m in models]
        ax.bar(x + (i - 1) * w, vals, w, label=LBL[d])
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=7)
    ax.set_ylabel("AUPRC"); ax.set_title("Test AUPRC by model"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_auprc_bars")
    # 11: F1 bars
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, d in enumerate(DS):
        vals = [R["datasets"][d]["models"][m]["test"]["f1"] for m in models]
        ax.bar(x + (i - 1) * w, vals, w, label=LBL[d])
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=7)
    ax.set_ylabel("F1"); ax.set_title("Test F1 by model"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_f1_bars")
    # 12: FAR bars
    fig, ax = plt.subplots(figsize=(7, 2.6))
    for i, d in enumerate(DS):
        vals = [R["datasets"][d]["models"][m]["test"]["far_per_hour"] for m in models]
        ax.bar(x + (i - 1) * w, vals, w, label=LBL[d])
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=7)
    ax.set_ylabel("false alarms / hour"); ax.set_title("Test false-alarm rate"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_far_bars")
    # 13: ablation AUPRC
    abl = ["queueguard", "qg_no_cusum", "qg_no_graph"]
    fig, ax = plt.subplots(figsize=(7, 2.6))
    x2 = np.arange(len(abl))
    for i, d in enumerate(DS):
        vals = [R["datasets"][d]["models"][m]["test"]["auprc"] for m in abl]
        ax.bar(x2 + (i - 1) * w, vals, w, label=LBL[d])
    ax.set_xticks(x2); ax.set_xticklabels(["full", "no CUSUM", "no graph"], fontsize=8)
    ax.set_ylabel("AUPRC"); ax.set_title("Ablation: test AUPRC"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_ablation")
    # 14-16 + 17-22: case studies and residual traces per dataset
    for d in DS:
        D = load_dataset(d)
        resid, active, onset = D["resid"], D["active"], D["onset"]
        # pick sensor with most onsets
        j = int(np.argmax(onset.sum(axis=0)))
        t_on = np.where(onset[:, j])[0]
        t0 = max(int(t_on[len(t_on) // 2]) - 30, 0) if len(t_on) else 100
        seg = slice(t0, t0 + 72)
        fig, ax = plt.subplots(figsize=(7, 2.4))
        ax.plot(resid[seg, j], color="#0b6e4f", lw=1.1, label="residual")
        ax.axhline(0.45, color="k", ls="--", lw=.8, label="drop zone (1-0.55)")
        ax.fill_between(np.arange(72), -0.2, 1.2, where=active[seg, j], color="#b23a48", alpha=.18, label="proxy incident")
        ax.set_title(f"{LBL[d]} sensor {j}: residual trace with proxy incident")
        ax.set_xlabel("step (5 min)"); ax.set_ylabel("residual"); ax.legend(fontsize=7); ax.set_ylim(-0.2, 1.2)
        emit(fig, f"fig_case_{d}")
        # heatmap of residuals around an onset, 16 sensors
        fig, ax = plt.subplots(figsize=(7, 2.6))
        im = ax.imshow(resid[t0: t0 + 48, :16].T, aspect="auto", cmap="magma", vmin=0, vmax=0.8)
        ax.set_title(f"{LBL[d]} residual heatmap (16 sensors x 48 steps)")
        ax.set_xlabel("step"); ax.set_ylabel("sensor"); fig.colorbar(im, ax=ax, shrink=.8)
        emit(fig, f"fig_heat_{d}")
        # onset histogram by hour of day
        hours = (np.where(onset.any(axis=1))[0] % 288) // 12
        fig, ax = plt.subplots(figsize=(3.4, 2.4))
        ax.hist(hours, bins=24, color="#284b8f")
        ax.set_title(f"{LBL[d]} onsets by hour"); ax.set_xlabel("hour"); ax.set_ylabel("count")
        emit(fig, f"fig_hour_{d}")
        # score trace for queueguard on test segment
        z = np.load(os.path.join(RES, f"pred_{d}_queueguard.npz"))
        fig, ax = plt.subplots(figsize=(7, 2.4))
        ax.plot(z["p"][:600], color="#0b6e4f", lw=.9, label="QueueGuard score")
        ax.plot(z["y"][:600], color="#b23a48", lw=.9, label="onset label")
        ax.set_title(f"{LBL[d]} test scores (first 600 windows)")
        ax.set_xlabel("window"); ax.set_ylabel("score / label"); ax.legend(fontsize=7)
        emit(fig, f"fig_score_{d}")
    # 23: delay summary
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    vals = [R["datasets"][d]["delay_queueguard"]["mean_steps"] for d in DS]
    ax.bar([LBL[d] for d in DS], vals, color="#0b6e4f")
    ax.set_ylabel("mean delay (steps)"); ax.set_title("QueueGuard detection delay"); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_delay")
    # 24: positive rate / dataset stats
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    vals = [R["datasets"][d]["pos_rate"] * 100 for d in DS]
    ax.bar([LBL[d] for d in DS], vals, color="#e07a1f")
    ax.set_ylabel("positive windows (%)"); ax.set_title("Proxy-onset prevalence"); ax.grid(alpha=.3, axis="y")
    emit(fig, "fig_posrate")
    print("figures:", n)


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "figs")
