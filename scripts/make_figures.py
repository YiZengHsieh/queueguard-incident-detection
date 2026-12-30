"""Regenerate every data figure of the paper from the saved results.
usage: python scripts/make_figures.py CACHE_DIR OUT_DIR [name ...]"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from queueguard import data as D, ftaed as X, metrics as E
from scripts.analyse_ftaed import chance
from scripts.summarise_net import load as load_rows

CA, OUT = sys.argv[1], sys.argv[2]; ONLY = set(sys.argv[3:])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Tinos", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42, "axes.linewidth": .6,
                     "lines.linewidth": 1.2, "axes.titlelocation": "left"})
NETS = {"metrla": "METR-LA", "pemsbay": "PEMS-BAY", "pems08": "PEMS08"}
C = {"gbdt_ev": "#0B2545", "full": "#1F5F91", "no_cusum": "#C85A14", "no_graph": "#147355", "neither": "#777777", "page": "#8E5BA6", "gbdt": "#B8860B", "california": "#111111",
     "gwnet": "#A33B5C", "stgcn": "#5B8FB9", "tcn": "#8A8A8A", "clock": "#AAAAAA", "residual": "#777777"}
LAB = {"gbdt_ev": "QueueGuard-T", "full": "QueueGuard", "no_cusum": "w/o CUSUM", "no_graph": "w/o graph", "neither": "w/o both", "page": "Page CUSUM", "gbdt": "GBDT", "california": "California #7",
       "gwnet": "Graph WaveNet", "stgcn": "STGCN", "tcn": "TCN", "clock": "Clock only", "residual": "Residual rule"}
FIGS = {}
fig = lambda f: FIGS.setdefault(f.__name__, f)
letter = lambda ax, s, x=-.16, y=1.06: ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
_n = {}
net = lambda d: _n.setdefault(d, D.load_net(d))
FT = lambda: X.load()


def save(f, n):
    f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight", pad_inches=.02, dpi=300); f.savefig(f"{CA}/{n}.png", bbox_inches="tight", pad_inches=.02, dpi=200); FIGS[n + "_fig"] = f


def speedmap(ax, d, FTd):
    mm = FTd["mm"]; im = ax.pcolormesh(np.arange(X.SPD + 1) / 60 + 4, np.r_[mm - .15, mm[-1] + .15], FTd["speed"][d].T, cmap="cividis", vmin=0, vmax=75, rasterized=True)
    ax.set_ylabel("Mile marker"); ax.set_xlim(4, 12); ax.set_xticks(range(4, 13)); return im


@fig
def motivation():
    FTd = FT(); f, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=.33))
    d = list(FTd["days"]).index(25); im = speedmap(a, d, FTd)
    for e in FTd["events"]:
        if e[0] == d: a.axvline(4 + e[1] / 60, color="white", lw=1.2, ls="--"); a.plot(4 + e[1] / 60, FTd["mm"][-1] + .75, marker="v", color="#C85A14", ms=5, clip_on=False)
    a.set_xlabel("Time of day (h), 25 October 2023"); cb = f.colorbar(im, ax=a, pad=.02); cb.set_label("Speed (mph)"); letter(a, "a", -.12)
    a.annotate("recurrent queue", (7.3, 60), color="white", ha="center", fontsize=7); a.annotate("new queue head", (10.2, 62.0), xytext=(10.98, 57.6), color="k", fontsize=7, ha="center", arrowprops=dict(arrowstyle="->", color="k", lw=.8))
    lags = np.arange(-12, 13); st = {"metrla": "-", "pemsbay": "--", "pems08": ":"}; ALL = {}
    for n in NETS:
        e = net(n); T, N = e.r.shape; O = np.zeros((T, N)); o = np.array(e.onsets); O[o[:, 0], o[:, 1]] = 1; jj, ii = np.where(e.A > 0); base = O.mean()
        r = [(O[max(l, 0):T + min(l, 0)][:, jj] * O[max(-l, 0):T - max(l, 0)][:, ii]).sum() / O[:, ii].sum() / base for l in lags]
        b.plot(lags * 5, r, st[n], color="#1F5F91", label=NETS[n], marker="o", ms=2); ALL[n] = r
    b.set_yscale("log"); b.axvline(0, color="0.6", lw=.7); b.set_xlabel("Onset at $j$ minus downstream onset (min)"); b.set_ylabel("Onset rate / base rate"); b.set_ylim(1, 300)
    b.legend(loc="upper left", handlelength=2.6); letter(b, "b", -.2); json.dump({k: [float(x) for x in v] for k, v in ALL.items()}, open(f"{CA}/onset_lag.json", "w"))
    save(f, "motivation")


@fig
def cusum_trace():
    import torch
    from queueguard import models as M
    e = net("metrla"); m = M.QueueGuard(e.r.shape[1], e.A); m.load_state_dict(torch.load(f"{CA}/pred/metrla_full_0.pt")); m.eval(); dl, lam, a, b0 = m.cs.params()
    te = e.split[1]; o = [(t, j) for t, j in e.onsets if t >= te]; best = None
    def page(x):
        s = np.zeros(len(x)); c = 0
        for i, v in enumerate(x): c = max(0, c + v - .1); s[i] = c
        return s
    # a representative test day: the sensor-day with exactly two onsets, the first episode long, and full observation
    for t, j in o:
        k = t // 288 * 288; ds = [u for u, q in o if q == j and k <= u < k + 288]
        if len(ds) == 2 and e.obs[k:k + 288, j].all() and 60 < ds[0] - k and ds[1] - k < 260 and ds[1] - ds[0] > 60: best = (k, j, ds); break
    k, j, ds = best; r = e.r[k:k + 288]; h = np.arange(288) / 12
    s = m.cs(torch.as_tensor(r[None]))[0, :, j].detach().numpy(); p = page(r[:, j])
    f, ax = plt.subplots(2, 1, figsize=(3.5, 2.7), sharex=True, gridspec_kw=dict(hspace=.16))
    ax[0].plot(h, r[:, j], color="0.25", lw=.9); ax[0].axhline(.45, color="0.5", ls=":", lw=.8); ax[0].text(.3, .5, "0.45", fontsize=7); ax[0].set_ylabel("Residual $r$")
    ax[1].plot(h, p / p.max(), color=C["page"], ls="--", label="Page"); ax[1].plot(h, s / s.max(), color=C["full"], label="Learned leaky, resetting"); ax[1].set_ylabel("Relative state"); ax[1].set_xlabel("Time of day (h)")
    for x in ax:
        for u in ds: x.axvline((u - k) / 12, color="#C85A14", lw=.9)
        x.set_xlim(0, 24)
    ax[1].legend(loc="upper left", bbox_to_anchor=(0, 1.04)); ax[1].set_ylim(0, 1.05); letter(ax[0], "a", -.17, .92); letter(ax[1], "b", -.17, .92)
    json.dump(dict(sensor=int(j), day=int(k // 288), onsets=[int(u - k) for u in ds]), open(f"{CA}/trace.json", "w")); save(f, "cusum_trace")


@fig
def net_curves():
    f, ax = plt.subplots(1, 3, figsize=(7.16, 2.25), gridspec_kw=dict(wspace=.24)); q = np.array([.005, .01, .02, .05, .1, .2, .4])
    for x, d, l in zip(ax, NETS, "abc"):
        e = net(d); b = e.split[1]; o = [(t - b, j) for t, j in e.onsets if t >= b]
        for m, s in (("tcn", ":"), ("gwnet", "--"), ("gbdt", "-."), ("full", "-"), ("gbdt_ev", "-")):
            p = f"{CA}/pred/{d}_{m}_0.npz"
            if not os.path.exists(p): continue
            S = np.load(p)["s"].astype(np.float32); S = S + np.random.default_rng(0).random(S.shape).astype(np.float32) * 1e-7
            y = [E.event_stats(S, e.risk[b:], o, E.thr_at_far(S, e.risk[b:], o, t))["dr"] for t in q]
            x.plot(q, np.array(y) * 100, s, color=C[m], marker="o", ms=2.2, label=LAB[m], lw=1.8 if m in ("full", "gbdt_ev") else 1.1)
        x.set_xscale("log"); x.set_title(NETS[d]); x.set_xlabel("False alarms per sensor-day"); x.set_xticks([.005, .02, .1, .4], ["0.005", "0.02", "0.1", "0.4"]); x.minorticks_off(); x.set_ylim(0); letter(x, l, -.17)
    ax[0].set_ylabel("Onsets warned (%)"); h, l = ax[0].get_legend_handles_labels(); f.legend(h[::-1], l[::-1], loc="upper center", ncols=6, bbox_to_anchor=(.5, -.06)); save(f, "net_curves")


@fig
def ablation():
    R = load_rows(glob.glob(f"{CA}/net_[A-H].jsonl")); order = ["full", "no_lag", "down_only", "sym_graph", "corr_graph", "no_reset", "no_leak", "page", "no_norm", "no_cusum", "no_graph", "neither"]
    nm = {"full": "QueueGuard", "no_lag": "no lag kernel", "down_only": "downstream only", "sym_graph": "undirected road graph", "corr_graph": "correlation graph", "no_reset": "no reset gate", "no_leak": "no forgetting",
          "page": "Page recursion", "no_norm": "no channel norm", "no_cusum": "no CUSUM", "no_graph": "no graph", "neither": "neither"}
    f, ax = plt.subplots(1, 3, figsize=(7.16, 2.55), sharey=True, gridspec_kw=dict(wspace=.1))
    for x, d, l in zip(ax, NETS, "abc"):
        base = np.mean([r["ap"] for r in R if r["data"] == d and r["model"] == "full" and r["drop"] == .45 and r["h"] == 3]); x.axvline(0, color="0.6", lw=.8)
        for i, m in enumerate(order):
            v = np.array([r["ap"] for r in R if r["data"] == d and r["model"] == m and r["drop"] == .45 and r["h"] == 3])
            if not len(v): continue
            c = C["full"] if m == "full" else (C["no_cusum"] if m in ("no_reset", "no_leak", "page", "no_cusum") else C["no_graph"] if m in ("no_lag", "down_only", "sym_graph", "corr_graph", "no_graph") else "0.45")
            mk = "o" if c == C["full"] else "s" if c == C["no_cusum"] else "^" if c == C["no_graph"] else "D"
            x.plot((v - base) * 100, np.full(len(v), i) + np.linspace(-.16, .16, len(v)), mk, ms=2.6, color=c, alpha=.55, mew=0); x.plot([(v.mean() - base) * 100] * 2, [i - .33, i + .33], color=c, lw=1.8)
        x.set_title(f"{NETS[d]} (full: {base:.3f})"); x.set_xlabel("AUPRC change ($\\times 10^{-2}$)"); x.grid(axis="y", lw=.3, alpha=.6); x.set_axisbelow(True); letter(x, l, -.02, 1.1)
    ax[0].set_yticks(range(len(order)), [nm[m] for m in order]); ax[0].invert_yaxis(); save(f, "ablation")


@fig
def learned():
    R = load_rows([f"{CA}/net_A.jsonl"]); f, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.75), gridspec_kw=dict(wspace=.45)); st = {"metrla": "-", "pemsbay": "--", "pems08": ":"}; J = {}
    for d in NETS:
        q = [r["cusum"] for r in R if r["model"] == "full" and r["data"] == d]; lam = np.sort(np.concatenate([x["lam"] for x in q])); k = np.array([x["kappa"] for x in q])
        a.plot(lam, np.linspace(0, 1, len(lam)), st[d], color=C["full"], label=NETS[d]); b.plot(np.arange(k.shape[1]) * 5, k.mean(0), st[d], color=C["no_graph"], marker="o", ms=2.2)
        J[d] = dict(lam_med=float(np.median(lam)), lam_iqr=np.quantile(lam, [.25, .75]).tolist(), delta_med=float(np.median(np.concatenate([x["delta"] for x in q]))), b=float(np.mean([x["b"] for x in q])), a=float(np.mean([x["a"] for x in q])), kappa=k.mean(0).tolist())
    a.set_xlabel("Forgetting factor $\\lambda_j$"); a.set_ylabel("Share of sensors"); b.set_xlabel("Lag $\\ell$ (min)"); b.set_ylabel("Kernel weight $\\kappa_\\ell$"); b.set_ylim(0); b.set_xticks([0, 10, 20])
    h, l = a.get_legend_handles_labels(); f.legend(h, l, loc="upper center", ncols=3, bbox_to_anchor=(.5, -.12), handlelength=2.4, columnspacing=1.2); letter(a, "a", -.42); letter(b, "b", -.42); json.dump(J, open(f"{CA}/learned.json", "w")); save(f, "learned")


@fig
def ft_curves():
    FTd = FT(); y = X.labels(FTd["events"]); rep = [e for e in FTd["events"] if e[2] == "report"]; Z = np.load(f"{CA}/ft_cv.npz"); g = np.linspace(.05, 1.5, 30)
    f, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw=dict(wspace=.22), sharey=True); ch = [chance(y, rep, t, 150) for t in g]
    def cur(m):
        o = []
        for k in Z.files:
            if k.rsplit("_", 1)[0] == m:
                c = X.curve(Z[k], y, rep); o.append([c[c[:, 1] <= t, 2].max() if (c[:, 1] <= t).any() else 0 for t in g])
        return np.array(o) * 100
    for x, ms, l, t in ((ax[0], (("clock", ":"), ("tcn", "-."), ("gwnet", "--"), ("gbdt", "-."), ("california", "--"), ("full", "-"), ("gbdt_ev", "-")), "a", "Against other detectors"), (ax[1], (("neither", ":"), ("page", "-."), ("no_graph", "--"), ("no_cusum", "--"), ("full", "-")), "b", "Ablations")):
        x.plot(g, np.array(ch) * 100, color="0.75", lw=3, label="Random alarms")
        for m, s in ms:
            c = cur(m)
            if not len(c): continue
            x.plot(g, c.mean(0), s, color=C[m], label=LAB[m], lw=1.8 if m in ("full", "gbdt_ev") else 1.2)
            if len(c) > 1 and m == "full": x.fill_between(g, c.min(0), c.max(0), color=C[m], alpha=.15, lw=0)
        x.set_xlabel("False alarms per hour (corridor)"); x.set_title(t); x.set_xlim(0, 1.5); x.set_ylim(0, 100); x.grid(lw=.3, alpha=.5); letter(x, l, -.1)
        h, q = x.get_legend_handles_labels(); x.legend(h[::-1], q[::-1], loc="upper center", bbox_to_anchor=(.5, -.2), ncols=3, columnspacing=1.4)
    ax[0].set_ylabel("Reported crashes detected (%)"); save(f, "ft_curves")


@fig
def ft_case():
    FTd = FT(); y = X.labels(FTd["events"]); rep = [e for e in FTd["events"] if e[2] == "report"]; Z = np.load(f"{CA}/ft_cv.npz"); S = Z["full_0"]; K = Z["california_0"]
    th = X.at_far(S, y, rep, .5)["thr"]; tk = X.at_far(K, y, rep, .5)["thr"]; ds = [list(FTd["days"]).index(q) for q in (25, 22)]
    f, ax = plt.subplots(2, 2, figsize=(7.16, 3.3), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1], hspace=.14, wspace=.2)); h = np.arange(X.SPD) / 60 + 4; J = {}
    for c, d in enumerate(ds):
        a, b = ax[:, c]; im = speedmap(a, d, FTd); a.set_title(f"{FTd['days'][d]} October 2023"); al, ak = X.alarms(S[d], th), X.alarms(K[d], tk)
        b.plot(h, S[d], color=C["full"], lw=.9, label="QueueGuard score"); b.axhline(th, color=C["full"], ls=":", lw=.9, label="Threshold"); b.set_ylim(0, 1.22); b.set_yticks([0, .5, 1]); b.set_xlabel("Time of day (h)")
        b.plot(h[al], [1.13] * len(al), "v", color=C["full"], ms=4, label="QueueGuard alarm"); b.plot(h[ak], [1.04] * len(ak), "x", color="k", ms=3.5, label="California #7 alarm")
        for e in FTd["events"]:
            if e[0] == d:
                lo, hi = X.window(e); b.axvspan(4 + lo / 60, 4 + hi / 60, color="#C85A14", alpha=.16, lw=0); a.axvline(4 + e[1] / 60, color="white", ls="--", lw=1)
        letter(a, "ab"[c], -.13); letter(b, "cd"[c], -.13); J[int(FTd["days"][d])] = dict(events=[(e[1], e[2]) for e in FTd["events"] if e[0] == d], qg=al, cal=ak)
        if c: a.set_ylabel(""); b.set_ylabel("")
        else: b.set_ylabel("Score quantile")
    cb = f.colorbar(im, ax=ax[:, 1].tolist() + ax[:, 0].tolist(), pad=.015, fraction=.02, aspect=35); cb.set_label("Speed (mph)")
    hh, l = ax[1, 0].get_legend_handles_labels(); f.legend(hh, l, loc="upper center", ncols=4, bbox_to_anchor=(.48, .02)); json.dump(J, open(f"{CA}/case.json", "w")); save(f, "ft_case")


if __name__ == "__main__":
    for n, f in list(FIGS.items()):
        if not ONLY or n in ONLY: f(); print(n)
