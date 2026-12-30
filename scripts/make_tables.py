"""Write the LaTeX tables and numbers.json from the saved results, so that no number is typed by hand.
usage: python scripts/make_tables.py CACHE_DIR OUT_DIR"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from queueguard import ftaed as X
from scripts.analyse_ftaed import TARGETS, chance, summarise
from scripts.summarise_net import load, table

CA, OUT = sys.argv[1], sys.argv[2]; NETS = ["metrla", "pemsbay", "pems08"]; NUM = {}
LAB = dict(residual="Residual rule", snd="SND", cusum_rule="Fixed CUSUM", california="California \\#7", clock="Clock only", logreg="Logistic regression", gbdt="GBDT", tcn="TCN", gru="GRU", stgcn="STGCN",
           gwnet="Graph WaveNet", full="\\textbf{QueueGuard}", no_cusum="\\quad w/o CUSUM", no_graph="\\quad w/o graph", neither="\\quad w/o both", page="\\quad Page CUSUM", gbdt_ev="\\textbf{QueueGuard-T}", gbdt_page="\\quad trees + Page CUSUM",
           no_lag="\\quad no lag kernel", down_only="\\quad downstream only", sym_graph="\\quad undirected graph", no_leak="\\quad no forgetting", no_reset="\\quad no reset gate", corr_graph="\\quad correlation graph", no_norm="\\quad no channel norm")
pm = lambda v, k=1, d=3: (f"{v[0]*k:.{d}f}" + (f"\\,{{\\scriptsize$\\pm${v[1]*k:.{d}f}}}" if v[2] > 1 else ""))


def boldmax(rows, col, sel):
    b = max(rows[m][col][0] for m in sel if m in rows); return {m for m in sel if m in rows and round(rows[m][col][0], 3) == round(b, 3)}


R = load(glob.glob(f"{CA}/net_[A-H].jsonl")); KS = ["auroc", "ap", "mt0.05.dr", "mt0.1.dr", "mt0.2.dr", "mt0.1.lead", "op0.1.dr", "op0.1.far_sensor_day", "val_ap"]; T = table(R, KS)
NUM["net"] = {f"{d}/{m}": {k: v[k] for k in KS} for (d, m), v in T.items()}
main = ["residual", "snd", "cusum_rule", "logreg", "gbdt", "tcn", "gru", "stgcn", "gwnet", "full", "no_cusum", "page", "no_graph", "sym_graph", "neither", "gbdt_ev", "gbdt_page"]
L = []
for m in main:
    if m in ("full", "gbdt_ev"): L.append("\\midrule")
    c = [LAB[m]]
    for d in NETS:
        v = T.get((d, m)); rows = {q: T[(d, q)] for q in main if (d, q) in T}
        if v is None: c += ["--"] * 3; continue
        for k, kk, dd in (("auroc", 1, 3), ("ap", 1, 3), ("mt0.1.dr", 100, 1)):
            s = pm(v[k], kk, dd); c.append(f"\\textbf{{{s}}}" if m in boldmax(rows, k, main) else s)
    L.append(" & ".join(c) + " \\\\")
open(f"{OUT}/tab_net.tex", "w").write("\n".join(L) + "\n")

L = []                                               # thresholds carried over from validation
for m in ("logreg", "gbdt", "gwnet", "full", "gbdt_ev"):
    c = [LAB[m].replace("\\quad ", "")]
    for d in NETS:
        v = T.get((d, m)); c += ["--"] * 3 if v is None else [f"{v['op0.1.far_sensor_day'][0]:.3f}", f"{v['op0.1.dr'][0]*100:.1f}", f"{v['mt0.1.lead'][0]*5:.1f}"]
    L.append(" & ".join(c) + " \\\\")
open(f"{OUT}/tab_transfer.tex", "w").write("\n".join(L) + "\n")

L = []                                               # label sensitivity
for dr, h, nm in ((.45, 3, "$\\rho{=}0.45$, $H{=}15$ min"), (.35, 3, "$\\rho{=}0.35$, $H{=}15$ min"), (.55, 3, "$\\rho{=}0.55$, $H{=}15$ min"), (.45, 6, "$\\rho{=}0.45$, $H{=}30$ min")):
    t = table([r for r in R if r["seed"] < 3], ["ap"], dr, h); c = [nm]
    for d in ("metrla", "pemsbay"):
        for m in ("full", "no_cusum", "no_graph", "neither"):
            v = t.get((d, m)); c.append("--" if v is None else f"{v['ap'][0]:.3f}"); NUM.setdefault("sens", {})[f"{d}/{m}/{dr}/{h}"] = None if v is None else v["ap"]
    L.append(" & ".join(c) + " \\\\")
open(f"{OUT}/tab_sens.tex", "w").write("\n".join(L) + "\n")

F, y, FT, rep, man = summarise(f"{CA}/ft_cv.npz"); K = ["auroc", "auprc"] + [f"{a}{t}" for t in TARGETS for a in ("dr", "mttd", "all")]
S = {m: {k: (float(np.nanmean([r[k] for r in v])), float(np.nanstd([r[k] for r in v], ddof=1)) if len(v) > 1 else 0., len(v)) for k in K} for m, v in F.items()}
if len(S.get("gbdt", {})): S["gbdt"] = {k: (v[0], 0., 1) for k, v in S["gbdt"].items()}
NUM["ft"] = S; NUM["ft_meta"] = dict(reports=len(rep), manual=len(man), clean_hours=float((y == 0).sum() / 60), chance={t: chance(y, rep, t) for t in TARGETS})
base = ["clock", "residual", "snd", "cusum_rule", "california", "gbdt", "tcn", "gru", "stgcn", "gwnet", "gbdt_ev", "full"]; abl = ["no_cusum", "page", "no_leak", "no_reset", "no_graph", "no_lag", "down_only", "sym_graph", "neither"]
L = ["Random alarms & 0.500 & -- & " + " & ".join(f"{NUM['ft_meta']['chance'][t]*100:.1f} & --" for t in TARGETS) + " \\\\"]
for m in base + abl:
    if m not in S: continue
    if m in ("gbdt_ev", "gbdt"): L.append("\\midrule")
    c = [LAB[m]]
    for k in ["auroc", "auprc"] + [f"{a}{t}" for t in TARGETS for a in ("dr", "mttd")]:
        s = pm(S[m][k], 100 if k.startswith("dr") else 1, 1 if k[0] in "dm" else 3).replace("-", "$-$") ; c.append(f"\\textbf{{{s}}}" if not k.startswith("mttd") and m in boldmax(S, k, base + abl) else s)
    L.append(" & ".join(c) + " \\\\")
open(f"{OUT}/tab_ft.tex", "w").write("\n".join(L) + "\n")

# day-block bootstrap of seed-averaged differences (thresholds re-derived in every replicate)
Z = np.load(f"{CA}/ft_cv.npz"); rng = np.random.default_rng(1); avg = lambda m: [Z[k] for k in Z.files if k.rsplit("_", 1)[0] == m][: 1 if m == "gbdt" else 5]
ref = {m: avg(m) for m in ("full", "gbdt_ev", "gwnet", "tcn", "california", "gbdt", "clock", "no_cusum", "no_graph", "neither", "page", "no_lag", "no_reset")}
from sklearn.metrics import average_precision_score, roc_auc_score
def precompute(s):
    """Per-day false alarms and detected reports on a fixed threshold grid; replicates then only sum over days."""
    th = np.unique(np.quantile(s, np.linspace(0, 1, 300))); fa, hit = np.zeros((20, len(th))), np.zeros((20, len(th)))
    for i, t in enumerate(th):
        for d in range(20):
            r = X.evaluate(s, y, rep, t, [d]); fa[d, i] = r["fa"]; hit[d, i] = sum(q is not None for _, q in r["det"])
    return s, fa, hit
hrs = (y == 0).sum(1) / 60; nev = np.array([sum(e[0] == d for e in rep) for d in range(20)])
def stat(P, days):
    s, fa, hit = P; k = y[days] >= 0; far = fa[days].sum(0) / hrs[days].sum(); dr = hit[days].sum(0) / max(nev[days].sum(), 1)
    return [roc_auc_score(y[days][k], s[days][k]), average_precision_score(y[days][k], s[days][k])] + [dr[far <= t].max() if (far <= t).any() else 0 for t in (.25, .5)]
ref = {m: [precompute(s) for s in v] for m, v in ref.items()}
B = {m: [] for m in ref}
for b in range(2000):
    days = rng.integers(0, 20, 20)
    for m, ss in ref.items(): B[m].append(np.mean([stat(q, days) for q in ss], 0))
B = {m: np.array(v) for m, v in B.items()}; NUM["boot"] = {}
for m in ref:
    if m == "full": NUM["boot"]["full"] = {k: np.quantile(B[m][:, i], [.025, .975]).tolist() for i, k in enumerate(("auroc", "auprc", "dr0.25", "dr0.5"))}; continue
    D_ = B["full"] - B[m]; NUM["boot"][m] = {k: [S["full"][k][0] - S[m][k][0]] + np.quantile(D_[:, i], [.025, .975]).tolist() for i, k in enumerate(("auroc", "auprc", "dr0.25", "dr0.5"))}
NUM["boot_T"] = {m: {k: [S["gbdt_ev"][k][0] - S[m][k][0]] + np.quantile((B["gbdt_ev"] - B[m])[:, i], [.025, .975]).tolist() for i, k in enumerate(("auroc", "auprc", "dr0.25", "dr0.5"))} for m in ref if m != "gbdt_ev"}
for f in ("ft_occ", "ft_off"):
    if os.path.exists(f"{CA}/{f}.npz"):
        q, *_ = summarise(f"{CA}/{f}.npz", None if f == "ft_occ" else [i for i, d in enumerate(FT["days"]) if d in (10, 11, 15, 16, 25)])
        NUM[f] = {m: {k: (float(np.nanmean([r[k] for r in v])), float(np.nanstd([r[k] for r in v])), len(v)) for k in K} for m, v in q.items()}
L = []; sg = lambda v, k, d: f"{v*k:+.{d}f}".replace("-", "$-$").replace("+", "$+$")
for m, nm in (("california", "California \\#7"), ("gbdt_ev", "QueueGuard-T"), ("gbdt", "GBDT"), ("gwnet", "Graph WaveNet"), ("tcn", "TCN"), ("clock", "Clock only"), ("no_cusum", "w/o CUSUM"), ("page", "Page CUSUM"), ("no_reset", "no reset gate"), ("no_graph", "w/o graph"), ("no_lag", "no lag kernel"), ("neither", "w/o both")):
    b = NUM["boot"][m]; c = [nm] + [f"{sg(b[q][0], k, d)} [{sg(b[q][1], k, d)}, {sg(b[q][2], k, d)}]" for q, k, d in (("auprc", 1, 3), ("dr0.25", 100, 1))]
    if m == "no_cusum": L.append("\\midrule")
    L.append(" & ".join(c) + " \\\\")
open(f"{OUT}/tab_boot.tex", "w").write("\n".join(L) + "\n")
json.dump(NUM, open(f"{CA}/numbers.json", "w"), indent=1, default=float); print("tables written")
