"""Run one or more (dataset, model, seed) jobs of the onset-warning benchmark.
usage: python scripts/run_net.py OUT.jsonl --data metrla --models full,tcn --seeds 0,1 [--dev]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from queueguard import classical as C, data as D, metrics as E, models as M, train as TR

BUDGETS = (0.02, 0.05, 0.1, 0.2)          # false alarms per sensor-day


def makers(net):
    n, A = net.r.shape[1], net.A; q = lambda G=A, **k: (lambda: M.QueueGuard(n, G, **k))
    sym = D.symmetrise(A); cor = D.corr_graph(net.r[:net.split[0]])
    up = A.T / np.maximum(A.T.sum(1, keepdims=True), 1e-6)
    return {"full": q(), "no_cusum": q(cusum=False), "no_graph": q(graph=False), "no_leak": q(leak=False),
            "no_reset": q(reset=False), "page": q(leak=False, reset=False), "no_lag": q(lag=False), "no_norm": q(norm=False),
            "sym_graph": q(sym), "corr_graph": q(cor), "corr_sym": q(D.symmetrise(cor)), "down_only": q(both=False), "neither": q(cusum=False, graph=False),
            "tcn": lambda: M.TCN(n), "gru": lambda: M.GRU(n), "stgcn": lambda: M.STGCN(n, A), "gwnet": lambda: M.GWNet(n, A)}


def cusum_tuned(net):
    a, b = net.split; best = (-1, None)
    for dl in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
        s = C.page_cusum(net.r, dl, 288); v = E.rank(s[a:b], net.y[a:b], net.risk[a:b])[1]
        if v > best[0]: best = (v, s, dl)
    return best[1]


def snd_tuned(net):
    a, b = net.split
    return max((C.snd(net.speed, w) for w in (6, 12, 24)), key=lambda s: E.rank(s[a:b], net.y[a:b], net.risk[a:b])[1])


def score_all(net, s, dev):
    a, b = net.split; o = np.array(net.onsets)
    sl = lambda lo, hi: (s[lo:hi], net.risk[lo:hi], [(t - lo, j) for t, j in o[(o[:, 0] >= lo) & (o[:, 0] < hi)]])
    V = sl(a, b); r = {"val_auroc": None}
    r["val_auroc"], r["val_ap"] = E.rank(s[a:b], net.y[a:b], net.risk[a:b])
    if not dev:
        S = sl(b, len(s)); r["auroc"], r["ap"] = E.rank(s[b:], net.y[b:], net.risk[b:])
        for q in BUDGETS:
            th = E.thr_at_far(*V, q); m = E.event_stats(*S, th); m.pop("hits"); r[f"op{q}"] = m      # threshold from validation
            th = E.thr_at_far(*S, q); m = E.event_stats(*S, th); m.pop("hits"); r[f"mt{q}"] = m      # matched test FAR
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("--data"); p.add_argument("--models"); p.add_argument("--seeds", default="0")
    p.add_argument("--dev", action="store_true"); p.add_argument("--save", default=""); p.add_argument("--threads", type=int, default=1)
    p.add_argument("--epochs", type=int, default=24); p.add_argument("--drop", type=float, default=0.45); p.add_argument("--h", type=int, default=3)
    a = p.parse_args(); torch.set_num_threads(a.threads)
    done = {tuple(json.loads(l)[k] for k in ("data", "model", "seed", "drop", "h")) for l in open(a.out)} if os.path.exists(a.out) else set()
    for d in a.data.split(","):
        net = D.load_net(d, drop=a.drop, h=a.h); mk = makers(net)
        for sd in map(int, a.seeds.split(",")):
            for m in a.models.split(","):
                det = m in ("residual", "cusum_rule", "snd", "logreg")
                if (d, m, sd, a.drop, a.h) in done or (det and sd > 0): continue
                t0 = time.time(); extra = {}
                if m == "residual": s = C.residual_rule(net.r)
                elif m == "cusum_rule": s = cusum_tuned(net)
                elif m == "snd": s = snd_tuned(net)
                elif m in ("logreg", "gbdt"): s = C.fit_tab(m, net, sd)
                elif m in ("gbdt_ev", "gbdt_page"):           # same trees, plus learned evidence channels (gbdt_page: Page's recursion)
                    pg = m == "gbdt_page"; q = M.QueueGuard(net.r.shape[1], net.A, leak=not pg, reset=not pg)
                    q.load_state_dict(torch.load(f"{a.save}/{d}_{'page' if pg else 'full'}_{sd}.pt"))
                    s = C.fit_tab("gbdt", net, sd, extra=TR.evidence(q, net.r))
                else:
                    mod, _, hist, _ = TR.fit(mk[m], net, sd, epochs={'stgcn': 12, 'gwnet': 12}.get(m, a.epochs)); s = TR.predict(mod, net.r)
                    extra["n_par"] = sum(x.numel() for x in mod.parameters()); extra["hist"] = hist
                    if hasattr(mod, "cs"):
                        dl, lam, aa, bb = mod.cs.params()
                        extra["cusum"] = dict(delta=dl.tolist(), lam=lam.tolist(), a=aa.item(), b=bb.item(), kappa=torch.softmax(mod.df.k, 0).tolist())
                    if a.save: torch.save(mod.state_dict(), f"{a.save}/{d}_{m}_{sd}.pt")
                if a.save and not a.dev and sd == 0: np.savez_compressed(f"{a.save}/{d}_{m}_{sd}.npz", s=s[net.split[1]:].astype(np.float16))
                rec = dict(data=d, model=m, seed=sd, drop=a.drop, h=a.h, sec=round(time.time() - t0, 1), **score_all(net, s, a.dev), **extra)
                open(a.out, "a").write(json.dumps(rec) + "\n"); print(d, m, sd, rec["sec"], round(rec["val_ap"], 4), flush=True)
