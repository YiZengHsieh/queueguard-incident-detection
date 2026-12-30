"""Parameters, training time and scoring latency of the neural models (one CPU thread).
usage: python scripts/profile_cost.py OUT.json"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from queueguard import data as D, models as M, train as TR

torch.set_num_threads(1); out = {}
EPOCHS = dict(tcn=24, gru=24, stgcn=12, gwnet=12, full=24)
make = lambda e: dict(tcn=lambda: M.TCN(e.r.shape[1]), gru=lambda: M.GRU(e.r.shape[1]), stgcn=lambda: M.STGCN(e.r.shape[1], e.A),
                      gwnet=lambda: M.GWNet(e.r.shape[1], e.A), full=lambda: M.QueueGuard(e.r.shape[1], e.A))
for d in ("metrla", "pemsbay"):
    e = D.load_net(d); N = e.r.shape[1]; x = torch.as_tensor(e.r[:24][None]); i = (torch.zeros(N, dtype=torch.long), torch.full((N,), 23), torch.arange(N))
    for n, mk in make(e).items():
        m = mk().eval(); t = []
        with torch.no_grad():
            for k in range(210):                   # scores of the newest step for all sensors, from the last 24 steps
                a = time.perf_counter(); m.points(x, i) if n == "full" else m(x); t.append(time.perf_counter() - a)
        r = out[f"{d}/{n}"] = dict(params=sum(p.numel() for p in m.parameters()), latency_ms=1e3 * float(np.median(t[10:])))
        if d == "metrla": r["train_s"] = TR.fit(mk, e, 0, epochs=EPOCHS[n])[3]
        print(d, n, r, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
