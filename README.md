# QueueGuard

Code and saved results for "QueueGuard: Unrolled Cumulative-Sum Learning With Directed Graph Diffusion for Freeway
Queue-Onset Warning and Incident Detection".

| Path | Content |
| --- | --- |
| `queueguard/data.py` | METR-LA, PEMS-BAY, PEMS08: residuals, onset labels, at-risk mask, directed road graphs |
| `queueguard/ftaed.py` | FT-AED (I-24): real crash reports, detection windows, event metrics, California #7 |
| `queueguard/models.py` | Leaky-resetting CUSUM, directed diffusion, QueueGuard, TCN, GRU, STGCN, Graph WaveNet |
| `queueguard/classical.py` | Residual rule, SND, fixed CUSUM, logistic regression, boosted trees |
| `queueguard/metrics.py`, `train.py` | Matched false-alarm-rate metrics; training on day-long sequences |
| `scripts/` | Download, experiments, tables, figures; `profile_cost.py` measures parameters, training time and latency |
| `results/net_*.jsonl` | One JSON line per run (`net_C`: tree version and label sensitivity, `net_H`: symmetric correlation graph) |
| `results/ft_*.npz` | I-24 scores: `ft_cv` cross-validation, `ft_off` five-day split, `ft_occ` occupancy input |
| `results/cost.json`, `numbers.json` | Cost table; all numbers behind the other tables |
| `tests/` | Causality, Propositions 1-3, event accounting |

## Reproduce
```
pip install -r requirements.txt
bash scripts/download_data.sh data
python tests/test_core.py
QG_DATA=data bash scripts/run_all.sh cache
```
All settings are in the command lines of `scripts/run_all.sh` and in the defaults of the two run scripts.
To rebuild only the tables from the saved results: `python scripts/make_tables.py results out/tables`
(needs `QG_DATA` for the I-24 labels). Figures 3 and 4 also need the model files that `run_all.sh` writes.

## Your own incident records
Write a loader that returns the dictionary of `ftaed.load()` (`speed` and `occ` as day x step x station arrays, `mm` as
station positions, `events` as `(day index, minute, kind)`), and the rest of `run_ftaed.py` applies unchanged.
