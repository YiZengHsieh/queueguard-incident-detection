#!/usr/bin/env bash
# Every experiment of the paper. Finished jobs are skipped, so the script can be restarted. About 10 CPU-hours.
set -e; export QG_DATA=${QG_DATA:-data} OMP_NUM_THREADS=1; C=${1:-cache}; mkdir -p "$C/pred"
N="python scripts/run_net.py"; D="--data metrla,pems08,pemsbay --save $C/pred"
$N $C/net_A.jsonl $D --models full,no_cusum,no_graph,neither --seeds 0,1,2,3,4
$N $C/net_A.jsonl $D --models page,no_leak,no_reset,no_lag --seeds 0,1,2
$N $C/net_B.jsonl $D --models residual,snd,cusum_rule,logreg,gbdt --seeds 0,1,2,3,4
$N $C/net_B.jsonl $D --models tcn,gru,stgcn,gwnet --seeds 0,1,2
$N $C/net_D.jsonl $D --models sym_graph,corr_graph,down_only,no_norm --seeds 0,1,2
$N $C/net_C.jsonl $D --models gbdt_ev,gbdt_page --seeds 0,1,2
for s in "--drop 0.35" "--drop 0.55" "--h 6"; do $N $C/net_C.jsonl --data metrla,pemsbay --models full,no_cusum,no_graph,neither --seeds 0,1 $s; done
$N $C/net_H.jsonl --data metrla,pemsbay --save $C/pred --models corr_sym --seeds 0,1,2
python scripts/profile_cost.py $C/cost.json
F="python scripts/run_ftaed.py"
$F $C/ft_cv.npz --models clock,residual,snd,cusum_rule,california
$F $C/ft_cv.npz --models full,no_cusum,no_graph,neither,page,gbdt,gbdt_ev --seeds 0,1,2,3,4
$F $C/ft_cv.npz --models no_leak,no_reset,no_lag,down_only,sym_graph,tcn,gru,stgcn,gwnet --seeds 0,1,2
$F $C/ft_off.npz --split official --models clock,california,residual,full,no_cusum,no_graph,gbdt,tcn --seeds 0,1,2,3,4
$F $C/ft_occ.npz --signal occ --models full,no_cusum,no_graph,neither --seeds 0,1,2,3,4
mkdir -p out/tables out/figures; python scripts/make_tables.py $C out/tables; python scripts/make_figures.py $C out/figures
