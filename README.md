# QueueGuard: Unrolled CUSUM Incident Detection

Code for "QueueGuard: Unrolled Cumulative-Sum Learning With Graph-Diffused
Robust Residuals for Freeway Incident Onset Detection From Loop-Detector
Speeds" (IEEE T-ITS draft, small-scale CPU validation).

## Setup
```
python -m venv venv && pip install -r requirements.txt
```
Datasets: METR-LA, PEMS-BAY (h5) and PEMS08 (npz) public benchmarks; place
them under the path configured in `data.py` (`DATA_ROOT`).

## Run
```
OMP_NUM_THREADS=1 python train.py   # trains all models, writes results/results.json
python eval.py figs                 # regenerates all paper figures
```
Seed 42, CPU single thread. Proxy incident labels are rule-derived weak
labels (see `data.py` docstring and the paper's Limitations section); they are
not official incident logs.
