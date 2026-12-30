#!/usr/bin/env bash
# Public copies of the archives. The METR-LA, PEMS-BAY and PEMS08 copies were checked against the original
# experiment: the proxy labels on its 32-sensor subsets are identical.
set -e; mkdir -p "${1:-data}"; cd "${1:-data}"; R=https://raw.githubusercontent.com
curl -fL -o metr-la.h5 $R/deepkashiwa20/DL-Traff-Graph/main/METRLA/metr-la.h5
curl -fL -o bay_vel.csv $R/hazdzz/STGCN/main/data/pems-bay/vel.csv
curl -fL -o pems08.npz $R/Davidham3/ASTGCN-2019-mxnet/master/data/PEMS08/pems08.npz
curl -fL -o pems08_distance.csv $R/Davidham3/ASTGCN-2019-mxnet/master/data/PEMS08/distance.csv
G=$R/liyaguang/DCRNN/master/data/sensor_graph
curl -fL -o dist_la.csv $G/distances_la_2012.csv; curl -fL -o dist_bay.csv $G/distances_bay_2017.csv
curl -fL -o loc_bay.csv $G/graph_sensor_locations_bay.csv; curl -fL -o ids_la.txt $G/graph_sensor_ids.txt
# FT-AED (BSD 3-Clause, Vanderbilt University), stored with Git LFS
curl -fL -o ftaed.csv https://media.githubusercontent.com/media/acoursey3/freeway-anomaly-data/main/nashville_freeway_anomaly.csv
echo "9bde51bd3e57ebffec6145b16f6b3ea724394a748f1d8483c9485e8a6ab42490  ftaed.csv" | sha256sum -c
