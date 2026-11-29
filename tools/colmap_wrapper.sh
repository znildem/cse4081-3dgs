#!/bin/bash
# Runs COLMAP 4.x from the Apptainer container and translates the
# option names that the reference convert.py uses (COLMAP 3.x names).
args=()
for a in "$@"; do
  a="${a/--SiftExtraction.use_gpu/--FeatureExtraction.use_gpu}"
  a="${a/--SiftMatching.use_gpu/--FeatureMatching.use_gpu}"
  args+=("$a")
done
exec apptainer exec --nv "$HOME/cse4081/cse4081-3dgs/data/colmap.sif" colmap "${args[@]}"
