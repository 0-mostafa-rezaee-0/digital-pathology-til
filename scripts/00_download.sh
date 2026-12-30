#!/usr/bin/env bash
# Public data, about 6 GB in total. Nothing here is committed to the repository.
set -euo pipefail
mkdir -p data/panoptils data/nucls data/tiger
hf=https://huggingface.co/datasets
for p in train val test; do
  curl -fL --retry 5 -C - -o "data/panoptils/$p.parquet" "$hf/csmp-hub/panoptils_refined/resolve/main/$p.parquet"
done
for i in 0 1 2; do
  curl -fL --retry 5 -C - -o "data/nucls/t$i.parquet" "$hf/MedOtter/NuCLS/resolve/main/data/train-0000$i-of-00003.parquet"
done
curl -fL --retry 5 -C - -o data/tiger.zip "https://zenodo.org/api/records/6014422/files/roi-level-annotations.zip/content"
unzip -q -n data/tiger.zip -d data/tiger
