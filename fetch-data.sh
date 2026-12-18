#!/bin/bash
# Fetch competition data + public prediction banks for december-playground.
# Idempotent: re-running skips nothing but re-verifies; ~2.3 GB total.
# Requires: authenticated Kaggle CLI (~/.kaggle), unzip, ~3 GB free disk.
# Usage: ./fetch-data.sh   (log e.g. to ~/december-fetch.log)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/super-bank data/public-bank data/areebbb data/dt data/series data/raw

# 1. competition data (requires being entered in the competition)
if [ ! -f data/train.csv ]; then
  kaggle competitions download -c playground-series-s6e12 -p data/raw
  unzip -o -q data/raw/*.zip -d data/raw/
  mv data/raw/train.csv data/raw/test.csv data/raw/sample_submission.csv data/
  rm -f data/raw/*.zip
fi

# 2. prediction banks (each: download, unpack in place, drop the zip)
fetch_bank() { # $1=dataset-slug $2=target-dir
  local zip
  if [ -z "$(ls -A "$2" 2>/dev/null)" ]; then
    kaggle datasets download -d "$1" -p "$2"
    zip=$(ls "$2"/*.zip)
    unzip -o -q "$zip" -d "$2/"
    rm -f "$zip"
  fi
}
fetch_bank dariushafshar/s6e12-oof-super-bank              data/super-bank
fetch_bank georgymamarin/s6e12-oof-test-predictions-16-models-one-split data/public-bank
fetch_bank areebbb/s6e12-screened-ga2m-token-realmlp-oof   data/areebbb
fetch_bank dimitriostsiakoulias/s6e12-attrition-oof-test-predictions    data/dt
fetch_bank goodpjw2008/s6e12-attrition-series-artifacts    data/series

echo "FETCH_ALL_DONE"
