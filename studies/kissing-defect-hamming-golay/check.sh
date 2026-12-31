#!/bin/sh
set -eu
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
python3 -I -B studies/kissing-defect-hamming-golay/certify.py --standalone >/dev/null
python3 -I -B studies/kissing-defect-hamming-golay/verify.py --json
python3 -I -O -B studies/kissing-defect-hamming-golay/verify.py --json
python3 -I -B -W error studies/kissing-defect-hamming-golay/verify.py --json
