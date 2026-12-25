#!/usr/bin/env bash
# Usage: bash reproduce.sh <fresh-work-directory> [--download]
# Existing pinned input files can be placed in <work>/corpus before launch.
set -euo pipefail
export TOKENIZERS_PARALLELISM=false ARROW_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && $2 != --download ) ]]; then
    echo 'Usage: bash reproduce.sh <fresh-work-directory> [--download]' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
py=${PYTHON:-python3}
mkdir -p "$1/corpus"
work=$(cd "$1" && pwd)
shift
mkdir "$work/bin" "$work/runs"
cd "$work"
for app in build extract predict; do
    "${CXX:-c++}" -std=c++17 -O3 -Wall -Wextra -Wpedantic "$src/$app.cpp" -o "bin/$app"
done
"$py" -B "$src/check.py" bin
"$py" -B "$src/prepare.py" corpus --verify-all "$@"
"$py" -B "$src/separate.py" corpus
bin/build corpus/memory.u16 corpus/memory.idx
bin/extract corpus/memory.u16 corpus/memory.idx corpus/fit.u16 corpus/fit.f32 corpus/dev.u16 corpus/dev.f32
for seed in 173 509 911; do
    for mode in cgl point diffusion; do
        "$py" -B "$src/train.py" corpus "runs/$mode-$seed" --mode "$mode" --seed "$seed"
    done
    "$py" -B "$src/train.py" corpus "runs/nocache-$seed" --no-cache --seed "$seed"
done
"$py" -B "$src/next_token.py" corpus runs/cgl-173 --bin bin/predict --check
"$py" -B "$src/evaluate.py" corpus runs internal.json --dev-only
bin/extract corpus/memory.u16 corpus/memory.idx \
    corpus/validation.u16 corpus/validation.f32 --block corpus/validation-block.f32 \
    corpus/test.u16 corpus/test.f32 --block corpus/test-block.f32
"$py" -B "$src/evaluate.py" corpus runs result.json
