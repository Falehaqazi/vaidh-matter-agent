#!/bin/sh
# The 36 common-case runs, with the supplied checker and its default 180 s timeout.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
raw=${VAIDH_RESULTS:-$here/results}/raw/common
mkdir -p "$raw"
cd "${VAIDH_DATA:-$here/../VAIDH_Agentic_AI_Data_230}/common"
run() { VAIDH_CASE_DIR="$raw/$1" python check.py --output "$raw/$1.json" $3 --agent python "$here/$2.py"; }
run proposed agent ""
run baseline baseline ""
run proposed_repeat agent "--only C10 C12 --repeat 3"
run baseline_repeat baseline "--only C10 C12 --repeat 3"
cd "$here" && python -m experiments.run benchmark
