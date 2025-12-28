#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DATASETS=(deep1M deep10M sift1M gist1M)
KMIN=1
KMAX=10

for DS in "${DATASETS[@]}"; do
  OUT_BASE="${PROJ_ROOT}/outputs/${DS}/shardsweep"
  for K in $(seq "${KMIN}" "${KMAX}"); do
    IDX="${OUT_BASE}/index_k${K}"
    [[ -d "${IDX}" ]] || continue

    for f in "${IDX}"/leaf_lb_gt_full_k10_np*.csv; do
      [[ -f "$f" ]] || continue
      echo "[CALC] $f"
      python3 "${SCRIPT_DIR}/calc_last_gt_rank.py" "$f"
    done
  done
done

echo "[DONE] all last_gt_rank computed"