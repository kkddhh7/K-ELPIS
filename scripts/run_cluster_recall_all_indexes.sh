#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${PROJ_ROOT}/code/Release/ELPIS"

DATASETS=(deep1M deep10M sift1M gist1M)

KMIN=1
KMAX=10

# Last-GT Rank needs the leaf visit order, so choose nprobes accordingly.
#   - You can sweep "NP=1..TOTAL_LEAVES" (very slow).
#   - Usually pick specific NP values (e.g., achieving recall@10=0.9).
# Here we use a single example NP_LIST value (expand if needed).
NP_LIST=(50)

TOPK=10
EF=200

meta_get() {
  python3 - <<'PY' "$1" "$2"
import json,sys
path=sys.argv[1]; key=sys.argv[2]
with open(path,'r') as f: j=json.load(f)
print(j[key])
PY
}

for DS in "${DATASETS[@]}"; do
  DS_DIR="${HOME}/Data/${DS}"
  META="${DS_DIR}/meta.json"
  QUERY_BIN="${DS_DIR}/${DS}_query.bin"
  GT_U32="${DS_DIR}/${DS}_gt_qx10_u32.bin"

  [[ -f "${META}" ]] || { echo "[ERR] missing meta: ${META}" >&2; exit 1; }
  [[ -f "${QUERY_BIN}" ]] || { echo "[ERR] missing query: ${QUERY_BIN}" >&2; exit 1; }
  [[ -f "${GT_U32}" ]] || { echo "[ERR] missing gt u32: ${GT_U32}" >&2; exit 1; }

  D="$(meta_get "${META}" dim)"
  Q="$(meta_get "${META}" Q)"

  OUT_BASE="${PROJ_ROOT}/outputs/${DS}/shardsweep"

  for K in $(seq "${KMIN}" "${KMAX}"); do
    INDEX_DIR="${OUT_BASE}/index_k${K}"
    [[ -d "${INDEX_DIR}" ]] || { echo "[WARN] missing index dir: ${INDEX_DIR} (skip)"; continue; }

    # Check for leaf_of_point.mmap (shards may store it under s*/leaf_of_point.mmap).
    if [[ ! -f "${INDEX_DIR}/leaf_of_point.mmap" ]]; then
      # If sharded, check whether any shard contains it.
      if ! find "${INDEX_DIR}" -maxdepth 2 -type f -name "leaf_of_point.mmap" | grep -q .; then
        echo "[WARN] no leaf_of_point.mmap under ${INDEX_DIR} (skip)"
        continue
      fi
    fi

    for NP in "${NP_LIST[@]}"; do
      OUT_CSV="${INDEX_DIR}/leaf_lb_gt_full_k${TOPK}_np${NP}.csv"
      echo "[RUN] ${DS} K=${K} NP=${NP} -> ${OUT_CSV}"

      "${BIN}" \
        --mode 1 \
        --index-path "${INDEX_DIR}/" \
        --queries "${QUERY_BIN}" \
        --queries-size "${Q}" \
        --timeseries-size "${D}" \
        --k "${TOPK}" \
        --nprobes "${NP}" \
        --L "${EF}" \
        --cluster-recall \
        --gt-bin "${GT_U32}" \
        --cluster-recall-path "${OUT_CSV}" \
        >/dev/null
    done
  done
done

echo "[DONE] cluster_recall csv generated"
