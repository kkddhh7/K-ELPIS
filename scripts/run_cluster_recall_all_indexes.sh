#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${PROJ_ROOT}/code/Release/ELPIS"

DATASETS=(deep1M deep10M sift1M gist1M)

KMIN=1
KMAX=10

# ✅ Last-GT Rank는 "탐색한 leaf 순서"가 필요하므로 nprobes를 무엇으로 할지 정해야 함
#    - 네 실험 그대로 "NP=1..TOTAL_LEAVES"도 가능 (매우 오래 걸림)
#    - 보통은 "recall@10=0.9 달성 NP" 같은 특정 NP만 뽑아서 돌리는 걸 추천
# 여기서는 일단 예시로 NP_LIST를 고정값 하나만 둔다 (원하면 늘려)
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

    # leaf_of_point.mmap 존재 체크 (샤딩이면 s*/leaf_of_point.mmap이 있을 수 있음)
    if [[ ! -f "${INDEX_DIR}/leaf_of_point.mmap" ]]; then
      # 샤딩이면 shard별로 있을 수도 있으니, 하나라도 있는지 체크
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