#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# K-ELPIS: build + query sweep + eval (deep1M, kmeans_k=6)
# Assumed execution location:
#   Run from ~/K-ELPIS/scripts (paths are computed so it works from elsewhere too).
# ============================================================

# -------------------------
# Project root/binary
# -------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"              # ~/K-ELPIS
BIN="${PROJ_ROOT}/code/Release/ELPIS"

# -------------------------
# Dataset paths
# -------------------------
DATASET_NAME="deep1M"
DS_DIR="${HOME}/Data/${DATASET_NAME}"
BASE_BIN="${DS_DIR}/${DATASET_NAME}_base.bin"
QUERY_BIN="${DS_DIR}/${DATASET_NAME}_query.bin"

GT10_IDS="${DS_DIR}/${DATASET_NAME}_gt_qx10_u32.bin"
GT10_DK2="${DS_DIR}/${DATASET_NAME}_gt_qx10_dk2.bin"
GT100_IDS="${DS_DIR}/${DATASET_NAME}_gt_qx100_u32.bin"
GT100_DK2="${DS_DIR}/${DATASET_NAME}_gt_qx100_dk2.bin"

# Eval script (keep previous path)
EVAL_PY="${HOME}/ELPIS_kmeans/eval/eval_recall_cli.py"

# -------------------------
# Output path
# -------------------------
OUT_DIR="${PROJ_ROOT}/outputs/${DATASET_NAME}/k6_M16_efC200"
mkdir -p "${OUT_DIR}"

# -------------------------
# deep1M metadata
# -------------------------
N=1000000
D=96

# leaf size
LEAF_SIZE=$(( N / 10 ))

# Number of shards (clusters)
KMEANS_K=6

# HNSW parameters
M=16
EFC=200
EF=200

TOPK_LIST=(10 100)

# -------------------------
# Input checks
# -------------------------
for f in "${BASE_BIN}" "${QUERY_BIN}" \
         "${GT10_IDS}" "${GT10_DK2}" \
         "${GT100_IDS}" "${GT100_DK2}" \
         "${EVAL_PY}"; do
  [[ -f "${f}" ]] || { echo "[ERROR] missing: ${f}" >&2; exit 1; }
done
[[ -x "${BIN}" ]] || { echo "[ERROR] binary not found/executable: ${BIN}" >&2; exit 1; }

# Q infer
qsz=$(stat -c%s "${QUERY_BIN}")
Q=$(( qsz / (4 * D) ))

echo "======================================================="
echo "[PROJECT]  ${PROJ_ROOT}"
echo "[BIN]      ${BIN}"
echo "[DATASET]  ${DATASET_NAME} (D=${D}, N=${N}, Q=${Q})"
echo "[OUT_DIR]  ${OUT_DIR}"
echo "  shards(kmeans-k)=${KMEANS_K}"
echo "  build: M=${M}, efC=${EFC}"
echo "  query: ef=${EF}"
echo "  nprobes max: inferred from .gl count under OUT_DIR"
echo "  sweep: 1..10 step1, then 13..MAX step3"
echo "======================================================="

# ============================================================
# 1) BUILD (save log and parse [BUILD_TIME])
# ============================================================
echo
echo "================== [BUILD] =================="

BUILD_LOG="${OUT_DIR}/build.log"

"${BIN}" \
  --mode 0 \
  --dataset "${BASE_BIN}" \
  --dataset-size "${N}" \
  --timeseries-size "${D}" \
  --index-path "${OUT_DIR}/" \
  --leaf-size "${LEAF_SIZE}" \
  --kmeans-k "${KMEANS_K}" \
  --kb "${M}" \
  --Lb "${EFC}" \
  2>&1 | tee "${BUILD_LOG}"

# Parse [BUILD_TIME] printed by main.cpp
build_total_sec=$(sed -n 's/^\[BUILD_TIME\].*total=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${BUILD_LOG}" | tail -n1)
kmeans_shard_sec=$(sed -n 's/^\[BUILD_TIME\].*kmeans_shard=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${BUILD_LOG}" | tail -n1)
build_shard_indexes_sec=$(sed -n 's/^\[BUILD_TIME\].*build_shard_indexes=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${BUILD_LOG}" | tail -n1)

: "${build_total_sec:=NA}"
: "${kmeans_shard_sec:=NA}"
: "${build_shard_indexes_sec:=NA}"

echo "[INFO] build_total_sec=${build_total_sec}, kmeans_shard_sec=${kmeans_shard_sec}, build_shard_indexes_sec=${build_shard_indexes_sec}"
echo "[DONE] build"

# ============================================================
# 2) nprobes max: infer from .gl count under OUT_DIR
# ============================================================
echo
echo "================== [NPROBES MAX DETECT] =================="

count_leaves_gl() {
  local root="$1"
  find "${root}" -type f -name "*.gl" | wc -l
}

MAX_NPROBES="$(count_leaves_gl "${OUT_DIR}")"
if (( MAX_NPROBES <= 0 )); then
  echo "[ERROR] no .gl files found under ${OUT_DIR}" >&2
  echo "        (build 결과에 leaf .gl이 생성되는지 확인 필요)" >&2
  exit 1
fi
echo "[INFO] detected total leaf (.gl) count = ${MAX_NPROBES}"

# Sweep list
NPROBES_LIST=()
for ((np=1; np<=10 && np<=MAX_NPROBES; ++np)); do NPROBES_LIST+=("$np"); done
for ((np=13; np<=MAX_NPROBES; np+=3)); do NPROBES_LIST+=("$np"); done
echo "[INFO] nprobes sweep: ${NPROBES_LIST[*]}"

# ============================================================
# 3) QUERY (generate PRED + record /usr/bin/time wall time)
# ============================================================
echo
echo "================== [QUERY] =================="

for TOPK in "${TOPK_LIST[@]}"; do
  echo "----- topk=${TOPK} -----"
  for NP in "${NPROBES_LIST[@]}"; do
    PRED_OUT="${OUT_DIR}/pred_k${TOPK}_np${NP}.txt"
    TMP_TIME="${PRED_OUT}.time"

    # Skip if present and has >= Q PRED lines.
    if [[ -s "${PRED_OUT}" ]] && [[ "$(grep -c '^PRED ' "${PRED_OUT}" || true)" -ge "${Q}" ]]; then
      echo "  [SKIP] K=${TOPK} nprobes=${NP} (already have ${Q} preds)"
      continue
    fi

    [[ -f "${PRED_OUT}" ]] && mv -f "${PRED_OUT}" "${PRED_OUT}.bak.$(date +%s)"
    rm -f "${TMP_TIME}"

    echo "  [RUN] K=${TOPK} nprobes=${NP} -> ${PRED_OUT}"

    set +e
    /usr/bin/time -f "%e" -o "${TMP_TIME}" \
      "${BIN}" \
        --mode 1 \
        --index-path "${OUT_DIR}" \
        --queries "${QUERY_BIN}" \
        --queries-size "${Q}" \
        --timeseries-size "${D}" \
        --k "${TOPK}" \
        --nprobes "${NP}" \
        --L "${EF}" \
        > "${PRED_OUT}"
    rc=$?
    set -e

    if (( rc != 0 )); then
      echo "  [ERROR] query crashed: K=${TOPK} nprobes=${NP} rc=${rc}" >&2
      continue
    fi

    elapsed="$(cat "${TMP_TIME}" 2>/dev/null || true)"
    rm -f "${TMP_TIME}"
    : "${elapsed:=0}"

    # Avoid conflicts: use [WALL] instead of [Total].
    printf '[WALL] %s(sec)\n' "${elapsed}" >> "${PRED_OUT}"
  done
done

echo "[DONE] query sweep"

# ============================================================
# 4) EVAL (summary CSV)
#   - drop stageA/stageB
#   - include three build time metrics
# ============================================================
echo
echo "================== [EVAL] =================="

get_wall_sec() {
  sed -n 's/^\[WALL][[:space:]]*\([0-9.]\+\)(sec).*$/\1/p' "$1" | tail -n1
}

SUMMARY_CSV="${OUT_DIR}/summary_nodesweep.csv"
HEADER="dataset,topk,nprobes,leaf_size,build_total_sec,kmeans_shard_sec,build_shard_indexes_sec,query_wall_sec,strict,tie,pred_file"

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "${HEADER}" > "${SUMMARY_CSV}"
fi

leaf_size="${LEAF_SIZE}"

for TOPK in "${TOPK_LIST[@]}"; do
  if (( TOPK == 10 )); then
    GT_IDS="${GT10_IDS}"
    GT_DK2="${GT10_DK2}"
  else
    GT_IDS="${GT100_IDS}"
    GT_DK2="${GT100_DK2}"
  fi

  echo "----- eval topk=${TOPK} -----"

  for pred in "${OUT_DIR}/pred_k${TOPK}_np"*.txt; do
    [[ -f "${pred}" ]] || continue

    fname=$(basename "${pred}")
    NP=$(echo "${fname}" | sed -n 's/^pred_k[0-9]\+_np\([0-9]\+\)\.txt$/\1/p')
    [[ -n "${NP}" ]] || continue

    query_wall_sec="$(get_wall_sec "${pred}")"
    : "${query_wall_sec:=0}"

    strict="0.0"; tie="0.0"
    IFS=',' read -r strict tie < <(
      python3 "${EVAL_PY}" \
        --base "${BASE_BIN}" \
        --queries "${QUERY_BIN}" \
        --gt-ids "${GT_IDS}" \
        --gt-dk2 "${GT_DK2}" \
        --pred-log "${pred}" \
        --dim "${D}" \
        --k "${TOPK}"
    )

    echo "  [RESULT] nprobes=${NP} strict=${strict} tie=${tie} wall=${query_wall_sec}s"

    row="${DATASET_NAME},${TOPK},${NP},${leaf_size},${build_total_sec},${kmeans_shard_sec},${build_shard_indexes_sec},${query_wall_sec},${strict},${tie},${pred}"
    echo "${row}" >> "${SUMMARY_CSV}"
  done
done

echo
echo "[DONE] all => ${SUMMARY_CSV}"
