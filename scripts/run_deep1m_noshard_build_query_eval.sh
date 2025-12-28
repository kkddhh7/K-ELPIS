#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# K-ELPIS (NON-SHARDED ONLY): build + query sweep + eval (deep1M)
#  - kmeans_k=1 (non-sharded)
#  - leaf_size = 10% of N
#  - build times parsed from build.log ([BUILD_TIME] ...)
#  - nprobes max inferred from total *.gl count under index dir
#  - query wall time measured by /usr/bin/time and appended as [WALL] ... (sec)
#  - summary_noshard.csv produced
#
# Usage:
#   ~/K-ELPIS/scripts/run_deep1m_noshard_build_query_eval.sh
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

# Eval (keep existing path)
EVAL_PY="${HOME}/ELPIS_kmeans/eval/eval_recall_cli.py"

# -------------------------
# deep1M metadata
# -------------------------
N=1000000
D=96
LEAF_SIZE=$(( N / 10 ))   # 10%

# -------------------------
# Common parameters
# -------------------------
M=16
EFC=200
EF=200
KMEANS_K=1                # non-sharded
TOPK_LIST=(10 100)

# -------------------------
# Output path
# -------------------------
OUT_DIR="${PROJ_ROOT}/outputs/${DATASET_NAME}/k1_M${M}_efC${EFC}_ls10p"
mkdir -p "${OUT_DIR}"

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
command -v /usr/bin/time >/dev/null 2>&1 || { echo "[ERROR] /usr/bin/time not found" >&2; exit 1; }

# Q infer
qsz=$(stat -c%s "${QUERY_BIN}")
Q=$(( qsz / (4 * D) ))
(( Q > 0 )) || { echo "[ERROR] inferred Q<=0 from ${QUERY_BIN}" >&2; exit 1; }

echo "======================================================="
echo "[PROJECT]   ${PROJ_ROOT}"
echo "[BIN]       ${BIN}"
echo "[DATASET]   ${DATASET_NAME} (D=${D}, N=${N}, Q=${Q})"
echo "[OUT_DIR]   ${OUT_DIR}"
echo "[MODE]      NON-SHARDED (kmeans_k=1)"
echo "[LEAF_SIZE] ${LEAF_SIZE} (10% of N)"
echo "[PARAMS]    M=${M}, efC=${EFC}, ef(search)=${EF}"
echo "nprobes max: inferred from *.gl count under OUT_DIR"
echo "sweep: 1..10 step1, then 13..MAX step3"
echo "======================================================="

# ============================================================
# Helpers
# ============================================================

assert_not_sharded() {
  local dir="$1"
  if [[ -f "${dir}/shards.meta" ]] || [[ -d "${dir}/s0" ]]; then
    echo "[ERROR] expected NON-sharded layout, but sharded artifacts exist under: ${dir}" >&2
    echo "        found shards.meta or s0 directory" >&2
    exit 1
  fi
  echo "[OK] non-sharded layout confirmed: ${dir}"
}

parse_build_time() {
  local build_log="$1"
  local out_total_var="$2"
  local out_kmeans_var="$3"
  local out_shardbuild_var="$4"

  local total kmeans shardbuild
  total=$(sed -n 's/^\[BUILD_TIME\].*total=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)
  kmeans=$(sed -n 's/^\[BUILD_TIME\].*kmeans_shard=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)
  shardbuild=$(sed -n 's/^\[BUILD_TIME\].*build_shard_indexes=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)

  [[ -n "${total}" ]] || total="NA"
  [[ -n "${kmeans}" ]] || kmeans="NA"
  [[ -n "${shardbuild}" ]] || shardbuild="NA"

  printf -v "${out_total_var}" "%s" "${total}"
  printf -v "${out_kmeans_var}" "%s" "${kmeans}"
  printf -v "${out_shardbuild_var}" "%s" "${shardbuild}"
}

count_leaves_gl() {
  local root="$1"
  find "${root}" -type f -name "*.gl" | wc -l
}

make_nprobes_list() {
  local max_np="$1"
  local -a lst=()
  for ((np=1; np<=10 && np<=max_np; ++np)); do lst+=("$np"); done
  for ((np=13; np<=max_np; np+=3)); do lst+=("$np"); done
  echo "${lst[*]}"
}

get_wall_sec() {
  sed -n 's/^\[WALL][[:space:]]*\([0-9.]\+\)(sec).*$/\1/p' "$1" | tail -n1
}

# ============================================================
# 1) BUILD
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

assert_not_sharded "${OUT_DIR}"

build_total_sec="NA"
kmeans_shard_sec="NA"
build_shard_indexes_sec="NA"
parse_build_time "${BUILD_LOG}" build_total_sec kmeans_shard_sec build_shard_indexes_sec

echo "[INFO] build_time: total=${build_total_sec}, kmeans_shard=${kmeans_shard_sec}, build_shard_indexes=${build_shard_indexes_sec}"
echo "[DONE] build"

# ============================================================
# 2) nprobes max = *.gl count
# ============================================================
echo
echo "================== [NPROBES MAX DETECT] =================="

MAX_NPROBES="$(count_leaves_gl "${OUT_DIR}")"
if (( MAX_NPROBES <= 0 )); then
  echo "[ERROR] no .gl files found under ${OUT_DIR}" >&2
  exit 1
fi
echo "[INFO] detected total leaf (.gl) count = ${MAX_NPROBES}"

NPROBES_LIST="$(make_nprobes_list "${MAX_NPROBES}")"
echo "[INFO] nprobes sweep: ${NPROBES_LIST}"

# ============================================================
# 3) QUERY
# ============================================================
echo
echo "================== [QUERY] =================="

for TOPK in "${TOPK_LIST[@]}"; do
  echo "----- topk=${TOPK} -----"
  for NP in ${NPROBES_LIST}; do
    PRED_OUT="${OUT_DIR}/pred_k${TOPK}_np${NP}.txt"
    TMP_TIME="${PRED_OUT}.time"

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
        --index-path "${OUT_DIR}/" \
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
    printf '[WALL] %s(sec)\n' "${elapsed}" >> "${PRED_OUT}"
  done
done

echo "[DONE] query sweep"

# ============================================================
# 4) EVAL (summary)
# ============================================================
echo
echo "================== [EVAL] =================="

SUMMARY_CSV="${OUT_DIR}/summary_noshard.csv"
HEADER="dataset,variant,topk,nprobes,leaf_size,build_total_sec,kmeans_shard_sec,build_shard_indexes_sec,query_wall_sec,strict,tie,pred_file"

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "${HEADER}" > "${SUMMARY_CSV}"
fi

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

    fname="$(basename "${pred}")"
    NP="$(echo "${fname}" | sed -n 's/^pred_k[0-9]\+_np\([0-9]\+\)\.txt$/\1/p')"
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

    row="${DATASET_NAME},noshard,${TOPK},${NP},${LEAF_SIZE},${build_total_sec},${kmeans_shard_sec},${build_shard_indexes_sec},${query_wall_sec},${strict},${tie},${pred}"
    echo "${row}" >> "${SUMMARY_CSV}"
  done
done

echo
echo "======================================================="
echo "[DONE] NON-SHARDED ONLY"
echo "  summary: ${SUMMARY_CSV}"
echo "======================================================="
