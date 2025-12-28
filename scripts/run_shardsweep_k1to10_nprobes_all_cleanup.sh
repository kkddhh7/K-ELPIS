#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# K-ELPIS: ALL DATASETS shard sweep (K=1..10) + nprobes sweep (1..ALL leaves)
# - datasets read from ~/Data/<name>/meta.json
# - topk=10 and 100 (requires gt_qx10_* and gt_qx100_*)
# - keep index, delete pred text immediately
# - per dataset: one summary CSV remains
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${PROJ_ROOT}/code/Release/ELPIS"
EVAL_PY="${HOME}/ELPIS_kmeans/eval/eval_recall_cli.py"

DATASETS=(deep1M deep10M gist1M sift1M)

KMIN=1
KMAX=10
TOPK_LIST=(10 100)

M=16
EFC=200
EF=200

LEAF_PCT=10

[[ -x "${BIN}" ]] || { echo "[ERROR] binary not found/executable: ${BIN}" >&2; exit 1; }
[[ -f "${EVAL_PY}" ]] || { echo "[ERROR] eval script missing: ${EVAL_PY}" >&2; exit 1; }
command -v /usr/bin/time >/dev/null 2>&1 || { echo "[ERROR] /usr/bin/time not found" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "[ERROR] python3 not found" >&2; exit 1; }

meta_get() {
  python3 - <<'PY' "$1" "$2"
import json,sys
path=sys.argv[1]; key=sys.argv[2]
with open(path,'r') as f: j=json.load(f)
print(j[key])
PY
}

parse_build_time() {
  local build_log="$1"
  local total kmeans shardbuild
  total=$(sed -n 's/^\[BUILD_TIME\].*total=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)
  kmeans=$(sed -n 's/^\[BUILD_TIME\].*kmeans_shard=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)
  shardbuild=$(sed -n 's/^\[BUILD_TIME\].*build_shard_indexes=\([0-9.]\+\)[[:space:]]*sec.*$/\1/p' "${build_log}" | tail -n1 || true)
  [[ -n "${total}" ]] || total="NA"
  [[ -n "${kmeans}" ]] || kmeans="NA"
  [[ -n "${shardbuild}" ]] || shardbuild="NA"
  echo "${total},${kmeans},${shardbuild}"
}

count_leaves_gl() {
  local root="$1"
  find "${root}" -type f -name "*.gl" | wc -l
}

get_wall_sec_from_file() {
  sed -n 's/^\[WALL][[:space:]]*\([0-9.]\+\)(sec).*$/\1/p' "$1" | tail -n1
}

already_done() {
  local summary="$1" ds="$2" kk="$3" topk="$4" np="$5"
  grep -q "^${ds},${kk},${topk},${np}," "${summary}" 2>/dev/null
}

for DATASET_NAME in "${DATASETS[@]}"; do
  DS_DIR="${HOME}/Data/${DATASET_NAME}"
  META="${DS_DIR}/meta.json"
  BASE_BIN="${DS_DIR}/${DATASET_NAME}_base.bin"
  QUERY_BIN="${DS_DIR}/${DATASET_NAME}_query.bin"

  [[ -f "${META}" ]] || { echo "[ERROR] missing meta.json: ${META}" >&2; exit 1; }
  [[ -f "${BASE_BIN}" ]] || { echo "[ERROR] missing base: ${BASE_BIN}" >&2; exit 1; }
  [[ -f "${QUERY_BIN}" ]] || { echo "[ERROR] missing query: ${QUERY_BIN}" >&2; exit 1; }

  D="$(meta_get "${META}" dim)"
  N="$(meta_get "${META}" N)"
  Q="$(meta_get "${META}" Q)"
  LEAF_SIZE=$(( N * LEAF_PCT / 100 ))
  (( LEAF_SIZE > 1 )) || { echo "[ERROR] leaf_size too small: ${LEAF_SIZE}" >&2; exit 1; }

  GT10_IDS="${DS_DIR}/${DATASET_NAME}_gt_qx10_u32.bin"
  GT10_DK2="${DS_DIR}/${DATASET_NAME}_gt_qx10_dk2.bin"
  GT100_IDS="${DS_DIR}/${DATASET_NAME}_gt_qx100_u32.bin"
  GT100_DK2="${DS_DIR}/${DATASET_NAME}_gt_qx100_dk2.bin"

  [[ -f "${GT10_IDS}" && -f "${GT10_DK2}" ]] || { echo "[ERROR] GT10 missing for ${DATASET_NAME}" >&2; exit 1; }
  [[ -f "${GT100_IDS}" && -f "${GT100_DK2}" ]] || { echo "[ERROR] GT100 missing for ${DATASET_NAME}" >&2; exit 1; }

  OUT_BASE="${PROJ_ROOT}/outputs/${DATASET_NAME}/shardsweep"
  mkdir -p "${OUT_BASE}"

  SUMMARY_CSV="${OUT_BASE}/summary_shardsweep_k${KMIN}to${KMAX}_npALL_topk10_100.csv"
  HEADER="dataset,kmeans_k,topk,nprobes,total_leaves,leaf_size,M,efC,ef_search,build_total_sec,kmeans_shard_sec,build_shard_indexes_sec,query_wall_sec,strict,tie,index_dir"
  if [[ ! -f "${SUMMARY_CSV}" ]]; then
    echo "${HEADER}" > "${SUMMARY_CSV}"
  fi

  echo
  echo "======================================================="
  echo "[DATASET]   ${DATASET_NAME}"
  echo "[META]      D=${D}, N=${N}, Q=${Q}"
  echo "[LEAF_SIZE] ${LEAF_SIZE} (${LEAF_PCT}% of N)"
  echo "[K SWEEP]   ${KMIN}..${KMAX}"
  echo "[OUT CSV]   ${SUMMARY_CSV}"
  echo "======================================================="

  for KMEANS_K in $(seq "${KMIN}" "${KMAX}"); do
    echo
    echo "#######################################################"
    echo "# [${DATASET_NAME}] KMEANS_K=${KMEANS_K}"
    echo "#######################################################"

    # Index is stored here (kept directory).
    INDEX_DIR="${OUT_BASE}/index_k${KMEANS_K}"
    mkdir -p "${INDEX_DIR}"
    INDEX_PATH="${INDEX_DIR}/"

    # Logs/temp are separate (safe to delete).
    WORK_DIR="${OUT_BASE}/_tmp_k${KMEANS_K}"
    rm -rf "${WORK_DIR}"
    mkdir -p "${WORK_DIR}"
    BUILD_LOG="${WORK_DIR}/build.log"

    # ---------------- BUILD ----------------
    # Skip build if index exists (change to rebuild if desired).
    if [[ -f "${INDEX_DIR}/root.idx" ]] || [[ -f "${INDEX_DIR}/shards.meta" ]]; then
      echo "[SKIP BUILD] index exists: ${INDEX_DIR}"
      build_total_sec="NA"; kmeans_shard_sec="NA"; build_shard_indexes_sec="NA"
    else
      echo
      echo "================== [BUILD] ${DATASET_NAME} K=${KMEANS_K} =================="
      "${BIN}" \
        --mode 0 \
        --dataset "${BASE_BIN}" \
        --dataset-size "${N}" \
        --timeseries-size "${D}" \
        --index-path "${INDEX_PATH}" \
        --leaf-size "${LEAF_SIZE}" \
        --kmeans-k "${KMEANS_K}" \
        --kb "${M}" \
        --Lb "${EFC}" \
        2>&1 | tee "${BUILD_LOG}"

      bt_csv="$(parse_build_time "${BUILD_LOG}")"
      build_total_sec="$(echo "${bt_csv}" | cut -d, -f1)"
      kmeans_shard_sec="$(echo "${bt_csv}" | cut -d, -f2)"
      build_shard_indexes_sec="$(echo "${bt_csv}" | cut -d, -f3)"
    fi

    TOTAL_LEAVES="$(count_leaves_gl "${INDEX_DIR}")"
    if (( TOTAL_LEAVES <= 0 )); then
      echo "[ERROR] no *.gl under ${INDEX_DIR}. build 결과 확인 필요" >&2
      exit 1
    fi
    echo "[INFO] total leaves(gl) = ${TOTAL_LEAVES}  (nprobes: 1..${TOTAL_LEAVES})"

    # ---------------- QUERY+EVAL (delete pred immediately) ----------------
    echo
    echo "================== [QUERY+EVAL] ${DATASET_NAME} K=${KMEANS_K} =================="

    for TOPK in "${TOPK_LIST[@]}"; do
      if (( TOPK == 10 )); then
        GT_IDS="${GT10_IDS}"; GT_DK2="${GT10_DK2}"
      else
        GT_IDS="${GT100_IDS}"; GT_DK2="${GT100_DK2}"
      fi

      echo "----- topk=${TOPK} -----"
      for NP in $(seq 1 "${TOTAL_LEAVES}"); do
        if already_done "${SUMMARY_CSV}" "${DATASET_NAME}" "${KMEANS_K}" "${TOPK}" "${NP}"; then
          continue
        fi

        PRED_OUT="${WORK_DIR}/pred_k${TOPK}_np${NP}.txt"
        TMP_TIME="${PRED_OUT}.time"
        rm -f "${PRED_OUT}" "${TMP_TIME}"

        set +e
        /usr/bin/time -f "%e" -o "${TMP_TIME}" \
          "${BIN}" \
            --mode 1 \
            --index-path "${INDEX_PATH}" \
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
          echo "[WARN] query crashed: ${DATASET_NAME} K=${KMEANS_K} topk=${TOPK} nprobes=${NP} rc=${rc}" >&2
          rm -f "${PRED_OUT}" "${TMP_TIME}"
          continue
        fi

        elapsed="$(cat "${TMP_TIME}" 2>/dev/null || true)"
        rm -f "${TMP_TIME}"
        : "${elapsed:=0}"
        printf '[WALL] %s(sec)\n' "${elapsed}" >> "${PRED_OUT}"

        if ! grep -q '^PRED ' "${PRED_OUT}"; then
          echo "[WARN] no PRED lines -> skip eval: ${PRED_OUT}" >&2
          rm -f "${PRED_OUT}"
          continue
        fi

        query_wall_sec="$(get_wall_sec_from_file "${PRED_OUT}")"
        : "${query_wall_sec:=0}"

        strict="0.0"; tie="0.0"
        IFS=',' read -r strict tie < <(
          python3 "${EVAL_PY}" \
            --base "${BASE_BIN}" \
            --queries "${QUERY_BIN}" \
            --gt-ids "${GT_IDS}" \
            --gt-dk2 "${GT_DK2}" \
            --pred-log "${PRED_OUT}" \
            --dim "${D}" \
            --k "${TOPK}"
        )

        echo "${DATASET_NAME},${KMEANS_K},${TOPK},${NP},${TOTAL_LEAVES},${LEAF_SIZE},${M},${EFC},${EF},${build_total_sec},${kmeans_shard_sec},${build_shard_indexes_sec},${query_wall_sec},${strict},${tie},${INDEX_DIR}" \
          >> "${SUMMARY_CSV}"

        # Delete pred immediately (save space).
        rm -f "${PRED_OUT}"
      done
    done

    # Delete temp directories only (keep index).
    rm -rf "${WORK_DIR}"
    echo "[DONE] tmp cleaned, index kept: ${INDEX_DIR}"
  done

  echo
  echo "[DONE] dataset finished: ${DATASET_NAME} -> ${SUMMARY_CSV}"
done

echo
echo "======================================================="
echo "[DONE] ALL datasets done"
echo "======================================================="
