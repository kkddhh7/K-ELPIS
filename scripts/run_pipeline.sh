#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/run_pipeline.sh [options]

Required:
  --base PATH           Base vectors (float32, row-major)
  --queries PATH        Query vectors (float32, row-major)
  --gt-ids PATH         Ground-truth ids (uint32)
  --gt-dk2 PATH         Ground-truth dk2 (float32)
  --dim D               Vector dimension
  --k K                 Top-K
  --out-dir DIR         Output directory
  --index-dir DIR       Index output directory
  --leaf-size N         Leaf size
  --kmeans-k K          K-means shard count (1 for non-sharded)
  --M M                 HNSW M (maps to --kb)
  --efC EF              HNSW efConstruction (maps to --Lb)
  --ef EF               Search ef (maps to --L)
  --nprobes N           Number of probes

Optional:
  --bin PATH            ELPIS binary (default: code/build/ELPIS or code/Release/ELPIS)
  --dataset-size N      Dataset size (records)
  --queries-size N      Query size (records)
  --help                Show this help
USAGE
}

err() {
  echo "[ERROR] $*" >&2
  exit 1
}

file_size_bytes() {
  python3 - "$1" <<'PY'
import os
import sys
print(os.path.getsize(sys.argv[1]))
PY
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN=""
BASE=""
QUERIES=""
GT_IDS=""
GT_DK2=""
DIM=""
K=""
OUT_DIR=""
INDEX_DIR=""
LEAF_SIZE=""
KMEANS_K=""
M_VAL=""
EFC=""
EF=""
NPROBES=""
DATASET_SIZE=""
QUERIES_SIZE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin)
      BIN="$2"
      shift 2
      ;;
    --base)
      BASE="$2"
      shift 2
      ;;
    --queries)
      QUERIES="$2"
      shift 2
      ;;
    --gt-ids)
      GT_IDS="$2"
      shift 2
      ;;
    --gt-dk2)
      GT_DK2="$2"
      shift 2
      ;;
    --dim)
      DIM="$2"
      shift 2
      ;;
    --k)
      K="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --index-dir)
      INDEX_DIR="$2"
      shift 2
      ;;
    --leaf-size)
      LEAF_SIZE="$2"
      shift 2
      ;;
    --kmeans-k)
      KMEANS_K="$2"
      shift 2
      ;;
    --M)
      M_VAL="$2"
      shift 2
      ;;
    --efC)
      EFC="$2"
      shift 2
      ;;
    --ef)
      EF="$2"
      shift 2
      ;;
    --nprobes)
      NPROBES="$2"
      shift 2
      ;;
    --dataset-size)
      DATASET_SIZE="$2"
      shift 2
      ;;
    --queries-size)
      QUERIES_SIZE="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      err "Unknown argument: $1"
      ;;
  esac
done

DEFAULT_BIN="$ROOT/code/build/ELPIS"
if [[ ! -x "$DEFAULT_BIN" ]]; then
  DEFAULT_BIN="$ROOT/code/Release/ELPIS"
fi

if [[ -z "$BIN" ]]; then
  BIN="$DEFAULT_BIN"
fi

[[ -x "$BIN" ]] || err "ELPIS binary not found or not executable: $BIN"

[[ -f "$BASE" ]] || err "Base file not found: $BASE"
[[ -f "$QUERIES" ]] || err "Queries file not found: $QUERIES"
[[ -f "$GT_IDS" ]] || err "GT ids file not found: $GT_IDS"
[[ -f "$GT_DK2" ]] || err "GT dk2 file not found: $GT_DK2"

[[ -n "$DIM" ]] || err "--dim is required"
[[ -n "$K" ]] || err "--k is required"
[[ -n "$OUT_DIR" ]] || err "--out-dir is required"
[[ -n "$INDEX_DIR" ]] || err "--index-dir is required"
[[ -n "$LEAF_SIZE" ]] || err "--leaf-size is required"
[[ -n "$KMEANS_K" ]] || err "--kmeans-k is required"
[[ -n "$M_VAL" ]] || err "--M is required"
[[ -n "$EFC" ]] || err "--efC is required"
[[ -n "$EF" ]] || err "--ef is required"
[[ -n "$NPROBES" ]] || err "--nprobes is required"

mkdir -p "$OUT_DIR"
mkdir -p "$INDEX_DIR"

if [[ -z "$DATASET_SIZE" ]]; then
  bytes=$(file_size_bytes "$BASE")
  per=$((4 * DIM))
  if (( bytes % per != 0 )); then
    err "Base file size is not divisible by 4*dim (${per} bytes)"
  fi
  DATASET_SIZE=$((bytes / per))
fi

if [[ -z "$QUERIES_SIZE" ]]; then
  bytes=$(file_size_bytes "$QUERIES")
  per=$((4 * DIM))
  if (( bytes % per != 0 )); then
    err "Queries file size is not divisible by 4*dim (${per} bytes)"
  fi
  QUERIES_SIZE=$((bytes / per))
fi

TS=$(date -u +"%Y%m%dT%H%M%SZ")
PRED_LOG="$OUT_DIR/pred_${TS}.log"
TIME_LOG="$OUT_DIR/time_${TS}.txt"
SUMMARY="$OUT_DIR/summary.csv"

# 1) Build index
"$BIN" --mode 0 \
  --dataset "$BASE" \
  --dataset-size "$DATASET_SIZE" \
  --timeseries-size "$DIM" \
  --leaf-size "$LEAF_SIZE" \
  --kmeans-k "$KMEANS_K" \
  --kb "$M_VAL" \
  --Lb "$EFC" \
  --index-path "$INDEX_DIR"

# 2) Query
/usr/bin/time -p "$BIN" --mode 1 \
  --queries "$QUERIES" \
  --queries-size "$QUERIES_SIZE" \
  --timeseries-size "$DIM" \
  --k "$K" \
  --L "$EF" \
  --nprobes "$NPROBES" \
  --index-path "$INDEX_DIR" \
  > "$PRED_LOG" 2> "$TIME_LOG"

WALL_SEC=$(awk '/^real/ {print $2}' "$TIME_LOG")
if [[ -z "$WALL_SEC" ]]; then
  err "Failed to parse wall time from $TIME_LOG"
fi
printf "[WALL] %s(sec)\n" "$WALL_SEC" >> "$PRED_LOG"

# 3) Eval
EVAL_ARGS=(
  --base "$BASE"
  --queries "$QUERIES"
  --gt-ids "$GT_IDS"
  --gt-dk2 "$GT_DK2"
  --pred-log "$PRED_LOG"
  --dim "$DIM"
  --k "$K"
)
if [[ -n "$INDEX_DIR" ]]; then
  EVAL_ARGS+=(--index-dir "$INDEX_DIR")
fi

EVAL_CSV=$(python3 "$ROOT/scripts/eval_recall_cli.py" "${EVAL_ARGS[@]}" | tr -d '\r\n')
STRICT=${EVAL_CSV%%,*}
TIE=${EVAL_CSV##*,}

# 4) Append summary row
printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n" \
  "$TS" "$K" "$NPROBES" "$LEAF_SIZE" "$KMEANS_K" "$M_VAL" "$EFC" "$EF" \
  "$STRICT" "$TIE" "$PRED_LOG" >> "$SUMMARY"

echo "[OK] strict=${STRICT} tie=${TIE} pred_log=${PRED_LOG}" >&2
