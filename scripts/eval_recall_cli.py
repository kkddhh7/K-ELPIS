#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, sys, os, re
import numpy as np
from pathlib import Path

def load_f32(path, dim):
    a = np.fromfile(path, dtype=np.float32)
    assert a.size % dim == 0, f"{path} size not divisible by D={dim}"
    return a.reshape(-1, dim)

def load_u32(path, k):
    a = np.fromfile(path, dtype=np.uint32)
    assert a.size % k == 0, f"{path} size not divisible by k={k}"
    return a.reshape(-1, k)

def strict_recall(pred, gt):
    K = gt.shape[1]
    hits = [(len(set(p.tolist()) & set(g.tolist())) / K) for p, g in zip(pred, gt)]
    return float(np.mean(hits))

def tie_tolerant_recall(pred, Q, X, gt_dk2, eps=1e-8):
    N, K = pred.shape
    M = X.shape[0]
    r = []
    for i in range(N):
        idx = np.unique(pred[i].astype(np.int64))
        mask = (idx >= 0) & (idx < M)
        idx = idx[mask]
        if idx.size == 0:
            r.append(0.0)
            continue
        B = X[idx]
        d2 = np.einsum('ij,ij->i', Q[i:i+1]-B, Q[i:i+1]-B, dtype=np.float32)
        hits = np.count_nonzero(d2 <= gt_dk2[i] + eps)
        r.append(hits / K)
    return float(np.mean(r))

def load_pred_ids_from_log(log_path, k):
    out = []
    with open(log_path, "r") as f:
        for line in f:
            if line.startswith("PRED "):
                toks = line.strip().split()[1:1+k]
                if len(toks) == k:
                    out.append([int(x) for x in toks])
    if not out:
        raise RuntimeError(f"PRED lines not found in {log_path}")
    return np.array(out, dtype=np.uint32)

# ---- shard idmap 병합: s0/s1/.../idmap.u32를 shard index 순으로 이어붙임 ----
def build_global_idmap(index_dir: str):
    idx_dir = Path(index_dir)
    shard_dirs = []
    for d in idx_dir.iterdir():
        if d.is_dir():
            m = re.fullmatch(r"s(\d+)", d.name)
            if m and (d / "idmap.u32").exists():
                shard_dirs.append((int(m.group(1)), d))
    shard_dirs.sort(key=lambda x: x[0])

    if not shard_dirs:
        return None  # idmap이 없으면 매핑 불가

    maps = []
    total = 0
    for sid, d in shard_dirs:
        mp = np.fromfile(d / "idmap.u32", dtype=np.uint32)
        maps.append(mp)
        total += mp.size

    g2b = np.empty(total, dtype=np.uint32)
    off = 0
    for mp in maps:
        g2b[off:off+mp.size] = mp
        off += mp.size
    return g2b  # 그래프 전역노드ID -> base 글로벌ID

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--gt-ids", required=True)
    ap.add_argument("--gt-dk2", required=True)
    ap.add_argument("--pred-log", required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--index-dir", required=False, help="ELPIS index_sK/ 디렉토리(샤딩일 때 idmap 자동매핑용)")
    ap.add_argument("--eps", type=float, default=1e-8)
    args = ap.parse_args()

    D, K = args.dim, args.k
    X       = np.memmap(args.base, dtype=np.float32, mode="r").reshape(-1, D)
    Q       = load_f32(args.queries, D)
    GT      = load_u32(args.gt_ids, K)     # GT는 글로벌 base ID (0-based로 가정)
    GT_DK2  = np.fromfile(args.gt_dk2, dtype=np.float32)
    PRED    = load_pred_ids_from_log(args.pred_log, K)

    N = min(len(Q), len(GT), len(GT_DK2), len(PRED))
    Q, GT, GT_DK2, PRED = Q[:N], GT[:N], GT_DK2[:N], PRED[:N]

    # 후보 변형들 구성
    variants = []
    PRED_raw0 = PRED
    PRED_rawm1 = np.where(PRED > 0, PRED - 1, PRED)

    variants.append(("raw0", PRED_raw0))
    variants.append(("raw-1", PRED_rawm1))

    g2b = None
    if args.index_dir:
        g2b = build_global_idmap(args.index_dir)
        if g2b is not None:
            # 범위를 벗어나는 값은 클리핑하지 않고, 나중 평가에서 자연히 0 리콜이 나오게 둔다
            mask0 = (PRED_raw0 >= 0) & (PRED_raw0 < g2b.size)
            mask1 = (PRED_rawm1 >= 0) & (PRED_rawm1 < g2b.size)

            # 맵핑: 그래프 전역ID -> base 글로벌ID
            mapped0 = PRED_raw0.copy()
            mapped1 = PRED_rawm1.copy()
            mapped0[mask0] = g2b[mapped0[mask0]]
            mapped1[mask1] = g2b[mapped1[mask1]]

            variants.append(("map0", mapped0))
            variants.append(("map-1", mapped1))

    # 샘플로 가장 그럴듯한 변형 선택
    S = min(200, N)
    best_name, best_pred, best_score = None, None, -1.0
    for name, arr in variants:
        sc = strict_recall(arr[:S], GT[:S])
        print(f"[Indexing] try {name:6s} -> sample strict={sc:.6f}", file=sys.stderr)
        if sc > best_score:
            best_name, best_pred, best_score = name, arr, sc

    print(f"[Indexing] chosen={best_name} (sample strict={best_score:.6f})", file=sys.stderr)

    r_strict = strict_recall(best_pred, GT)
    r_toler  = tie_tolerant_recall(best_pred, Q, X, GT_DK2, eps=args.eps)

    # bash 파싱용: 표준출력에 CSV 한 줄
    print(f"{r_strict:.6f},{r_toler:.6f}")

if __name__ == "__main__":
    main()