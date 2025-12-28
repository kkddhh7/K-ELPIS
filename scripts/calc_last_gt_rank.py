#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, re, statistics
from pathlib import Path

"""
입력: cluster_recall_path로 생성된 CSV (leaf_lb_gt_full_*.csv)
목표: 각 qid에 대해 Last-GT Rank 계산

정의(네가 말한 것):
- 실제 탐색한 leaf 순서대로 나열(selected_leaves)
- GT가 들어있는 leaf들(gt_leaves)
- selected_leaves에서 gt_leaves가 처음 등장하는 위치들을 구함(1-based)
- 그 위치들의 최댓값 = Last-GT Rank
- GT leaf가 하나도 선택되지 않았다면 Last-GT Rank = NA(또는 len(selected)+1 등으로 정의 가능)
"""

def parse_leaf_list(s: str):
    # CSV에 "1 2 3" 또는 "[1,2,3]" 등 여러 포맷이 섞일 수 있으니 최대한 관대하게 파싱
    s = s.strip()
    if not s:
        return []
    # 숫자만 뽑기
    nums = re.findall(r"-?\d+", s)
    out = []
    for n in nums:
        v = int(n)
        if v < 0:  # -1 같은 값은 제외
            continue
        out.append(v)
    return out

def compute_last_gt_rank(selected, gt_leaves):
    pos = {}
    for i, leaf in enumerate(selected, start=1):  # 1-based
        if leaf not in pos:
            pos[leaf] = i
    ranks = [pos[g] for g in gt_leaves if g in pos]
    if not ranks:
        return None
    return max(ranks)

def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <leaf_lb_gt_full.csv> [out_csv]")
        sys.exit(1)

    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else in_path.with_suffix(".last_gt_rank.csv")

    rows_out = []
    with in_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        # 필드명이 뭔지 모르니(너 코드의 recall_logger 포맷을 여기서 확정 못 함)
        # 가능한 후보 이름들로 찾는다.
        # 기대: qid, selected_leaves, gt_leaves
        fieldnames = reader.fieldnames or []
        def pick(*cands):
            for c in cands:
                if c in fieldnames: return c
            return None

        qid_col = pick("qid", "q", "query_id")
        sel_col = pick("selected", "selected_leaves", "selected_leaf_ids", "sel_leaves")
        gt_col  = pick("gt_leaves", "gt_leaf_ids", "gt", "true_leaves")

        if not (qid_col and sel_col and gt_col):
            print("[ERR] cannot detect columns.")
            print("      found columns:", fieldnames)
            print("      need something like: qid / selected_leaves / gt_leaves")
            sys.exit(2)

        for r in reader:
            qid = int(r[qid_col])
            selected = parse_leaf_list(r[sel_col])
            gt_leaves = parse_leaf_list(r[gt_col])

            last = compute_last_gt_rank(selected, gt_leaves)
            rows_out.append((qid, last if last is not None else "NA", len(selected), len(set(gt_leaves))))

    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "last_gt_rank", "num_selected_leaves", "num_unique_gt_leaves"])
        w.writerows(rows_out)

    # 간단 요약 출력
    vals = [x[1] for x in rows_out if x[1] != "NA"]
    vals_int = list(map(int, vals)) if vals else []
    if vals_int:
        print(f"[OK] wrote: {out_path}")
        print(f"count={len(vals_int)}/{len(rows_out)} (hit any GT leaf)")
        print(f"mean={statistics.mean(vals_int):.3f}  median={statistics.median(vals_int):.3f}  max={max(vals_int)}")
    else:
        print(f"[OK] wrote: {out_path} (but no GT leaf hits)")

if __name__ == "__main__":
    main()