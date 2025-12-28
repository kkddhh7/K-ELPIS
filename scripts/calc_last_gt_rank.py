#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, re, statistics
from pathlib import Path

"""
Input: CSV from cluster_recall_path (leaf_lb_gt_full_*.csv)
Goal: compute Last-GT Rank per qid

Definition:
- selected_leaves in visit order
- gt_leaves containing ground truth
- find first occurrence positions in selected_leaves (1-based)
- max of those positions = Last-GT Rank
- if no GT leaf is selected, Last-GT Rank = NA (or len(selected)+1 by policy)
"""

def parse_leaf_list(s: str):
    # CSV may contain "1 2 3" or "[1,2,3]" formats; parse leniently.
    s = s.strip()
    if not s:
        return []
    # Extract numbers only.
    nums = re.findall(r"-?\d+", s)
    out = []
    for n in nums:
        v = int(n)
        if v < 0:  # Skip negative values like -1.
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
        # Field names vary; detect likely columns.
        # Expected: qid, selected_leaves, gt_leaves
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

    # Print a brief summary.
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
