#pragma once
#include <cstdint>
#include <vector>

bool try_run_sharded_query(const char* index_root,
                           const char* queries_path,
                           unsigned int queries_size,
                           int D,
                           unsigned int k,
                           unsigned int ef,
                           unsigned int nprobes,
                           unsigned int sprobes,
                           const char* gt_bin_path,                // nullptr 가능
                           bool enable_cluster_recall,             // 현재는 미사용; 인터페이스 유지
                           const char* global_leaf_of_point_path,  // nullptr 가능
                           const char* cluster_recall_csv_path     // nullptr 가능
                           );