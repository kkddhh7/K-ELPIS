#pragma once
#include <cstdint>
#include <vector>

bool try_run_queryengine_sharded_query(const char *index_root, const char *queries_path,
                                       unsigned int queries_size, int D, unsigned int k,
                                       unsigned int ef, unsigned int nprobes,
                                       unsigned int sprobes,
                                       const char *gt_bin_path, // Nullable.
                                       bool enable_cluster_recall, // Currently unused; kept for API.
                                       const char *global_leaf_of_point_path, // Nullable.
                                       const char *cluster_recall_csv_path    // Nullable.
);
