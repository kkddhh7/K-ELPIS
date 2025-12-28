// Index settings and runtime configuration.

#ifndef herculesHNSW_SETTING_H
#define herculesHNSW_SETTING_H
#include "globals.h"
#include "iostream"

#include <climits>
class Setting {
  public:
    Setting(const char *index_path_hercules, const char *index_path_hnsw,
            unsigned int timeseries_size, unsigned int init_segments, unsigned int max_leaf_size,
            double buffered_memory_size, int i, int i1);
    void toString();
    const char *index_path_hercules;
    const char *index_path_hnsw;
    unsigned short timeseries_size;
    unsigned short init_segments;
    unsigned int max_leaf_size;
    double buffered_memory_size;
    unsigned short max_filename_size;
    int efconstruction;
    int M;
    bool cluster_recall = false;               // Enable/disable cluster recall.
    const char *leaf_of_point_path = nullptr;  // Path to point-to-leaf mmap file.
    const char *cluster_recall_path = nullptr; // CSV path (null to skip).
    uint32_t corpus_size_N = 0;                // Total number of points (N).
};

#endif //herculesHNSW_SETTING_H
