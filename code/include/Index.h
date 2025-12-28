// Index structure and persistence for K-ELPIS.

#ifndef herculesHNSW_INDEX_H
#define herculesHNSW_INDEX_H
#include "BufferManager.h"
#include "Node.h"
#include "Setting.h"
#include "cluster_recall.h"
#include "hnswlib/hnswlib.h"
#include "stdio.h"
#include "stdlib.h"
#include "string.h"
#include "sys/stat.h"

#include <cstdint>
#include <dirent.h>
#include <iostream>
#include <unistd.h>
using namespace std;
class Node;
class BufferManager;
class Setting;
typedef struct timelapse timelapse;
class Index {
  public:
    Index(char *root_directory, unsigned int mode);
    ~Index();
    Setting *index_setting;
    Node *first_node;
    BufferManager *buffer_manager;
    timelapse *time_stats;
    LeafOfPointWriter *leaf_writer;

    static Index *initIndex(char *path, unsigned int size, double size1, unsigned int segments,
                            unsigned int size2, int construction, int m);
    void buildIndexFromBinaryData(char *dataset, file_position_type dataset_size);

    bool addFileBuffer(Node *pNode) const;

    void write();

    static Index *Read(char *path, unsigned int mode);
    unsigned int in_memory;
    int ef;
    hnswlib::L2Space *l2space;

    Node **getLeaves();

    bool is_sharded() const;     // Single-index implementation.
    uint32_t num_leaves() const; // Total leaf count.
    float compute_LB_EAPCA(const float *qvec,
                           uint32_t global_leaf_id) const; // Leaf lower bound.

    // Sharding helpers (stubs; safe to call in single-index mode).
    uint32_t num_shards() const;                    // 1
    uint32_t num_leaves_in_shard(uint32_t s) const; // s==0 ? num_leaves() : 0
    uint32_t global_leaf_id(uint32_t s,
                            uint32_t local_leaf) const; // s==0 ? local_leaf : UINT32_MAX
    float centroid_distance(const float *qvec,
                            uint32_t shard_id) const; // 0.0f (stub).
    // TODO: Unused in current build; keep until callers are confirmed.
    bool leaf_exists(uint32_t leaf_id) const;
    void set_current_shard_centroid(const float *c, int dim);

  protected:
    Index(char *index_path, unsigned int time_series_size, double buffered_memory_size,
          unsigned int init_segments, unsigned int leaf_size, int efConstruction, int M);

    bool insertTS(ts_type *pDouble);

    char *getIndexFilename() const;

  private:
    size_t global_id_counter = 0;
    Node *findLeafById_(Node *cur, uint32_t want) const;
    std::vector<float> current_shard_centroid_;
    bool has_current_centroid_ = false;
};
struct timelapse {
    double index_building_time;
    double querying_time;
};

#endif //herculesHNSW_INDEX_H
