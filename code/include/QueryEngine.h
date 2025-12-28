// Query engine interfaces and helpers for K-ELPIS.

#ifndef herculesHNSW_QUERYENGINE_H
#define herculesHNSW_QUERYENGINE_H

#include "Index.h"
#include "globals.h"
#include "hnswlib/hnswlib.h"
#include "pqueue.h"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <future>
#include <pthread.h>
#include <queue>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct query_result query_result;

typedef struct bsf_snapshot bsf_snapshot;

typedef struct q_index q_index;

typedef struct query_worker_data worker_backpack__;

struct CompareByFirst {
    constexpr bool operator()(std::pair<float, unsigned int> const &a,
                              std::pair<float, unsigned int> const &b) const noexcept {
        return a.first < b.first;
    }
};

class QueryEngine {
  public:
    struct DumpConfig {
        bool dump_all_leaves = false;
        std::string dump_dir;
        int shard_id = -1;
    };

    QueryEngine();

    QueryEngine(const char *query_filename, Index *index, int ef, unsigned int nprobes,
                bool parallel, unsigned int nworker, bool flatt, int k, bool silent = false);

    Index *index;
    const char *query_filename;
    unsigned int nprobes;
    queue<unsigned int> visited;
    bool parallel;
    unsigned int nworker;
    std::priority_queue<std::pair<float, unsigned int>, std::vector<std::pair<float, unsigned int>>>
        top_candidates;
    FILE *query_file;
    bool silent = false;

    querying_stats stats;
    float *results;
    unsigned int *result_ids;
    worker_backpack__ *qwdata;
    pqueue_t *pq;
    pqueue_t *candidate_leaves;
    void closeFile();

    file_position_type total_records;

    void queryBinaryFile(int q_num, unsigned int k, int i);

    void printKNN(float *results, int k, double time, queue<unsigned int> &visited, bool para = 0);

    void searchNpLeafParallel(ts_type *query_ts, unsigned int k, unsigned int nprobes);

    void setEF(Node *node, int ef);

    inline void copypq(query_worker_data *pData, priority_queue<pair<float, unsigned int>> queue);

    ~QueryEngine();

    uint32_t running_qid = 0;

    unsigned short *flags;
    unsigned short curr_flag;

    const uint32_t *gt_ptr = nullptr; // External GT pointer (Q x gt_k).
    int gt_k = 0;
    LeafOfPointReader leaf_reader;
    ClusterRecallLogger recall_logger;
    bool recall_enabled = false;
    int gt_rows = 0;

    inline void setGroundTruth(const uint32_t *ptr, int k, int rows) {
        gt_ptr = ptr;
        gt_k = k;
        gt_rows = rows;
    }

    std::vector<std::pair<uint32_t, float>> last_selected_leaf_pairs_;

    // TODO: Unused in current build; keep for single-query path until wired in.
    bool
    searchSingle(ts_type *query_ts, unsigned int k, unsigned int nprobes,
                 std::vector<std::pair<float, uint32_t>> &out_ids_and_dists,
                 std::vector<uint32_t> *optional_selected_leaves = nullptr,
                 std::vector<std::pair<uint32_t, float>> *optional_selected_leaf_pairs = nullptr);

    unsigned int leaf_count = 0;

    // TODO: Accessors below are unused in current build; keep for profiling hooks.
    double routing_sec_sum = 0.0;
    double hnsw_sec_sum = 0.0;
    double merge_sec_sum = 0.0;
    double app_hnsw_sec_sum = 0.0;

    inline double routingSeconds() const { return routing_sec_sum; }
    inline double hnswSeconds() const { return hnsw_sec_sum; }
    inline double mergeSeconds() const { return merge_sec_sum; }
    inline double stageASeconds() const { return routing_sec_sum + app_hnsw_sec_sum; }
    inline double stageBSeconds() const {
        return (hnsw_sec_sum - app_hnsw_sec_sum) + merge_sec_sum;
    }

    bool routeOnly(ts_type *query_ts,
                   unsigned int max_leaves, // 0 means no limit.
                   std::vector<std::pair<uint32_t, float>> &out_leaf_pairs);

    bool hnswAtLeaf(ts_type *query_ts, unsigned int k,
                    uint32_t leaf_id, // Node::id (if your code is 1-based, adjust at call site).
                    std::vector<std::pair<float, uint32_t>> &out_ids_and_dists);

    bool searchAtLeaf(uint32_t leaf_id_local, ts_type *query_ts, unsigned int k,
                      std::vector<std::pair<float, uint32_t>> &out_results);

    inline void setDumpConfig(const DumpConfig &c) { dump_cfg_ = c; }
    void dump_all_leaves_lb_eapca(uint32_t qid, const float *qvec);
    // TODO: Unused in current build; keep for debugging dumps until CLI exposes it.
    void dump_all_shard_centroid_dists(uint32_t qid, const float *qvec);
    void dump_all_shard_leaf_lb(uint32_t qid, const float *qvec);

  private:
    std::vector<uint32_t> last_selected_leaves_;
    void log_cluster_recall_(const std::vector<uint32_t> &selected);
    std::unordered_map<uint32_t, Node *> leaf_cache_;
    Node *findLeafById_(Node *cur, uint32_t want);
    DumpConfig dump_cfg_;
};

/**
  @param ts_type distance;
  @param struct hercules_node *node;
  @param ts_type max_distance;
  @param size_t pqueue_position;//unsigned long
 */
struct query_result {
    ts_type distance;
    Node *node;
    hnswlib::labeltype ts_num;
    ts_type max_distance;
    size_t pqueue_position;
};
/**
  @param ts_type distance;
  @param double time;
*/
struct bsf_snapshot {
    ts_type distance;
    double time;
};

/** Data structure for sorting the query.
  @param double value;
  @param      int  index;
 */
struct q_index {
    double value;
    int index;
};

static int cmp_pri(double next, double curr) { return (next > curr); }

static double get_pri(void *a) { return (double)((struct query_result *)a)->distance; }
static double get_max_pri(void *a) { return (double)((struct query_result *)a)->max_distance; }

static void set_pri(void *a, double pri) { ((struct query_result *)a)->distance = (float)pri; }

static void set_max_pri(void *a, double pri) {
    ((struct query_result *)a)->max_distance = (float)pri;
}

static size_t get_pos(void *a) { return ((struct query_result *)a)->pqueue_position; }

static void set_pos(void *a, size_t pos) { ((struct query_result *)a)->pqueue_position = pos; }

static double get_pri2(void *a) { return (double)((candidate *)a)->dist; }
static void set_pri2(void *a, double pri) { ((candidate *)a)->dist = (float)pri; }

static size_t get_pos2(void *a) { return ((candidate *)a)->pqueue_position; }

static void set_pos2(void *a, size_t pos) { ((candidate *)a)->pqueue_position = pos; }
//

typedef struct query_worker_data {
    std::priority_queue<std::pair<float, unsigned int>, std::vector<std::pair<float, unsigned int>>>
        *top_candidates;
    ts_type *kth_bsf;
    int id;
    querying_stats *stats;
    //float * localknn;
    float bsf;
    unsigned short local_nprobes;
    bool end;
    unsigned short *flags;
    unsigned short curr_flag;

} worker_backpack__;

#endif //herculesHNSW_QUERYENGINE_H
