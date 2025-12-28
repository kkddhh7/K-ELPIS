// QueryEngine sharded query path for K-ELPIS.
#include "QueryEngine_shard.h"

#include "Index.h"
#include "Node.h"
#include "QueryEngine.h"
#include "cluster_recall.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using std::size_t;

// ---------- Local helpers ----------
static std::vector<float> read_f32_bin_(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
        return {};
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0 || (sz % 4) != 0) {
        std::fclose(f);
        return {};
    }
    size_t n = (size_t)sz / 4;
    std::vector<float> buf(n);
    size_t got = std::fread(buf.data(), 4, n, f);
    std::fclose(f);
    if (got != n)
        return {};
    return buf;
}
static inline float l2_(const float *a, const float *b, int D) {
    float s = 0.f;
    for (int i = 0; i < D; i++) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}
static bool load_shards_meta_(const std::string &meta_path,
                              std::vector<std::pair<std::string, size_t>> &metas) {
    FILE *f = std::fopen(meta_path.c_str(), "r");
    if (!f)
        return false;
    metas.clear();
    char sp[4096];
    size_t cnt;
    while (std::fscanf(f, "%4095s %zu", sp, &cnt) == 2) {
        std::string p(sp);
        if (p.back() != '/')
            p.push_back('/');
        metas.emplace_back(p, cnt);
    }
    std::fclose(f);
    return !metas.empty();
}
static std::vector<uint32_t> read_u32_bin_(const std::string &path) {
    FILE *f = std::fopen(path.c_str(), "rb");
    if (!f)
        return {};
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz < 0 || (sz % 4) != 0) {
        std::fclose(f);
        return {};
    }
    size_t n = (size_t)sz / 4;
    std::vector<uint32_t> buf(n);
    size_t got = std::fread(buf.data(), 4, n, f);
    std::fclose(f);
    if (got != n)
        return {};
    return buf;
}

// Unique key for (shard, local_leaf).
static inline uint64_t make_sl_key(uint32_t s, uint32_t l) {
    return (uint64_t(s) << 32) | uint64_t(l);
}

// ---------- Main entry ----------
bool try_run_queryengine_sharded_query(const char *index_root, const char *queries_path,
                                       unsigned int queries_size, int D, unsigned int k,
                                       unsigned int ef, unsigned int nprobes,
                                       unsigned int sprobes, const char *gt_bin_path,
                                       bool enable_cluster_recall,
                                       const char *global_leaf_of_point_path,
                                       const char *cluster_recall_csv_path) {
    (void)sprobes;
    (void)global_leaf_of_point_path;
    // ----- GT loading -----
    std::vector<uint32_t> gt;
    int gt_k = 0, gt_rows = 0;
    if (gt_bin_path) {
        struct stat st{};
        if (stat(gt_bin_path, &st) == 0 && st.st_size % sizeof(uint32_t) == 0) {
            size_t total_u32 = (size_t)st.st_size / sizeof(uint32_t);
            gt_k = 10; // qx10 default (override via options if needed).
            if (total_u32 % (size_t)gt_k == 0) {
                gt_rows = (int)(total_u32 / (size_t)gt_k);
                gt.resize(total_u32);
                if (FILE *fg = fopen(gt_bin_path, "rb")) {
                    fread(gt.data(), sizeof(uint32_t), gt.size(), fg);
                    fclose(fg);
                } else {
                    gt.clear();
                    gt_k = gt_rows = 0;
                }
            }
        }
    }

    // ----- CSV logger -----
    ClusterRecallLogger cr_logger;
    bool do_log_csv =
        (enable_cluster_recall && cluster_recall_csv_path && *cluster_recall_csv_path);
    if (do_log_csv) {
        if (!cr_logger.open(cluster_recall_csv_path)) {
            std::fprintf(stderr, "[WARN] cannot open csv: %s\n", cluster_recall_csv_path);
            do_log_csv = false;
        }
    }
    // 0) Check for shards.meta.
    std::string root(index_root ? index_root : "");
    if (root.empty())
        return false;
    if (root.back() != '/')
        root.push_back('/');
    std::string meta_path = root + "shards.meta";
    struct stat st_meta{};
    if (stat(meta_path.c_str(), &st_meta) != 0) {
        return false; // No sharded layout; fall back to non-sharded path.
    }

    // 1) Load shards.meta and centroids.
    std::vector<std::pair<std::string, size_t>> shards; // (path, count)
    if (!load_shards_meta_(meta_path, shards) || shards.empty()) {
        std::fprintf(stderr, "[ERR] shards.meta parse failed: %s\n", meta_path.c_str());
        std::exit(1);
    }
    std::string cen_path = root + "kmeans_centroids.bin";
    auto C = read_f32_bin_(cen_path);
    if (C.empty()) {
        std::fprintf(stderr, "[ERR] cannot read centroids: %s\n", cen_path.c_str());
        std::exit(1);
    }
    const unsigned int K = (unsigned int)shards.size();
    if (C.size() != (size_t)K * (size_t)D) {
        std::fprintf(stderr, "[ERR] centroids shape mismatch: got=%zu, expect=%u x %d\n", C.size(),
                     K, D);
        std::exit(1);
    }

    // Always load idmaps (local-to-global id mapping).
    std::vector<std::vector<uint32_t>> idmaps(K);
    for (uint32_t c = 0; c < K; ++c) {
        idmaps[c] = read_u32_bin_(shards[c].first + "idmap.u32");
    }

    // Optional: recall/CSV resources only when enabled.
    std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> gid2sl;
    std::vector<LeafOfPointReader> lof_local; // Allocate only if needed.
    if (enable_cluster_recall) {
        lof_local.resize(K);
        for (uint32_t c = 0; c < K; ++c) {
            std::string lof_local_path = shards[c].first + "leaf_of_point.mmap";
            if (!lof_local[c].open(lof_local_path.c_str(), (int64_t)shards[c].second)) {
                std::fprintf(stderr, "[WARN] cannot open local leaf_of_point: %s\n",
                             lof_local_path.c_str());
                continue;
            }
            for (uint32_t i = 0; i < idmaps[c].size(); ++i) {
                gid2sl[idmaps[c][i]] = {c, i};
            }
        }
    }

    // 2) Prepare Index/QueryEngine per shard (silent=true).
    struct ShardCtx {
        std::string path;
        size_t count;
        Index *idx;
        QueryEngine *qe;
    };
    std::vector<ShardCtx> ctxs;
    ctxs.reserve(K);
    for (unsigned int c = 0; c < K; c++) {
        Node::ResetStatics(); // Reset static counters (num_leaf_node, etc.).

        Index *idx = Index::Read(const_cast<char *>(shards[c].first.c_str()), 1);
        // GT/recall is logged globally rather than per-shard; keep shard engines silent.
        QueryEngine *qe = new QueryEngine(/*query_filename=*/nullptr, idx, ef, nprobes,
                                          /*parallel*/ false, /*nworker*/ 0,
                                          /*flatt*/ false, /*k*/ k, /*silent*/ true);
        if (gt_bin_path) {
            // Optional: set per-shard GT here if needed.
            // Global recall is typically handled by the CSV logger.
        }
        ctxs.push_back({shards[c].first, shards[c].second, idx, qe});
    }

    // 3) Open query file (stream one vector at a time).
    FILE *qf = std::fopen(queries_path, "rb");
    if (!qf) {
        std::fprintf(stderr, "Queries file %s not found!\n", queries_path);
        std::exit(1);
    }
    std::fseek(qf, 0, SEEK_END);
    long qsz = std::ftell(qf);
    std::fseek(qf, 0, SEEK_SET);
    size_t one = (size_t)D * sizeof(float);
    if ((long)(queries_size * one) > qsz) {
        std::fprintf(stderr, "File %s has only %zu records!\n", queries_path, (size_t)qsz / one);
        std::fclose(qf);
        std::exit(1);
    }

    // 4) Loop: route (sprobes==0 -> K), search shards, merge globally.
    std::vector<float> qvec(D);
    for (unsigned int qi = 0; qi < queries_size; ++qi) {
        // Global state for this query.
        std::vector<std::pair<uint32_t, uint32_t>> selected_exact;
        std::unordered_set<uint64_t> seen_sl;
        if (do_log_csv) {
            selected_exact.reserve(nprobes);
            seen_sl.reserve((size_t)nprobes * 2);
        }

        size_t got = std::fread(qvec.data(), sizeof(float), (size_t)D, qf);
        if (got != (size_t)D) {
            std::fprintf(stderr, "[ERR] fread query %u\n", qi);
            break;
        }

        const float *qptr = qvec.data();

        // --- (qi loop) inside try_run_queryengine_sharded_query ---
        std::priority_queue<std::pair<float, uint32_t>>
            global_topk; // (dist, global_id), keep size<=k

        // 1) Compute centroid distances and sort shards.
        std::vector<std::pair<float, int>> dists;
        dists.reserve(K);
        for (unsigned int c = 0; c < K; c++) {
            const float *cen = &C[(size_t)c * (size_t)D];
            dists.emplace_back(l2_(qptr, cen, D), (int)c);
        }
        std::sort(dists.begin(), dists.end(), [](auto &a, auto &b) { return a.first < b.first; });

        unsigned int remaining = nprobes;

        for (unsigned int si = 0; si < K && remaining > 0; ++si) {
            int sid = dists[si].second;
            auto &sc = ctxs[(size_t)sid];

            // Leaves to take from this shard = remaining budget (clamped by leaf_count).
            unsigned int take = std::min<unsigned int>(remaining, (unsigned int)sc.qe->leaf_count);
            if (take == 0)
                break;

            std::vector<std::pair<uint32_t, float>> leaf_pairs_local; // (leaf_id_local, lb)
            sc.qe->routeOnly(qvec.data(), take, leaf_pairs_local);
            if (leaf_pairs_local.empty())
                continue;

            // 2) Search shard leaves in order while consuming budget.
            for (size_t li = 0; li < leaf_pairs_local.size() && remaining > 0; ++li) {
                uint32_t leaf_id_local = leaf_pairs_local[li].first;
                if (do_log_csv) {
                    const uint64_t key = make_sl_key((uint32_t)sid, leaf_id_local);
                    if (seen_sl.insert(key).second)
                        selected_exact.emplace_back((uint32_t)sid, leaf_id_local);
                }

                std::vector<std::pair<float, uint32_t>> local_res; // (dist, local_point_id)
                sc.qe->hnswAtLeaf(qvec.data(), k, leaf_id_local, local_res);

                // merge to global_topk (local point id -> global id)
                for (auto &pr : local_res) {
                    uint32_t local_pid = pr.second;
                    if (local_pid >= idmaps[(size_t)sid].size())
                        continue; // Guard against OOB.
                    uint32_t gid_global = idmaps[(size_t)sid][local_pid];
                    global_topk.emplace(pr.first, gid_global);
                    if (global_topk.size() > k)
                        global_topk.pop();
                }
                remaining--;
            }
        }

        // 3) global_topk -> final vector (small dist first)
        std::vector<std::pair<float, uint32_t>> final;
        final.reserve(k);
        while (!global_topk.empty()) {
            final.push_back(global_topk.top());
            global_topk.pop();
        }
        std::reverse(final.begin(), final.end());

        // Preserve output format (sqrt distance, 0-based id).
        std::printf("----------%u-NN RESULTS----------- | 0 | visited nodes : \n", k);
        for (unsigned int i = 0; i < k; i++) {
            float d = (i < final.size()) ? std::sqrt(final[i].first)
                                         : std::numeric_limits<float>::infinity();
            uint32_t gid = (i < final.size()) ? final[i].second : 0u;
            std::printf(" K N°%u  => Distance : %f | Node ID : %u | Time  : %f |Total DC : %lu | "
                        "HDC : %lu | BDC : %lu \n",
                        i + 1, d, gid, 0.0, 0ul, 0ul, 0ul);
        }
        std::printf("PRED ");
        for (unsigned int i = 0; i < k; i++) {
            uint32_t gid = (i < final.size()) ? final[i].second : 0u;
            std::printf("%u%s", gid, (i + 1 < k) ? " " : "");
        }
        std::printf("\n");

        if (do_log_csv && gt_k > 0 && !gt.empty() && (int)qi < gt_rows) {
            // Selected set keyed by (shard, local_leaf).
            std::unordered_set<uint64_t> sel_set;
            sel_set.reserve(selected_exact.size() * 2);
            for (auto &p : selected_exact)
                sel_set.insert(make_sl_key(p.first, p.second));

            int hits = 0;
            std::vector<std::pair<uint32_t, uint32_t>> gt_sl; // (shard, local_leaf) for GT
            gt_sl.reserve(gt_k);

            const uint32_t *row = &gt[(size_t)qi * (size_t)gt_k];
            for (int i = 0; i < gt_k; ++i) {
                // Assume GT uses 0-based global ids.
                uint32_t gid0 = row[i];

                // Map 0-based global id to (shard, local_index).
                auto it = gid2sl.find(gid0);
                if (it == gid2sl.end()) {
                    gt_sl.emplace_back(UINT32_MAX, UINT32_MAX);
                    continue;
                }
                uint32_t s = it->second.first;   // shard id
                uint32_t li = it->second.second; // Local point index in shard.

                if (s >= K || li >= shards[s].second) {
                    gt_sl.emplace_back(UINT32_MAX, UINT32_MAX);
                    continue;
                }
                if (lof_local.empty() || lof_local[s].data == nullptr) {
                    gt_sl.emplace_back(UINT32_MAX, UINT32_MAX);
                    continue;
                }

                // Local leaf id containing the GT point.
                uint32_t lid_local = lof_local[s].data[li];
                gt_sl.emplace_back(s, lid_local);

                if (sel_set.count(make_sl_key(s, lid_local)))
                    ++hits;
            }
            cr_logger.write_row_full_pairs(qi, hits, (int)selected_exact.size(), selected_exact,
                                           gt_sl);
        }
    }
    std::fclose(qf);

    std::fflush(stdout);

    for (auto &sc : ctxs) {
        delete sc.qe;
        delete sc.idx;
    }
    for (auto &r : lof_local) {
        r.close();
    }

    if (do_log_csv)
        cr_logger.close();
    // if (lof_ok)     lof_reader.close();

    return true; // Sharded path handled the request.
}
