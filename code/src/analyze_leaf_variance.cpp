// analyze_leaf_variance.cpp
// Estimate per-leaf variance metrics from HNSW vectors and leaf_of_point.
// TODO: Not built by default; consider gating behind KELPIS_EXPERIMENTAL.
//
// Usage:
//   ./analyze_leaf_variance <index_dir> <out_csv>
//
// Example:
//   ./analyze_leaf_variance \
//       /home/u-kdh/ELPIS_kmeans/deep1M_indexes/lp5/c1 \
//       /home/u-kdh/ELPIS_kmeans/leaf_rel/lp5/deep1M_lp5_variance.csv
//
// index_dir example: ~/ELPIS_kmeans/deep1M_indexes/lp5/c1
//   - root.idx
//   - leaf_of_point.mmap
//   - *.gl (per-leaf HNSW graph)
//
// Output CSV columns:
//   leaf_uid,segments,leaf_size,var_sum,var_mean,var_max
//
//  * leaf_uid     : Node::id (global leaf id)
//  * segments     : node->num_node_points (segment count)
//  * leaf_size    : number of points in the leaf
//  * var_sum      : sum_j Var[x_j] (j=0..D-1, trace(cov))
//  * var_mean     : var_sum / D
//  * var_max      : max_j Var[x_j]

#include "Index.h"
#include "Node.h"
#include "hnswlib/hnswlib.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace std;

static void usage(const char *prog) { cerr << "Usage: " << prog << " <index_dir> <out_csv>\n"; }

// Load global_id -> leaf_id mapping from leaf_of_point.mmap.
static bool load_leaf_of_point(const std::string &path, std::vector<uint32_t> &out_leaf_of_point) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        cerr << "[ERR] cannot open leaf_of_point.mmap: " << path << "\n";
        return false;
    }
    fin.seekg(0, std::ios::end);
    std::streamoff sz = fin.tellg();
    fin.seekg(0, std::ios::beg);

    if (sz <= 0 || (sz % sizeof(uint32_t)) != 0) {
        cerr << "[ERR] invalid size for leaf_of_point.mmap: " << sz << " bytes\n";
        return false;
    }
    size_t N = static_cast<size_t>(sz / sizeof(uint32_t));
    out_leaf_of_point.resize(N);

    fin.read(reinterpret_cast<char *>(out_leaf_of_point.data()), sz);
    if (!fin) {
        cerr << "[ERR] failed to read leaf_of_point.mmap\n";
        return false;
    }

    cerr << "[INFO] loaded leaf_of_point.mmap: N=" << N << " points\n";
    return true;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        usage(argv[0]);
        return 1;
    }

    std::string index_dir = argv[1];
    std::string out_csv = argv[2];

    // Ensure trailing slash on index_dir.
    if (!index_dir.empty() && index_dir.back() != '/')
        index_dir.push_back('/');

    // leaf_of_point.mmap path.
    std::string leaf_of_point_path = index_dir + "leaf_of_point.mmap";

    // 1) Load leaf_of_point.mmap.
    std::vector<uint32_t> leaf_of_point;
    if (!load_leaf_of_point(leaf_of_point_path, leaf_of_point)) {
        return 1;
    }
    const size_t N = leaf_of_point.size();

    // 2) Load index.
    //    Use mode=2 as in existing queries (in_memory=1).
    char index_dir_cstr[4096];
    std::snprintf(index_dir_cstr, sizeof(index_dir_cstr), "%s", index_dir.c_str());

    cerr << "[INFO] loading Index from: " << index_dir_cstr << "\n";
    Index *index = nullptr;
    try {
        index = Index::Read(index_dir_cstr, /*mode=*/2);
    } catch (...) {
        cerr << "[ERR] Index::Read threw exception\n";
        return 1;
    }
    if (!index) {
        cerr << "[ERR] Index::Read returned null\n";
        return 1;
    }

    const unsigned int D = index->index_setting->timeseries_size;
    cerr << "[INFO] timeseries dimension D = " << D << "\n";

    // 3) Fetch leaf list.
    Node **leaves = index->getLeaves();
    const size_t num_leaves = static_cast<size_t>(Node::num_leaf_node);
    cerr << "[INFO] num_leaves = " << num_leaves << "\n";

    // 4) Open output file.
    std::ofstream fout(out_csv);
    if (!fout) {
        cerr << "[ERR] cannot open output csv: " << out_csv << "\n";
        delete index;
        return 1;
    }

    // CSV header.
    fout << "leaf_uid,segments,leaf_size,var_sum,var_mean,var_max\n";

    using hnswlib::HierarchicalNSW;
    using hnswlib::labeltype;

    // 5) Iterate over leaves.
    for (size_t li = 0; li < num_leaves; ++li) {
        Node *leaf = leaves[li];
        if (!leaf || !leaf->is_leaf)
            continue;

        const uint32_t leaf_uid = static_cast<uint32_t>(leaf->id);
        const int segments = static_cast<int>(leaf->num_node_points);

        // Collect global ids belonging to this leaf (leaf_of_point == leaf_uid).
        std::vector<uint32_t> gids;
        gids.reserve(leaf->node_size);

        for (uint32_t gid = 0; gid < static_cast<uint32_t>(N); ++gid) {
            if (leaf_of_point[gid] == leaf_uid) {
                gids.push_back(gid);
            }
        }

        const size_t leaf_size = gids.size();
        if (leaf_size == 0) {
            // Empty leaf: write zeros.
            fout << leaf_uid << "," << segments << "," << 0 << ",0,0,0\n";
            continue;
        }

        // Load HNSW graph if needed.
        leaf->loadGraph(index);
        if (!leaf->leafgraph) {
            cerr << "[WARN] leaf " << leaf_uid << " has no leafgraph; skip.\n";
            fout << leaf_uid << "," << segments << "," << leaf_size << ",0,0,0\n";
            continue;
        }

        auto *hnsw = reinterpret_cast<HierarchicalNSW<ts_type> *>(leaf->leafgraph);

        // Estimate variance with a single pass over sum and sum_sq.
        std::vector<long double> sum(D, 0.0L);
        std::vector<long double> sum_sq(D, 0.0L);

        size_t count_ok = 0;

        for (uint32_t gid : gids) {
            // Copy vector from HNSW (std::vector).
            std::vector<ts_type> v;
            try {
                v = hnsw->template getDataByLabel<ts_type>(static_cast<labeltype>(gid));
            } catch (...) {
                // Skip if label is missing.
                continue;
            }
            if (v.empty())
                continue;
            if (v.size() != D) {
                // Skip if dimension mismatch (guard against anomalies).
                continue;
            }

            for (unsigned int d = 0; d < D; ++d) {
                long double x = static_cast<long double>(v[d]);
                sum[d] += x;
                sum_sq[d] += x * x;
            }
            ++count_ok;
        }

        if (count_ok == 0) {
            cerr << "[WARN] leaf " << leaf_uid << " has gids but no vectors found in HNSW, skip.\n";
            fout << leaf_uid << "," << segments << "," << leaf_size << ",0,0,0\n";
            continue;
        }

        // Variance: Var[x_j] = E[x^2] - (E[x])^2.
        long double var_sum = 0.0L;
        long double var_max = 0.0L;

        for (unsigned int d = 0; d < D; ++d) {
            long double m = sum[d] / static_cast<long double>(count_ok);
            long double m2 = sum_sq[d] / static_cast<long double>(count_ok);
            long double var = m2 - m * m;
            if (var < 0.0L)
                var = 0.0L; // Avoid negative due to numeric error.
            var_sum += var;
            if (var > var_max)
                var_max = var;
        }

        long double var_mean = var_sum / static_cast<long double>(D);

        fout << leaf_uid << "," << segments << "," << count_ok << ","
             << static_cast<double>(var_sum) << "," << static_cast<double>(var_mean) << ","
             << static_cast<double>(var_max) << "\n";
    }

    fout.close();
    delete index;

    cerr << "[DONE] variance stats written to: " << out_csv << "\n";
    return 0;
}
