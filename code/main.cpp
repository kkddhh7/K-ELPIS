// K-ELPIS CLI entry point.
// Supports build, query, and sharded workflows with optional recall logging.
#include "Index.h"
#include "QueryEngine.h"
#include "cluster_recall.h"
#include "QueryEngine_shard.h"
#include "make_shard.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <getopt.h>
#include <iostream>
#include <random>
#include <stdlib.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace std;

static bool write_idmap_u32_file(const std::string &index_dir, uint32_t N) {
    std::string dir = index_dir;
    if (!dir.empty() && dir.back() != '/')
        dir.push_back('/');
    std::string path = dir + "idmap.u32";

    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "[WARN] fopen(%s) failed: %s\n", path.c_str(), std::strerror(errno));
        return false;
    }

    const size_t CHUNK = 1u << 20; // Stream in 1M chunks.
    std::vector<uint32_t> buf(std::min<size_t>(CHUNK, N));
    uint64_t written = 0;

    while (written < N) {
        size_t cnt = std::min<size_t>(buf.size(), N - written);
        for (size_t i = 0; i < cnt; ++i)
            buf[i] = static_cast<uint32_t>(written + i); // 0-base
        size_t nw = std::fwrite(buf.data(), sizeof(uint32_t), cnt, fp);
        if (nw != cnt) {
            std::fprintf(stderr, "[WARN] fwrite idmap.u32 failed at %zu: %s\n", (size_t)written,
                         std::strerror(errno));
            std::fclose(fp);
            return false;
        }
        written += cnt;
    }
    std::fclose(fp);
    std::fprintf(stderr, "[INFO] wrote %s (N=%u, 0-base)\n", path.c_str(), N);
    return true;
}

static bool is_dir_empty_(const std::string &dir) {
    DIR *dp = opendir(dir.c_str());
    if (!dp)
        return false;
    struct dirent *ent;
    int count = 0;
    while ((ent = readdir(dp)) != nullptr) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0)
            continue;
        count++;
        if (count > 0)
            break;
    }
    closedir(dp);
    return count == 0;
}

static std::string dirname_simple_(const std::string &p) {
    auto pos = p.find_last_of('/');
    if (pos == std::string::npos)
        return ".";
    if (pos == 0)
        return "/";
    return p.substr(0, pos);
}

int main(int argc, char **argv) {
    static char *dataset = "nodataset";
    static char *queries = "noquery";
    static char *index_path = "index/";
    static unsigned int dataset_size = 1000;
    static unsigned int queries_size = 5;
    static unsigned int time_series_size = 256;
    static unsigned int init_segments = 1;
    static unsigned int leaf_size = 100;
    static double buffered_memory_size = 64.2;
    static int use_ascii_input = 0;
    int ef = 10;
    static int mode = 0;

    static unsigned int k = 1;
    static unsigned int nprobes = 0;
    bool parallel = 0;
    static unsigned int nworker = 0;
    ///HNSW args
    static int efConstruction = 500;
    static int M = 4;
    static bool flatt = 0;
    //
    bool cluster_recall = false;
    const char *leaf_of_point_path = nullptr;
    const char *cluster_recall_path = nullptr;
    const char *gt_bin_path = nullptr;

    int kmeans_k = 1;
    int kmeans_max_iter = -1;
    uint64_t kmeans_seed = 42;

    static unsigned int sprobes = 0;

    bool dump_all_leaves = false;
    std::string dump_dir = "dump";

    while (1) {
        static struct option long_options[] = {{"ascii-input", required_argument, 0, 'a'},
                                               {"buffer-size", required_argument, 0, 'b'},
                                               {"epsilon", required_argument, 0, 'c'},
                                               {"kb", required_argument, 0, 'mh'},
                                               {"flatt", required_argument, 0, 'ft'},
                                               {"Lb", required_argument, 0, 'efc'},
                                               {"L", required_argument, 0, 'ef'},
                                               {"dataset", required_argument, 0, 'd'},
                                               {"dataset-hists", required_argument, 0, 'n'},
                                               {"delta", required_argument, 0, 'e'},
                                               {"queries-size", required_argument, 0, 'f'},
                                               {"track-bsf", required_argument, 0, 'g'},
                                               {"track-pruning", required_argument, 0, 'i'},
                                               {"all-mindists", required_argument, 0, 'j'},
                                               {"max-policy", required_argument, 0, 'm'},
                                               {"queries", required_argument, 0, 'q'},
                                               {"index-path", required_argument, 0, 'p'},
                                               {"dataset-size", required_argument, 0, 'z'},
                                               {"k", required_argument, 0, 'k'},
                                               {"mode", required_argument, 0, 'x'},
                                               {"in-memory", required_argument, 0, 'im'},
                                               {"minimum-distance", required_argument, 0, 's'},
                                               {"timeseries-size", required_argument, 0, 't'},
                                               {"leaf-size", required_argument, 0, 'l'},
                                               {"nprobes", required_argument, 0, 'o'},
                                               {"parallel", required_argument, 0, 'pr'},
                                               {"nworker", required_argument, 0, 'nw'},

                                               {"incremental", no_argument, 0, 'h'},
                                               {"index-path-hercules", required_argument, 0, 'pd'},
                                               {"index-path-hnsw", required_argument, 0, 'ph'},
                                               {"help", no_argument, 0, '?'},
                                               {"cluster-recall", no_argument, 0, 1000},
                                               {"leaf-of-point", required_argument, 0, 1001},
                                               {"cluster-recall-path", required_argument, 0, 1002},
                                               {"gt-bin", required_argument, 0, 1003},
                                               {"kmeans-k", required_argument, 0, 1100},
                                               {"kmeans-max-iter", required_argument, 0, 1101},
                                               {"kmeans-seed", required_argument, 0, 1102},
                                               {"sprobes", required_argument, 0, 'sp'},
                                               {"dump-all-leaves", no_argument, 0, 1200},
                                               {"dump-dir", required_argument, 0, 1201},
                                               {0, 0, 0, 0}};

        // getopt_long stores the option index here.
        int option_index = 0;

        int c = getopt_long(argc, argv, "", long_options, &option_index);
        if (c == -1)
            break;
        switch (c) {

        case 'pr':
            parallel = atoi(optarg);
            break;
        case 'nw':
            nworker = atoi(optarg);
            break;
        case 'efc':
            efConstruction = atoi(optarg);
            if (efConstruction < 1) {
                cerr << "Please give a correct efconstruction >1" << endl;
                exit(-1);
            }
            break;
        case 'ef':
            ef = atoi(optarg);
            break;

        case 'mh':
            M = atoi(optarg);
            if (M < 1) {
                cerr << "Please give a correct M >1" << endl;
                exit(-1);
            }
            break;
        case 'ft':
            flatt = atoi(optarg);
            break;

        case 'q':
            queries = optarg;
            break;

        case 'b':
            buffered_memory_size = atof(optarg);
            break;

        case 'f':
            queries_size = atoi(optarg);
            if (queries_size < 1) {
                fprintf(stderr, "Please change the queries size to be greater than 0.\n");
                exit(-1);
            }
            break;

        case 'k':
            k = atoi(optarg);
            if (k < 1) {
                fprintf(stderr, "Please change the k to be greater than 0.\n");
                exit(-1);
            }
            break;

        case 'd':
            dataset = optarg;
            break;
        case 'p':
            index_path = optarg;
            break;

        case 'x':
            mode = atoi(optarg);
            break;
        case 'z':
            dataset_size = atoi(optarg);
            if (dataset_size < 1) {
                fprintf(stderr, "Please change the dataset size to be greater than 0.\n");
                exit(-1);
            }
            break;

        case 't':
            time_series_size = atoi(optarg);
            break;

        case 'o':
            nprobes = atoi(optarg);
            break;

        case 'l':
            leaf_size = atoi(optarg);
            if (leaf_size <= 1) {
                fprintf(stderr, "Please change the leaf size to be greater than 1.\n");
                exit(-1);
            }
            break;

        case '?':
            printf("Usage:\n\
                       \t--Queries and Datasets should be single precision\n\
                       \t--floating points. They can be binary of ascii.\n\
                       \t--However performance is faster with binary files\n\
                       \t--dataset XX \t\t\tThe path to the dataset file\n\
                       \t--queries XX \t\t\tThe path to the queries file\n\
                       \t--dataset-size XX \t\tThe number of time series to load\n\
                       \t--queries-size XX \t\tThe number of queries to run\n\
                       \t--mode: 0=index, 1=query, 2=index & query  3=calc_tlb\t\t\n\
                       \t--index-path XX \t\tThe path of the output folder\n\
                       \t--buffer-size XX \t\tThe size of the buffer memory in MB\n\
                       \t--timeseries-size XX\t\tThe size of each time series\n\
                       \t--ascii-input X \t\t0 for ascii files and 1 for binary files\n\
                       \t--leaf-size XX\t\t\tThe maximum size of each leaf\n\
                       \t--M XX\t\t\t parameter that defines the maximum number of outgoing connections in the leaves graphs.\n\
                       \t--efconstruction XX\t\t\tparameter that controls speed/accuracy trade-off during the leaf index construction.\n\
                        \t--parallel XX\t\t\tset to 1 for querying in parallel.\n\
                        \t--nworker XX\t\t\tNumber of workers for parallel querying, if not, set to number of cores-1.\n\
                       \t--help\n\n\
                       \t--**********************EXAMPLES**********************\n\n\
                       \t--*********************INDEX MODE*********************\n\n\
                       \t--bin/hercules --dataset XX --dataset-size XX             \n\n\
                       \t--          --index-path XX --timeseries-size XX --mode 0\n\n\
                       \t--*********************QUERY MODE*********************\n\n\
                       \t--bin/hercules --queries XX --queries-size XX             \n\n\
                       \t--           --index-path XX --mode 1                 \n\n\
                       \t--*****************INDEX AND QUERY MODE***************\n\n\
                       \t--bin/hercules --dataset XX --dataset-size XX             \n\n\
                       \t--          --timeseries-size XX --index-path XX      \n\n\
                       \t--           --queries XX --queries-size XX --mode 2  \n\n\
                       \t--****************************************************\n\n");

            return 0;
            break;
        case 'a':
            use_ascii_input = atoi(optarg);
            break;
        case 1000:
            cluster_recall = true;
            break;
        case 1001:
            leaf_of_point_path = optarg;
            break;
        case 1002:
            cluster_recall_path = optarg;
            break;
        case 1003:
            gt_bin_path = optarg;
            break;
        case 1100:
            kmeans_k = atoi(optarg);
            break;
        case 1101:
            kmeans_max_iter = atoi(optarg);
            break;
        case 1102:
            kmeans_seed = strtoull(optarg, nullptr, 10);
            break;
        case 1200:
            dump_all_leaves = true;
            break;
        case 1201:
            dump_dir = optarg;
            break;

        case 'sp':
            sprobes = (unsigned int)atoi(optarg);
            break;

        default:
            exit(-1);
            break;
        }
    }

    // Build index (mode == 0).
    if (mode == 0) {
        using clk = std::chrono::steady_clock;
        auto t_build_all_begin = clk::now();
        double sec_make_shards = 0.0;
        double sec_build_shard_indexes = 0.0;

        auto report_build_time = [&]() {
            auto t_build_all_end = clk::now();
            double sec_build_all =
                std::chrono::duration<double>(t_build_all_end - t_build_all_begin).count();
            std::fprintf(stderr,
                         "[BUILD_TIME] total=%.3f sec | kmeans_shard=%.3f sec | "
                         "build_shard_indexes=%.3f sec\n",
                         sec_build_all, sec_make_shards, sec_build_shard_indexes);
        };

        if (kmeans_k <= 1) {
            Index *index =
                Index::initIndex(index_path, time_series_size, buffered_memory_size * 1024,
                                 init_segments, leaf_size, efConstruction, M);

            // Resolve leaf_of_point.mmap path and force cluster_recall on.
            std::string auto_leaf_path;
            const char *leaf_path_c = leaf_of_point_path;
            if (!leaf_path_c) {
                auto_leaf_path = std::string(index_path) +
                                 (std::string(index_path).back() == '/' ? "" : "/") +
                                 "leaf_of_point.mmap";
                leaf_path_c = auto_leaf_path.c_str();
            }
            index->index_setting->cluster_recall = true; // Always record even for non-sharded.
            index->index_setting->leaf_of_point_path = ::strdup(leaf_path_c); // Ensure lifetime.
            index->index_setting->corpus_size_N = dataset_size;               // 0-based N.

            // Build index; LeafOfPointWriter records to leaf_of_point.mmap.
            index->buildIndexFromBinaryData(dataset, dataset_size);
            index->write();

            // Write idmap.u32 (0..N-1).
            if (!write_idmap_u32_file(index_path, dataset_size)) {
                std::fprintf(stderr, "[WARN] failed to write idmap.u32 under %s\n", index_path);
            }
        } else {
            std::vector<ShardBuildDesc> shards;
            auto t_make_shards_begin = clk::now();
            bool ok_make_shards =
                make_shards_kmeans(dataset, (int)time_series_size, (size_t)dataset_size, kmeans_k,
                                   kmeans_max_iter, kmeans_seed, shards);
            auto t_make_shards_end = clk::now();
            sec_make_shards =
                std::chrono::duration<double>(t_make_shards_end - t_make_shards_begin).count();

            if (!ok_make_shards) {
                std::fprintf(stderr, "[ERR] kmeans_shard failed\n");
                report_build_time();
                return 1;
            }

            auto t_shard_build_begin = clk::now();
            for (int c = 0; c < kmeans_k; c++) {
                Node::ResetStatics(); // Reset static counters (num_leaf_node, etc.).

                std::string base = std::string(index_path);
                if (!base.empty() && base.back() != '/')
                    base.push_back('/');

                std::string sub = base + "s" + std::to_string(c) + "/";

                char *sub_c = ::strdup(sub.c_str());

                Index *idx = Index::initIndex(sub_c, time_series_size, buffered_memory_size * 1024,
                                              init_segments, leaf_size, efConstruction, M);

                if (cluster_recall) {
                    std::string leafmap = sub + "leaf_of_point.mmap";
                    idx->index_setting->cluster_recall = true;
                    idx->index_setting->leaf_of_point_path = ::strdup(leafmap.c_str());
                    idx->index_setting->corpus_size_N = (uint32_t)shards[c].count;
                }

                char *data_c = ::strdup(shards[c].data_path.c_str());
                idx->buildIndexFromBinaryData(data_c, (file_position_type)shards[c].count);

                idx->write();
                delete idx;
            }
            auto t_shard_build_end = clk::now();
            sec_build_shard_indexes =
                std::chrono::duration<double>(t_shard_build_end - t_shard_build_begin).count();

            // Prepare shard directories, metadata, and idmaps.
            if (!prepare_shard_layout(dataset, shards, index_path)) {
                std::fprintf(stderr, "[ERR] prepare_sharded_layout failed\n");
                report_build_time();
                return 1;
            }
            // Save centroids for routing.
            auto C = compute_shard_centroids_kmeans(
                dataset, (int)time_series_size, (size_t)dataset_size, kmeans_k, kmeans_max_iter,
                kmeans_seed);
            if (C.empty()) {
                std::fprintf(stderr, "[ERR] centroids empty\n");
                report_build_time();
                return 1;
            }
            std::string cen_path = std::string(index_path) + "/kmeans_centroids.bin";
            if (!save_shard_centroids_f32(cen_path.c_str(), C.data(), kmeans_k,
                                          (int)time_series_size)) {
                std::fprintf(stderr, "[ERR] save_centroids_f32 failed\n");
                report_build_time();
                return 1;
            }
            {
                // Remove shard data files.
                for (const auto &sh : shards) {
                    if (!sh.data_path.empty()) {
                        if (std::remove(sh.data_path.c_str()) == 0) {
                            std::fprintf(stderr, "[CLEANUP] removed %s\n", sh.data_path.c_str());
                        } else {
                            std::fprintf(stderr, "[CLEANUP][WARN] failed to remove %s (%s)\n",
                                         sh.data_path.c_str(), std::strerror(errno));
                        }
                    }
                    if (!sh.gid_path.empty()) {
                        if (std::remove(sh.gid_path.c_str()) == 0) {
                            std::fprintf(stderr, "[CLEANUP] removed %s\n", sh.gid_path.c_str());
                        } else {
                            std::fprintf(stderr, "[CLEANUP][WARN] failed to remove %s (%s)\n",
                                         sh.gid_path.c_str(), std::strerror(errno));
                        }
                    }
                }

                // Remove shard directory if it becomes empty (all shards share one folder).
                if (!shards.empty() && !shards[0].data_path.empty()) {
                    std::string shard_dir = dirname_simple_(shards[0].data_path);
                    if (is_dir_empty_(shard_dir)) {
                        if (::rmdir(shard_dir.c_str()) == 0) {
                            std::fprintf(stderr, "[CLEANUP] removed empty dir %s\n",
                                         shard_dir.c_str());
                        } else {
                            std::fprintf(stderr, "[CLEANUP][WARN] failed to remove dir %s (%s)\n",
                                         shard_dir.c_str(), std::strerror(errno));
                        }
                    }
                }
            }
        }

        report_build_time();
    } else if (mode == 1) {
        if (dump_all_leaves) {
            std::string root = index_path;
            if (!root.empty() && root.back() != '/')
                root.push_back('/');
            struct stat st{};
            if (::stat((root + "shards.meta").c_str(), &st) == 0) {
                std::fprintf(stderr,
                             "[ERR] dump_all_leaves is not supported for sharded layout yet.\n");
                return 1;
            }
        }

        // If sharded layout exists, QueryEngine_shard.cpp handles it.
        if (!dump_all_leaves) {
            bool ok =
                try_run_queryengine_sharded_query(index_path, queries, queries_size,
                                                  (int)time_series_size, k, (unsigned int)ef,
                                                  nprobes, sprobes, gt_bin_path,
                                                  /*enable_cluster_recall=*/(cluster_recall),
                                                  /*global_leaf_of_point_path=*/nullptr,
                                                  /*cluster_recall_csv_path=*/cluster_recall_path);
            if (ok)
                return 0;
        }

        std::vector<uint32_t> gt;
        int gt_k = 10, gt_rows = 0;
        if (gt_bin_path) {
            struct stat st{};
            if (stat(gt_bin_path, &st) != 0) {
                fprintf(stderr, "Cannot stat gt-bin: %s\n", gt_bin_path);
                exit(1);
            }
            size_t total_bytes = (size_t)st.st_size;
            if (total_bytes % sizeof(uint32_t) != 0) {
                fprintf(stderr, "gt-bin is not a multiple of 4 bytes\n");
                exit(1);
            }
            size_t total_u32 = total_bytes / sizeof(uint32_t);
            if (total_u32 % gt_k != 0) {
                fprintf(stderr, "gt-bin size is not divisible by gt_k=%d\n", gt_k);
                exit(1);
            }
            gt_rows = (int)(total_u32 / gt_k);
            gt.resize(total_u32);

            FILE *fg = fopen(gt_bin_path, "rb");
            if (!fg) {
                fprintf(stderr, "Cannot open gt-bin: %s\n", gt_bin_path);
                exit(1);
            }
            size_t got = fread(gt.data(), sizeof(uint32_t), gt.size(), fg);
            fclose(fg);
            if (got != gt.size()) {
                fprintf(stderr, "gt read size mismatch (got=%zu, want=%zu)\n", got, gt.size());
                exit(1);
            }
        }

        Index *index = Index::Read(index_path, mode);

        if (cluster_recall && leaf_of_point_path) {
            index->index_setting->cluster_recall = true;
            index->index_setting->leaf_of_point_path = leaf_of_point_path;
            index->index_setting->cluster_recall_path = cluster_recall_path; // CSV (optional).
            index->index_setting->corpus_size_N = dataset_size;              // Match build N.
        }
        QueryEngine *queryengine =
            new QueryEngine(queries, index, ef, nprobes, parallel, nworker, flatt, k);
        QueryEngine::DumpConfig dcfg{};

        if (dump_all_leaves) {
            std::string dir = dump_dir;
            if (!dir.empty() && dir.back() != '/')
                dir.push_back('/');
            struct stat st{};
            if (stat(dir.c_str(), &st) != 0) {
                // Create with 0755; ok if it already exists.
                if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
                    std::fprintf(stderr, "[ERR] cannot create dump dir: %s (%s)\n", dir.c_str(),
                                 std::strerror(errno));
                    delete queryengine;
                    delete index;
                    return 1;
                }
            }
        }

        dcfg.dump_all_leaves = dump_all_leaves;
        dcfg.dump_dir = dump_dir;
        queryengine->setDumpConfig(dcfg);

        if (!gt.empty())
            queryengine->setGroundTruth(gt.data(), gt_k, gt_rows);
        queryengine->queryBinaryFile(queries_size, k, mode);

        delete queryengine;
        delete index;
    }

    return 0;
}
