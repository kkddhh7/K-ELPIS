// Shard construction utilities and metadata helpers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ShardBuildDesc {
    std::string data_path; // <dataset>.cX.bin
    std::string gid_path;  // <dataset>.cX.gid.bin (local->global)
    std::size_t count = 0; // records in this shard
};

// 1) Generate shard files (<dataset>.cX.bin / .gid.bin) via K-means.
bool make_shards_kmeans(const char *dataset_path, int D, std::size_t N_limit, int K,
                        int max_iter, std::uint64_t seed, std::vector<ShardBuildDesc> &out);

// 2) Save centroids (K*D floats).
bool save_shard_centroids_f32(const char *path, const float *C, int K, int D);

// 3) Write shards.meta (indexes_root/shards.meta).
//    Also create cX/ directories and idmap.u32.
bool prepare_shard_layout(const char *dataset_path, const std::vector<ShardBuildDesc> &shards,
                          const char *indexes_root);

// 4) (Optional) Compute and return centroid vectors.
std::vector<float> compute_shard_centroids_kmeans(const char *dataset_path, int D,
                                                  std::size_t N_limit, int K, int max_iter,
                                                  std::uint64_t seed);
