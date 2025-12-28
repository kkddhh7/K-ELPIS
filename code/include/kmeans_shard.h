// kmeans_shard.h
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ShardDesc {
    std::string data_path;  // <dataset>.cX.bin
    std::string gid_path;   // <dataset>.cX.gid.bin (local->global)
    std::size_t count = 0;  // records in this shard
};

// 1) K-means으로 샤딩 파일(<dataset>.cX.bin / .gid.bin) 생성
bool kmeans_shard(const char* dataset_path,
                  int D,
                  std::size_t N_limit,
                  int K,
                  int max_iter,
                  std::uint64_t seed,
                  std::vector<ShardDesc>& out);

// 2) 센트로이드 저장 (K*D floats)
bool save_centroids_f32(const char* path,
                        const float* C, int K, int D);

// 3) shards.meta 작성 (indexes_root/shards.meta)
//    그리고 cX/ 디렉토리 생성 + idmap.u32 준비까지 한 번에 처리
bool prepare_sharded_layout(const char* dataset_path,
                            const std::vector<ShardDesc>& shards,
                            const char* indexes_root);

// 4) (선택) centroid 벡터를 만들어서 반환
std::vector<float> compute_kmeans_centroids(const char* dataset_path,
                                            int D, std::size_t N_limit,
                                            int K, int max_iter,
                                            std::uint64_t seed);