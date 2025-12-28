// cluster_recall.h
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <cstdio>

struct LeafOfPointWriter {
    int64_t N;
    int fd = -1;
    uint32_t* data = nullptr;   // mmap
    std::string path;

    bool open(const std::string& file, int64_t N_);
    void assign(uint32_t point_id, uint32_t leaf_id);
    void close();
};

struct LeafOfPointReader {
    int64_t N;
    int fd = -1;
    const uint32_t* data = nullptr; // mmap (read-only)
    std::string path;

    bool open(const std::string& file, int64_t N_);
    inline uint32_t leaf_of(uint32_t pid) const { return data[pid]; }
    void close();
};


struct ClusterRecallLogger {
    FILE* fp = nullptr;
    bool open(const std::string& path);
    // 기존: 집계만
    void write_row(uint32_t qid, int hit, int num_selected_leaves);
    // 추가: 단일-인덱스(글로벌 리프ID)용 상세 컬럼
    void write_row_full(uint32_t qid, int hit, int num_selected_leaves,
                        const std::vector<uint32_t>& selected_leaves,
                        const std::vector<uint32_t>& gt_leaves);
    // 추가: 샤딩(s, local_leaf) 페어로 기록
    void write_row_full_pairs(uint32_t qid, int hit, int num_selected_leaves,
                              const std::vector<std::pair<uint32_t,uint32_t>>& selected_sl,
                              const std::vector<std::pair<uint32_t,uint32_t>>& gt_sl);
    void close();
};