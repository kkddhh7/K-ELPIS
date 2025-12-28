// Cluster recall logging implementation.
#include "cluster_recall.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static bool resize_file(int fd, size_t bytes) { return ftruncate(fd, bytes) == 0; }

static bool ensure_parent_dir(const std::string &path) {
    size_t pos = path.find_last_of('/');
    if (pos == std::string::npos)
        return true;
    std::string dir = path.substr(0, pos);
    if (dir.empty())
        return true;

    std::string cur;
    for (char ch : dir) {
        cur.push_back(ch);
        if (ch == '/') {
            if (!cur.empty()) {
                if (::mkdir(cur.c_str(), 0777) != 0 && errno != EEXIST)
                    return false;
            }
        }
    }
    if (::mkdir(dir.c_str(), 0777) != 0 && errno != EEXIST)
        return false;
    return true;
}

bool LeafOfPointWriter::open(const std::string &file, int64_t N_) {
    path = file;
    N = N_;

    if (!ensure_parent_dir(path)) {
        std::fprintf(stderr, "[ClusterRecall] mkdir -p fail: %s (errno=%d: %s)\n", path.c_str(),
                     errno, std::strerror(errno));
        return false;
    }

    fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) {
        std::fprintf(stderr, "[ClusterRecall] open fail: %s (errno=%d: %s)\n", path.c_str(), errno,
                     std::strerror(errno));
        return false;
    }

    size_t bytes = sizeof(uint32_t) * (size_t)N;
    if (!resize_file(fd, bytes)) {
        std::fprintf(stderr, "[ClusterRecall] ftruncate fail: %s, bytes=%zu (errno=%d: %s)\n",
                     path.c_str(), bytes, errno, std::strerror(errno));
        return false;
    }

    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        std::fprintf(stderr, "[ClusterRecall] mmap fail: %s, bytes=%zu (errno=%d: %s)\n",
                     path.c_str(), bytes, errno, std::strerror(errno));
        return false;
    }
    data = (uint32_t *)p;
    std::memset(data, 0xFF, bytes);
    return true;
}
void LeafOfPointWriter::assign(uint32_t point_id, uint32_t leaf_id) { data[point_id] = leaf_id; }
void LeafOfPointWriter::close() {
    if (data) {
        size_t bytes = sizeof(uint32_t) * (size_t)N;
        msync((void *)data, bytes, MS_SYNC);
        munmap((void *)data, bytes);
        data = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool LeafOfPointReader::open(const std::string &file, int64_t N_) {
    path = file;
    N = N_;
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;
    size_t bytes = sizeof(uint32_t) * (size_t)N;
    void *p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED)
        return false;
    data = (const uint32_t *)p;
    return true;
}
void LeafOfPointReader::close() {
    if (data) {
        size_t bytes = sizeof(uint32_t) * (size_t)N;
        munmap((void *)data, bytes);
        data = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

static void fprint_u32_list(FILE *fp, const std::vector<uint32_t> &v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (i)
            std::fputc('|', fp);
        std::fprintf(fp, "%u", v[i]);
    }
}
static void fprint_pair_list(FILE *fp, const std::vector<std::pair<uint32_t, uint32_t>> &v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (i)
            std::fputc('|', fp);
        std::fprintf(fp, "%u:%u", v[i].first, v[i].second); // "shard:local_leaf"
    }
}

bool ClusterRecallLogger::open(const std::string &path) {
    fp = std::fopen(path.c_str(), "w");
    if (!fp)
        return false;
    std::fprintf(fp, "qid,cluster_hits@10,num_selected_leaves,selected_leaves,gt_leaves@10\n");
    return true;
}

void ClusterRecallLogger::write_row(uint32_t qid, int hit, int num_selected_leaves) {
    if (!fp)
        return;
    // Keep CSV shape but leave detail columns empty.
    std::fprintf(fp, "%u,%d,%d,,\n", qid, hit, num_selected_leaves);
}

void ClusterRecallLogger::write_row_full(uint32_t qid, int hit, int num_selected_leaves,
                                         const std::vector<uint32_t> &selected_leaves,
                                         const std::vector<uint32_t> &gt_leaves) {
    if (!fp)
        return;
    std::fprintf(fp, "%u,%d,%d,", qid, hit, num_selected_leaves);
    fprint_u32_list(fp, selected_leaves);
    std::fputc(',', fp);
    fprint_u32_list(fp, gt_leaves);
    std::fputc('\n', fp);
}

void ClusterRecallLogger::write_row_full_pairs(
    uint32_t qid, int hit, int num_selected_leaves,
    const std::vector<std::pair<uint32_t, uint32_t>> &selected_sl,
    const std::vector<std::pair<uint32_t, uint32_t>> &gt_sl) {
    if (!fp)
        return;
    std::fprintf(fp, "%u,%d,%d,", qid, hit, num_selected_leaves);
    fprint_pair_list(fp, selected_sl); // e.g. 0:12|0:3|1:7 ...
    std::fputc(',', fp);
    fprint_pair_list(fp, gt_sl); // e.g. 0:3|2:11|...
    std::fputc('\n', fp);
}

void ClusterRecallLogger::close() {
    if (fp) {
        std::fclose(fp);
        fp = nullptr;
    }
}
