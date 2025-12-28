// Shard construction implementation for dataset partitioning.
#include "make_shard.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <vector>

using std::size_t;

// ---------- Local helpers ----------
static bool ensure_dir_(const std::string &path) {
    if (path.empty())
        return false;
    if (::mkdir(path.c_str(), 0777) == 0)
        return true;
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}
static size_t file_num_records_(const char *bin, int D) {
    struct stat st{};
    if (::stat(bin, &st) != 0)
        return 0;
    size_t bytes = (size_t)st.st_size;
    if (bytes % (sizeof(float) * (size_t)D) != 0)
        return 0;
    return bytes / (sizeof(float) * (size_t)D);
}
static bool file_copy_(const char *src, const char *dst) {
    FILE *fsrc = std::fopen(src, "rb");
    if (!fsrc)
        return false;
    FILE *fdst = std::fopen(dst, "wb");
    if (!fdst) {
        std::fclose(fsrc);
        return false;
    }
    char buf[1 << 20];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), fsrc)) > 0) {
        if (std::fwrite(buf, 1, n, fdst) != n) {
            std::fclose(fsrc);
            std::fclose(fdst);
            return false;
        }
    }
    std::fclose(fsrc);
    std::fclose(fdst);
    return true;
}
static std::string dirname_(const std::string &p) {
    auto pos = p.find_last_of('/');
    if (pos == std::string::npos)
        return std::string(".");
    if (pos == 0)
        return std::string("/");
    return p.substr(0, pos);
}
static std::string stem_(const std::string &p) {
    auto slash = p.find_last_of('/');
    size_t start = (slash == std::string::npos) ? 0 : (slash + 1);
    auto dot = p.find_last_of('.');
    if (dot == std::string::npos || dot < start) {
        return p.substr(start); // No extension.
    }
    return p.substr(start, dot - start);
}

// ---- Simple KMeans (Lloyd + kmeans++) ----
struct KMeans {
    int k, D, max_iter;
    uint64_t seed;
    float tol;                    // Convergence tolerance.
    std::vector<float> centroids; // k*D

    KMeans(int kk, int DD, int it, uint64_t s, float t = 1e-6f)
        : k(kk), D(DD), max_iter(it), seed(s), tol(t) {}

    inline float l2(const float *a, const float *b) const {
        float s = 0;
        for (int d = 0; d < D; ++d) {
            float t = a[d] - b[d];
            s += t * t;
        }
        return s;
    }

    void fit(const float *data, size_t N) {
        centroids.assign((size_t)k * D, 0.f);
        std::mt19937_64 rng(seed);
        std::vector<size_t> init_idx;
        init_idx.reserve(k);
        std::uniform_int_distribution<size_t> uni(0, N - 1);
        init_idx.push_back(uni(rng));
        std::vector<float> dist2(N, std::numeric_limits<float>::max());

        auto copy_row = [&](float *dst, const float *src) {
            std::memcpy(dst, src, sizeof(float) * D);
        };

        // kmeans++ init
        for (int c = 1; c < k; c++) {
            const float *lastc = &centroids[(c - 1) * D];
            if (c == 1)
                copy_row(&centroids[0], &data[init_idx[0] * D]);
            for (size_t i = 0; i < N; i++) {
                float d = l2(&data[i * D], lastc);
                dist2[i] = std::min(dist2[i], d);
            }
            double sumw = 0;
            for (size_t i = 0; i < N; i++)
                sumw += (double)dist2[i];
            if (sumw <= 0)
                init_idx.push_back(uni(rng));
            else {
                std::uniform_real_distribution<double> ur(0.0, sumw);
                double r = ur(rng), acc = 0;
                size_t pick = 0;
                for (size_t i = 0; i < N; i++) {
                    acc += (double)dist2[i];
                    if (acc >= r) {
                        pick = i;
                        break;
                    }
                }
                init_idx.push_back(pick);
            }
            copy_row(&centroids[c * D], &data[init_idx.back() * D]);
        }
        if (k == 1)
            copy_row(&centroids[0], &data[init_idx[0] * D]);

        // Lloyd iterations with convergence check.
        std::vector<int> counts(k, 0);
        std::vector<float> acc((size_t)k * D, 0.f);

        // If max_iter <= 0, use a safe cap (e.g., 1000).
        int maxit = (max_iter > 0 ? max_iter : 1000);

        for (int it = 0; it < maxit; ++it) {
            std::fill(acc.begin(), acc.end(), 0.f);
            std::fill(counts.begin(), counts.end(), 0);

            // 1) Assign and accumulate.
            for (size_t i = 0; i < N; i++) {
                const float *x = &data[i * D];
                int best = -1;
                float bd = std::numeric_limits<float>::max();
                for (int c = 0; c < k; c++) {
                    float d = l2(x, &centroids[c * D]);
                    if (d < bd) {
                        bd = d;
                        best = c;
                    }
                }
                counts[best]++;
                float *a = &acc[(size_t)best * D];
                for (int d = 0; d < D; ++d)
                    a[d] += x[d];
            }

            // 2) Recompute centroids and measure change.
            float max_change = 0.f;
            for (int c = 0; c < k; c++) {
                float *cc = &centroids[(size_t)c * D];
                if (counts[c] == 0)
                    continue; // Empty cluster: keep.
                float inv = 1.f / (float)counts[c];
                for (int d = 0; d < D; ++d) {
                    float newv = acc[(size_t)c * D + d] * inv;
                    float diff = std::fabs(newv - cc[d]);
                    if (diff > max_change)
                        max_change = diff;
                    cc[d] = newv;
                }
            }

            // 3) Convergence condition.
            if (max_change <= tol)
                break;
        }
    }

    void assign(const float *data, size_t N, int *assignments) const {
        for (size_t i = 0; i < N; i++) {
            const float *x = &data[i * D];
            int best = -1;
            float bd = std::numeric_limits<float>::max();
            for (int c = 0; c < k; c++) {
                float d = l2(x, &centroids[c * D]);
                if (d < bd) {
                    bd = d;
                    best = c;
                }
            }
            assignments[i] = best;
        }
    }
};

// ---------- Public API ----------
std::vector<float> compute_shard_centroids_kmeans(const char *dataset_path, int D, size_t N_limit,
                                                  int K, int max_iter, std::uint64_t seed) {
    size_t Nfile = file_num_records_(dataset_path, D);
    if (Nfile == 0)
        return {};
    size_t N = std::min(Nfile, N_limit);
    std::vector<float> X(N * (size_t)D);
    FILE *f = std::fopen(dataset_path, "rb");
    if (!f)
        return {};
    size_t got = std::fread(X.data(), sizeof(float), N * (size_t)D, f);
    std::fclose(f);
    if (got != N * (size_t)D)
        return {};
    KMeans km(K, D, max_iter, seed, 1e-6f);
    km.fit(X.data(), N);
    return km.centroids; // (K*D)
}

bool save_shard_centroids_f32(const char *path, const float *C, int K, int D) {
    FILE *f = std::fopen(path, "wb");
    if (!f)
        return false;
    size_t want = (size_t)K * (size_t)D;
    bool ok = (std::fwrite(C, sizeof(float), want, f) == want);
    std::fclose(f);
    return ok;
}

static bool write_shards_(const char *dataset_path, int D, const int *assignments, size_t N, int K,
                          std::vector<ShardBuildDesc> &out) {
    out.clear();
    out.resize(K);

    // 0) Output directory: <dataset_dir>/<dataset_stem>_s<K>/
    std::string dataset(dataset_path);
    std::string out_dir = dirname_(dataset) + "/" + stem_(dataset) + "_s" + std::to_string(K);
    if (!ensure_dir_(out_dir)) {
        std::fprintf(stderr, "[ERR] cannot create dir: %s\n", out_dir.c_str());
        return false;
    }

    // 1) Per-shard counts.
    std::vector<size_t> counts(K, 0);
    for (size_t i = 0; i < N; i++) {
        int a = assignments[i];
        if (a < 0 || a >= K)
            return false;
        counts[a]++;
    }

    // 2) Output paths (all under out_dir).
    std::string base_stem = stem_(dataset);
    for (int c = 0; c < K; c++) {
        out[c].data_path = out_dir + "/" + base_stem + ".s" + std::to_string(c) + ".bin";
        out[c].gid_path = out_dir + "/" + base_stem + ".s" + std::to_string(c) + ".gid.bin";
        out[c].count = counts[c];
    }

    // 3) Open output files.
    std::vector<FILE *> fdata(K, nullptr), fgid(K, nullptr);
    for (int c = 0; c < K; c++) {
        fdata[c] = std::fopen(out[c].data_path.c_str(), "wb");
        fgid[c] = std::fopen(out[c].gid_path.c_str(), "wb");
        if (!fdata[c] || !fgid[c]) {
            for (int j = 0; j <= c; j++) {
                if (fdata[j])
                    std::fclose(fdata[j]);
                if (fgid[j])
                    std::fclose(fgid[j]);
            }
            return false;
        }
    }

    // 4) Scan input and distribute.
    FILE *fin = std::fopen(dataset_path, "rb");
    if (!fin) {
        for (int c = 0; c < K; c++) {
            std::fclose(fdata[c]);
            std::fclose(fgid[c]);
        }
        return false;
    }

    std::vector<float> row(D);
    for (size_t i = 0; i < N; i++) {
        size_t got = std::fread(row.data(), sizeof(float), D, fin);
        if (got != (size_t)D) {
            std::fclose(fin);
            for (int c = 0; c < K; c++) {
                std::fclose(fdata[c]);
                std::fclose(fgid[c]);
            }
            return false;
        }
        int a = assignments[i];
        std::fwrite(row.data(), sizeof(float), D, fdata[a]);
        uint32_t gid = (uint32_t)i;
        std::fwrite(&gid, sizeof(uint32_t), 1, fgid[a]);
    }
    std::fclose(fin);
    for (int c = 0; c < K; c++) {
        std::fclose(fdata[c]);
        std::fclose(fgid[c]);
    }
    return true;
}

bool make_shards_kmeans(const char *dataset_path, int D, size_t N_limit, int K, int max_iter,
                        uint64_t seed, std::vector<ShardBuildDesc> &out) {
    size_t Nfile = file_num_records_(dataset_path, D);
    if (Nfile == 0)
        return false;
    size_t N = std::min(Nfile, N_limit);

    std::vector<float> X(N * (size_t)D);
    FILE *f = std::fopen(dataset_path, "rb");
    if (!f)
        return false;
    size_t got = std::fread(X.data(), sizeof(float), N * (size_t)D, f);
    std::fclose(f);
    if (got != N * (size_t)D)
        return false;

    KMeans km(K, D, max_iter, seed);
    km.fit(X.data(), N);

    std::vector<int> assign(N);
    km.assign(X.data(), N, assign.data());

    return write_shards_(dataset_path, D, assign.data(), N, K, out);
}

bool prepare_shard_layout(const char *dataset_path, const std::vector<ShardBuildDesc> &shards,
                          const char *indexes_root) {
    // 1) Create indexes_root/shards.meta.
    if (!ensure_dir_(indexes_root)) {
        std::fprintf(stderr, "[ERR] cannot create/verify dir: %s\n", indexes_root);
        return false;
    }
    std::string meta = std::string(indexes_root) + "/shards.meta";
    FILE *fm = std::fopen(meta.c_str(), "w");
    if (!fm) {
        std::fprintf(stderr, "[ERR] open %s fail\n", meta.c_str());
        return false;
    }

    // 2) Create sX directories and copy idmap.u32.
    for (size_t c = 0; c < shards.size(); ++c) {
        std::string cdir = std::string(indexes_root) + "/s" + std::to_string(c);
        if (!ensure_dir_(cdir)) {
            std::fprintf(stderr, "[ERR] cannot create/verify dir: %s\n", cdir.c_str());
            std::fclose(fm);
            return false;
        }
        // idmap.u32 is a copy of <dataset>.sX.gid.bin.
        std::string dst = cdir + "/idmap.u32";
        if (!file_copy_(shards[c].gid_path.c_str(), dst.c_str())) {
            std::fprintf(stderr, "[ERR] copy %s -> %s failed (errno=%d)\n",
                         shards[c].gid_path.c_str(), dst.c_str(), errno);
            std::fclose(fm);
            return false;
        }
        // Record sX directory paths and counts in shards.meta.
        std::fprintf(fm, "%s %zu\n", cdir.c_str(), shards[c].count);
    }
    std::fclose(fm);
    return true;
}
