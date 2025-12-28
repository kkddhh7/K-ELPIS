// code_node_eval/src/analyze_leaf_aabb.cpp
// 각 leaf HNSW 그래프에 저장된 벡터들로부터:
//  1) leaf별 각 차원의 min/max (AABB 박스)
//  2) leaf 박스끼리 몇 개 차원에서 구간이 겹치는지, 평균 overlap 비율
//
// 사용법:
//   ./analyze_leaf_aabb <index_dir> <out_prefix> [dim]
//
// 예:
//   ./analyze_leaf_aabb \
//     /home/u-kdh/ELPIS_kmeans/deep1M_indexes/lp5/c1 \
//     /home/u-kdh/ELPIS_kmeans/leaf_rel/deep1M_lp5_ \
//     96
//
// 출력:
//   <out_prefix>aabb_per_dim.csv
//     leaf_uid,leaf_size,dim,min,max
//
//   <out_prefix>aabb_overlap_pairs.csv
//     leaf_i,leaf_j,num_overlap_dims,frac_overlap_dims,any_overlap,full_box_intersect,mean_overlap_ratio

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <limits>
#include <algorithm>
#include <cstdlib>

#include "globals.h"
#include "Index.h"
#include "Node.h"
#include "hnswlib/hnswlib.h"

using std::cerr;
using std::cout;
using std::endl;

// leaf 하나에 대한 AABB 정보
struct LeafBox {
    unsigned long leaf_uid;
    unsigned int  leaf_size;      // node_size
    std::vector<ts_type> minv;    // [dim]
    std::vector<ts_type> maxv;    // [dim]
};

// HNSW 내부 벡터들을 순회하면서 per-dim min/max 계산
static LeafBox compute_leaf_aabb(Node* node, unsigned int dim) {
    if (!node || !node->leafgraph) {
        throw std::runtime_error("compute_leaf_aabb: node or leafgraph is null");
    }

    using HNSW = hnswlib::HierarchicalNSW<ts_type>;
    auto* hnsw = reinterpret_cast<HNSW*>(node->leafgraph);

    // hnswlib 기본 구현에서는 cur_element_count 가 현재 element 수
    size_t cur = hnsw->cur_element_count;
    if (cur == 0) {
        throw std::runtime_error("compute_leaf_aabb: leafgraph has 0 elements");
    }

    LeafBox box;
    box.leaf_uid  = node->id;
    box.leaf_size = node->node_size;
    box.minv.assign(dim,  std::numeric_limits<ts_type>::infinity());
    box.maxv.assign(dim, -std::numeric_limits<ts_type>::infinity());

    for (size_t internal_id = 0; internal_id < cur; ++internal_id) {
        // (삭제 개념이 없다면 삭제 체크는 생략)
        const ts_type* vec = (const ts_type*) hnsw->getDataByInternalId(internal_id);
        if (!vec) {
            throw std::runtime_error("compute_leaf_aabb: getDataByInternalId returned nullptr");
        }
        for (unsigned int d = 0; d < dim; ++d) {
            ts_type v = vec[d];
            if (v < box.minv[d]) box.minv[d] = v;
            if (v > box.maxv[d]) box.maxv[d] = v;
        }
    }

    return box;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0]
             << " <index_dir> <out_prefix> [dim]\n"
             << "  e.g. " << argv[0]
             << " ~/ELPIS_kmeans/deep1M_indexes/lp5/c1 "
             << "~/ELPIS_kmeans/leaf_rel/deep1M_lp5_ 96\n";
        return 1;
    }

    std::string index_dir  = argv[1];
    std::string out_prefix = argv[2];

    // 데이터셋 차원 (deep 계열은 96이므로 기본값 96으로)
    unsigned int dim = 96;
    if (argc >= 4) {
        dim = static_cast<unsigned int>(std::stoul(argv[3]));
    }

    if (!index_dir.empty() && index_dir.back() != '/')
        index_dir.push_back('/');

    cout << "[INFO] loading index from: " << index_dir
         << " (dim=" << dim << ")" << endl;

    // Index 로드
    Index* index = Index::Read(const_cast<char*>(index_dir.c_str()), dim);
    if (!index) {
        cerr << "[ERROR] Index::Read failed for " << index_dir << endl;
        return 1;
    }

    // leaf 목록 가져오기
    Node** leaves = index->getLeaves();
    int num_leaves = static_cast<int>(Node::num_leaf_node);
    if (!leaves || num_leaves <= 0) {
        cerr << "[ERROR] getLeaves returned empty.\n";
        delete index;
        return 1;
    }

    cout << "[INFO] #leaves = " << num_leaves << endl;

    // 각 leaf에 대해 HNSW 로드 + AABB 계산
    std::vector<LeafBox> boxes;
    boxes.reserve(num_leaves);

    for (int i = 0; i < num_leaves; ++i) {
        Node* node = leaves[i];
        if (!node) continue;

        // 필요 시 leafgraph 로드
        node->loadGraph(index);

        LeafBox box = compute_leaf_aabb(node, dim);
        boxes.push_back(std::move(box));
    }

    if ((int)boxes.size() != num_leaves) {
        cerr << "[WARN] boxes.size() != num_leaves ("
             << boxes.size() << " vs " << num_leaves << ")" << endl;
    }

    // ---------- 1) per-dim AABB 덤프 ----------
    std::string per_dim_path = out_prefix + "aabb_per_dim.csv";
    std::ofstream ofs1(per_dim_path);
    if (!ofs1) {
        cerr << "[ERROR] cannot open " << per_dim_path << " for write.\n";
        delete index;
        return 1;
    }

    ofs1 << "leaf_uid,leaf_size,dim,min,max\n";
    for (const auto& box : boxes) {
        for (unsigned int d = 0; d < dim; ++d) {
            ofs1 << box.leaf_uid
                 << "," << box.leaf_size
                 << "," << d
                 << "," << box.minv[d]
                 << "," << box.maxv[d]
                 << "\n";
        }
    }
    ofs1.close();
    cout << "[INFO] wrote per-dim AABB to " << per_dim_path << endl;

    // ---------- 2) leaf 간 AABB overlap 덤프 ----------
    std::string overlap_path = out_prefix + "aabb_overlap_pairs.csv";
    std::ofstream ofs2(overlap_path);
    if (!ofs2) {
        cerr << "[ERROR] cannot open " << overlap_path << " for write.\n";
        delete index;
        return 1;
    }

    ofs2 << "leaf_i,leaf_j,"
         << "num_overlap_dims,"
         << "frac_overlap_dims,"
         << "any_overlap,"
         << "full_box_intersect,"
         << "mean_overlap_ratio\n";

    const int D = static_cast<int>(dim);

    for (int i = 0; i < num_leaves; ++i) {
        for (int j = i + 1; j < num_leaves; ++j) {
            const auto& A = boxes[i];
            const auto& B = boxes[j];

            int    overlap_dims = 0;
            double sum_ratio    = 0.0;
            int    cnt_ratio    = 0;

            for (int d = 0; d < D; ++d) {
                ts_type a_min = A.minv[d];
                ts_type a_max = A.maxv[d];
                ts_type b_min = B.minv[d];
                ts_type b_max = B.maxv[d];

                ts_type lo = std::max(a_min, b_min);
                ts_type hi = std::min(a_max, b_max);
                ts_type overlap = hi - lo;
                ts_type uni_min = std::min(a_min, b_min);
                ts_type uni_max = std::max(a_max, b_max);
                ts_type union_len = uni_max - uni_min;

                if (overlap > 0 && union_len > 0) {
                    ++overlap_dims;
                    sum_ratio += static_cast<double>(overlap) /
                                 static_cast<double>(union_len);
                    ++cnt_ratio;
                }
            }

            int any_overlap  = (overlap_dims > 0) ? 1 : 0;
            int full_overlap = (overlap_dims == D) ? 1 : 0;
            double frac      = (double)overlap_dims / (double)D;
            double mean_ratio = (cnt_ratio > 0) ? (sum_ratio / cnt_ratio) : 0.0;

            ofs2 << A.leaf_uid << ","
                 << B.leaf_uid << ","
                 << overlap_dims << ","
                 << frac << ","
                 << any_overlap << ","
                 << full_overlap << ","
                 << mean_ratio << "\n";
        }
    }

    ofs2.close();
    cout << "[INFO] wrote pairwise overlaps to " << overlap_path << endl;

    delete index;
    return 0;
}