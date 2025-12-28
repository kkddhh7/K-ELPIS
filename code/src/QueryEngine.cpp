// Query execution engine for K-ELPIS.
// Handles routing, leaf search, and optional recall logging.

#include "QueryEngine.h"

#include "Index.h"
#include "QueryEngine_shard.h"

#include <algorithm>
#include <chrono>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::high_resolution_clock;
using Sec = std::chrono::duration<double>;

QueryEngine::~QueryEngine() {
    if (pq) {
        free(pq);
        pq = nullptr;
    }
    if (candidate_leaves) {
        free(candidate_leaves);
        candidate_leaves = nullptr;
    }

    if (results) {
        free(results);
        results = nullptr;
    }
    if (result_ids) {
        free(result_ids);
        result_ids = nullptr;
    }

    if (flags) {
        delete[] flags;
        flags = nullptr;
    }

    if (parallel && nprobes > 1 && qwdata) {
        for (int i = 1; i < (int)nworker; i++) {
            if (qwdata[i].stats) {
                free(qwdata[i].stats);
                qwdata[i].stats = nullptr;
            }
            if (qwdata[i].top_candidates) {
                delete qwdata[i].top_candidates;
                qwdata[i].top_candidates = nullptr;
            }
            if (qwdata[i].flags) {
                delete[] qwdata[i].flags;
                qwdata[i].flags = nullptr;
            }
        }
        free(qwdata);
        qwdata = nullptr;
    }

    if (recall_enabled) {
        leaf_reader.close();
        recall_logger.close();
    }
}
QueryEngine::QueryEngine(const char *query_filename, Index *index, int ef, unsigned int nprobes,
                         bool parallel, unsigned int nworker, bool flatt, int k, bool silent) {
    this->query_filename = query_filename;
    this->index = index;
    this->index->ef = ef;
    this->nprobes = nprobes;
    this->parallel = parallel;
    this->nworker = nworker;
    this->silent = silent;
    this->query_file = nullptr;
    this->results = nullptr;
    this->qwdata = nullptr;
    this->pq = nullptr;
    this->candidate_leaves = nullptr;
    this->flags = nullptr;
    this->curr_flag = 0;

    this->leaf_count = Node::num_leaf_node;

    this->pq = pqueue_init(this->leaf_count, cmp_pri, get_pri, set_pri, get_pos, set_pos);

    this->index->ef = ef;

    this->results = static_cast<float *>(malloc(sizeof(float) * k));
    this->result_ids = static_cast<unsigned int *>(malloc(sizeof(unsigned int) * k));

    size_t flags_cap = index->index_setting->max_leaf_size;
    this->flags = new hnswlib::vl_type[flags_cap];
    memset(this->flags, 0, sizeof(hnswlib::vl_type) * flags_cap);
    this->curr_flag =
        0; //max value of ushort is 65K => in total of search on all queries, we should not exceed 65k searchleaf

    //sometimes std::thread return 0 so, we use sysconf(LINUX)
    unsigned short local_nprobes = 0;

    if (parallel and nprobes > 1) {
        this->candidate_leaves =
            pqueue_init(nprobes - 1, cmp_pri, get_pri, set_pri, get_pos, set_pos);

        this->nworker = (std::thread::hardware_concurrency() == 0)
                            ? sysconf(_SC_NPROCESSORS_ONLN)
                            : std::thread::hardware_concurrency() - 1;
        if (this->nworker > nprobes - 1)
            this->nworker =
                nprobes - 1; //to ensure that in balanced load no worker will remain idle
        this->qwdata =
            static_cast<worker_backpack__ *>(malloc(sizeof(worker_backpack__) * this->nworker));

        local_nprobes = (nprobes - 1) / this->nworker;
        for (int i = 1; i < this->nworker; i++) {
            qwdata[i].stats = static_cast<querying_stats *>(malloc(sizeof(querying_stats)));
            qwdata[i].top_candidates =
                new std::priority_queue<std::pair<float, unsigned int>,
                                        std::vector<std::pair<float, unsigned int>>>();
            qwdata[i].local_nprobes = (local_nprobes);
            //qwdata[i].localknn = static_cast<float*>(malloc(k*sizeof(float)));
            size_t wcap = index->index_setting->max_leaf_size;
            qwdata[i].flags = new hnswlib::vl_type[wcap];
            memset(qwdata[i].flags, 0, sizeof(hnswlib::vl_type) * wcap);
            qwdata[i].curr_flag = 0;
        }
        //        qwdata[0].localknn = static_cast<float *>(malloc(k*sizeof(float)));
        qwdata[0].local_nprobes += (nprobes - 1) % this->nworker;
        qwdata[0].stats = &stats;
        qwdata[0].top_candidates = &top_candidates;

        omp_set_dynamic(0);
        omp_set_num_threads(this->nworker);
    }
    if (index && index->first_node)
        setEF(index->first_node, ef);
    if (!silent) {
        if (parallel) {
            std::cout << "[QUERYING PARAM]  EF : " << this->index->ef << "| NPROBES : " << nprobes
                      << "| PARALLEL : " << this->parallel << "| NWORKERS : " << this->nworker
                      << "| Nprobes/Worker :" << local_nprobes << std::endl;
        } else {
            std::cout << "[QUERYING PARAM]  EF : " << this->index->ef << "| NPROBES : " << nprobes
                      << "| PARALLEL : " << 0 << std::endl;
        }
    }

    if (index->index_setting->cluster_recall && index->index_setting->leaf_of_point_path &&
        index->index_setting->corpus_size_N > 0) {
        recall_enabled = true;
        if (!leaf_reader.open(index->index_setting->leaf_of_point_path,
                              index->index_setting->corpus_size_N)) {
            fprintf(stderr, "[ClusterRecall] cannot mmap leaf_of_point\n");
            recall_enabled = false;
        }
        if (recall_enabled && index->index_setting->cluster_recall_path) {
            if (!recall_logger.open(index->index_setting->cluster_recall_path)) {
                fprintf(stderr, "[ClusterRecall] CSV open failed (path=%s)\n",
                        index->index_setting->cluster_recall_path);
                // CSV is optional; continue if open fails.
            }
        }
    }
}

void QueryEngine::setEF(Node *node, int ef) {
    if (!node)
        return;

    if (node->is_leaf) {
        // Do not load here; only set ef if already loaded.
        if (node->leafgraph) {
            node->leafgraph->setEf(ef);
        }
        // If load is needed, searchGraphLeaf() handles it.
    } else {
        setEF(node->left_child, ef);
        setEF(node->right_child, ef);
    }
}
void QueryEngine::queryBinaryFile(int q_num, unsigned int k, int mode) {
        auto start = now();

    routing_sec_sum = 0.0;
    hnsw_sec_sum = 0.0;
    merge_sec_sum = 0.0;
    app_hnsw_sec_sum = 0.0;

    this->query_file = fopen(this->query_filename, "rb");
    if (this->query_file == NULL) {
        fprintf(stderr, "Queries file %s not found!\n", this->query_filename);
        exit(-1);
    }

    fseek(this->query_file, 0L, SEEK_END);
    file_position_type sz = (file_position_type)ftell(this->query_file);
    fseek(this->query_file, 0L, SEEK_SET);
    this->total_records = sz / (this->index->index_setting->timeseries_size * sizeof(ts_type));

    fseek(this->query_file, 0L, SEEK_SET);
    unsigned int offset = 0;

    if (this->total_records < q_num) {
        fprintf(stderr, "File %s has only %llu records!\n", query_filename, total_records);
        exit(-1);
    }

    unsigned int q_loaded = 0;
    unsigned int ts_length = this->index->index_setting->timeseries_size;

    ts_type *query_ts = static_cast<ts_type *>(malloc_search(sizeof(ts_type) * ts_length));
    if (!silent)
        cout << query_filename << endl;

    for (uint32_t qi = 0; qi < (uint32_t)q_num; ++qi) {
        size_t rd = fread(query_ts, sizeof(ts_type), ts_length, this->query_file);
        (void)rd;
        this->running_qid = qi;

        const float *qvec = reinterpret_cast<const float *>(query_ts);

        if (dump_cfg_.dump_all_leaves) {
            if (dump_cfg_.shard_id >= 0) {
                // Sharded mode: write into the shared file.
                dump_all_shard_leaf_lb(qi, qvec);
            } else {
                // Single index.
                dump_all_leaves_lb_eapca(qi, qvec);
            }
        }

        searchNpLeafParallel(query_ts, k, nprobes);
    }

    free(query_ts);

    this->closeFile();

    index->time_stats->querying_time = getElapsedTime(start);
}

void QueryEngine::closeFile() {
    if (fclose(this->query_file)) {
        fprintf(stderr, "Error: Could not close the query filename %s", query_filename);
        exit(111);
    }
    if (!silent)
        printf("[Query File Closed] %s \n", query_filename);
}

void searchflat(Node *node, unsigned int entrypoint, const void *data_point, size_t beamwidth,
                size_t k,
                std::priority_queue<std::pair<float, unsigned int>,
                                    std::vector<std::pair<float, unsigned int>>> &top_candidates,
                float &bsf, querying_stats &stats, unsigned short *threadvisits,
                unsigned short &round_visit) {
    auto g = node->leafgraph;
    round_visit++;
    std::priority_queue<std::pair<float, unsigned int>, std::vector<std::pair<float, unsigned int>>,
                        CompareByFirst>
        candidate_set;

    float LBGRAPH;

    if ((size_t)entrypoint >= g->max_elements_) {
        fprintf(stderr, "[OOB] entrypoint=%u max=%zu leaf=%u\n", entrypoint,
                (size_t)g->max_elements_, node->id);
        abort();
    }

    float dist =
        g->fstdistfunc_(data_point, g->getDataByInternalId(entrypoint), g->dist_func_param_);
#ifdef CALC_DC
    stats.distance_computations_bsl++;
#endif
    LBGRAPH = dist;
    unsigned int entry_label = static_cast<unsigned int>(g->getExternalLabel(entrypoint));
    //top_candidates.emplace(dist, entrypoint);
    top_candidates.emplace(dist, entry_label);
    candidate_set.emplace(-dist, entrypoint);
    //threadvisits[round_visit] = round_visit;
    threadvisits[entrypoint] = round_visit;

    while (candidate_set.size() > 0) {

        auto currnode = candidate_set.top();

        if ((-currnode.first) > LBGRAPH) {
            break;
        }
        candidate_set.pop();

        unsigned int currnodeid = currnode.second;
        int *data = (int *)g->get_linklist0(currnodeid);
        size_t neighborhood = g->getListCount((unsigned int *)data);

        for (size_t j = 1; j <= neighborhood; j++) {
            int neighborid = *(data + j);

            if (neighborid < 0 || (size_t)neighborid >= g->max_elements_) {
                fprintf(stderr, "[OOB] neighbor=%d max=%zu leaf=%u\n", neighborid,
                        (size_t)g->max_elements_, node->id);
                continue; // Skip invalid entry.
            }

            _mm_prefetch((char *)(threadvisits + *(data + j + 1)), _MM_HINT_T0);
            _mm_prefetch(g->data_level0_memory_ + (*(data + j + 1)) * g->size_data_per_element_ +
                             g->offsetData_,
                         _MM_HINT_T0);
            if (threadvisits[neighborid] == round_visit)
                continue;

            threadvisits[neighborid] = round_visit;

            char *currObj1 = (g->getDataByInternalId(neighborid));
            auto dist = g->fstdistfunc_(data_point, currObj1, g->dist_func_param_);
#ifdef CALC_DC
            stats.distance_computations_bsl++;
#endif
            if (dist < bsf)
                bsf = dist;

            if (top_candidates.size() < beamwidth || LBGRAPH > dist) {
                candidate_set.emplace(-dist, neighborid);

                _mm_prefetch(g->data_level0_memory_ +
                                 candidate_set.top().second * g->size_data_per_element_ +
                                 g->offsetLevel0_, ///////////
                             _MM_HINT_T0);         ////////////////////////

                unsigned int label = static_cast<unsigned int>(g->getExternalLabel(neighborid));
                //top_candidates.emplace(dist, neighborid);
                top_candidates.emplace(dist, label);

                if (top_candidates.size() > beamwidth)
                    top_candidates.pop();

                if (!top_candidates.empty())
                    LBGRAPH = top_candidates.top().first;
            }
        }
    }
}

void searchGraphLeaf(
    Node *node, const void *query_data, size_t k,
    std::priority_queue<std::pair<float, unsigned int>, std::vector<std::pair<float, unsigned int>>>
        &top_candidates,
    float &bsf, querying_stats &stats, unsigned short *flags, unsigned short &flag, Index *idx) {
    // Load leafgraph if missing.
    if (!node->leafgraph) {
        try {
            node->loadGraph(idx);
        } catch (const std::exception &e) {
            fprintf(stderr, "[WARN] loadGraph failed at leaf %u: %s\n", (unsigned)node->id,
                    e.what());
            return; // Skip this leaf and continue.
        }
    }
    auto g = node->leafgraph;
    if (!g) {
        // fprintf(stderr, "[WARN] searchGraphLeaf: leaf %lu has no graph, skip\n", node->id);
        return;
    }
    unsigned int currObj = g->enterpoint_node_;
    float curdist =
        g->fstdistfunc_(query_data, g->getDataByInternalId(currObj), g->dist_func_param_);
    for (int level = g->maxlevel_; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int *data;
            data = (unsigned int *)g->get_linklist(currObj, level);
            int size = g->getListCount(data);
            unsigned int *datal = (unsigned int *)(data + 1);
            for (int i = 0; i < size; i++) {
                unsigned int cand = datal[i];
                if (cand < 0 || cand > g->max_elements_)
                    throw std::runtime_error("cand error");
#ifdef CALC_DC
                stats.distance_computations_hrl++;
#endif
                float d =
                    g->fstdistfunc_(query_data, g->getDataByInternalId(cand), g->dist_func_param_);

                if (d < curdist) {
                    curdist = d;
                    currObj = cand;
                    changed = true;
                }
            }
        }
    }

    searchflat(node, currObj, query_data, std::max(g->ef_, k), k, top_candidates, bsf, stats, flags,
               flag);
    while (top_candidates.size() > k)
        top_candidates.pop();
};

void QueryEngine::searchNpLeafParallel(ts_type *query_ts, unsigned int k, unsigned int nprobes) {
    unsigned int target_leaves = std::min<unsigned>(nprobes, this->leaf_count);
    stats.reset();

    Time start = now();

    ts_type kth_bsf = FLT_MAX;

    auto t_route0 = Clock::now();

    Node *App_node = this->index->first_node;
    ts_type App_bsf;
    if (App_node == nullptr)
        throw std::runtime_error("Error : First node == nullptr!");
    while (!App_node->is_leaf) {
        if (App_node->node_split_policy_route_to_left(query_ts)) {
            App_node = App_node->left_child;
        } else {
            App_node = App_node->right_child;
        }
    }

    auto t_route1 = Clock::now();
    routing_sec_sum += Sec(t_route1 - t_route0).count();

    auto t_h0 = Clock::now();
    searchGraphLeaf(App_node, query_ts, k, top_candidates, App_bsf, stats, flags, curr_flag,
                    this->index);
    auto t_h1 = Clock::now();
    double app_time = Sec(t_h1 - t_h0).count(); // Track app leaf time.
    hnsw_sec_sum += app_time;                   // Overall HNSW time.
    app_hnsw_sec_sum += app_time;               // App-leaf-only time.

    std::vector<uint32_t> selected_leaves_vec;
    std::vector<std::pair<uint32_t, float>> selected_pairs;
    selected_leaves_vec.reserve(target_leaves > 0 ? target_leaves : 1);

    float app_min = App_node->calculate_node_min_distance(this->index, query_ts, stats);
    selected_leaves_vec.push_back((uint32_t)App_node->id);
    selected_pairs.emplace_back((uint32_t)App_node->id, app_min);

    nprobes--;
    if (nprobes == 0) {
        while (top_candidates.size() > k)
            top_candidates.pop();

        auto t_m0 = Clock::now();

        int idx;
        while (!top_candidates.empty()) {
            auto pr = top_candidates.top(); // (dist, id)
            idx = (int)top_candidates.size() - 1;
            results[idx] = pr.first;
            result_ids[idx] = pr.second; // Store id.
            top_candidates.pop();
        }

        double time = getElapsedTime(start);
        printKNN(results, k, time, visited, 0);

        auto t_m1 = Clock::now();
        merge_sec_sum += Sec(t_m1 - t_m0).count();

        last_selected_leaves_ = selected_leaves_vec;
        last_selected_leaf_pairs_ = selected_pairs;

        if (recall_enabled && gt_ptr && gt_k > 0 && gt_rows > 0 && (int)running_qid < gt_rows) {
            if (running_qid < 3) {
                const uint32_t *gt_row = gt_ptr + (size_t)running_qid * gt_k;
                fprintf(stderr, "[DBG] qid=%u selected(global):", running_qid);
                for (auto L : selected_leaves_vec)
                    fprintf(stderr, " %u", L);
                fprintf(stderr, " | gt_leaves(global):");
                for (int i = 0; i < gt_k; i++) {
                    uint32_t id = gt_row[i];
                    if (id < index->index_setting->corpus_size_N)
                        fprintf(stderr, " %u", leaf_reader.leaf_of(id));
                    else
                        fprintf(stderr, " X");
                }
                fprintf(stderr, "\n");
            }
            log_cluster_recall_(selected_leaves_vec);
        }

        return;
    } else {
        auto t_routeB0 = Clock::now();
        auto *root_pq_item =
            static_cast<query_result *>(malloc_search(sizeof(struct query_result)));

        root_pq_item->node = this->index->first_node;
        root_pq_item->distance =
            this->index->first_node->calculate_node_min_distance(this->index, query_ts, stats);

        pqueue_insert(pq, root_pq_item);

        struct query_result *n;
        ts_type child_distance;
        ts_type bsf = FLT_MAX;

        kth_bsf = top_candidates.empty() ? FLT_MAX : top_candidates.top().first;

        std::unordered_set<Node *> seen_leaves;
        seen_leaves.reserve(target_leaves);
        seen_leaves.insert(App_node);

        const unsigned int want_more = (target_leaves > 1) ? (target_leaves - 1) : 0;
        query_result *candidates =
            static_cast<query_result *>(calloc(want_more ? want_more : 1, sizeof(query_result)));
        unsigned int candidates_count = 0;

        while ((n = static_cast<query_result *>(pqueue_pop(pq)))) {
            if (candidates_count >= want_more && n->distance > kth_bsf) {
                free(n);
                continue;
            }
            if (n->node->is_leaf) // n is a leaf
            {
                if (!seen_leaves.insert(n->node).second) {
                    free(n);
                    continue;
                }
                const int limit = (int)want_more;
                int insert_from = std::min<int>(candidates_count, limit) - 1;

                // Shift right by one (bounded by limit - 1).
                while (insert_from >= 0 && n->distance < candidates[insert_from].distance) {
                    if (insert_from + 1 < limit) {
                        candidates[insert_from + 1] = candidates[insert_from];
                    }
                    insert_from--;
                }
                // Insert within buffer limit.
                if (insert_from + 1 < limit) {
                    candidates[insert_from + 1].node = n->node;
                    candidates[insert_from + 1].distance = n->distance;
                    if (candidates_count < (unsigned)limit)
                        candidates_count++;
                }
                free(n);
                if (candidates_count >= limit)
                    break;
                continue;
            } else {
                child_distance =
                    n->node->left_child->calculate_node_min_distance(this->index, query_ts, stats);
                if ((child_distance < kth_bsf) || (candidates_count < want_more)) {
                    if (n->node->left_child != App_node) {
                        auto *mindist_result_left =
                            static_cast<query_result *>(malloc_search(sizeof(struct query_result)));
                        mindist_result_left->node = n->node->left_child;
                        mindist_result_left->distance = child_distance;
                        pqueue_insert(pq, mindist_result_left);
                    }
                }

                child_distance =
                    n->node->right_child->calculate_node_min_distance(this->index, query_ts, stats);
                if ((child_distance < kth_bsf) || (candidates_count < want_more)) {
                    if (n->node->right_child != App_node) {
                        auto *mindist_result_right =
                            static_cast<query_result *>(malloc_search(sizeof(struct query_result)));
                        mindist_result_right->node = n->node->right_child;
                        mindist_result_right->distance = child_distance;
                        pqueue_insert(pq, mindist_result_right);
                    }
                }
                free(n);
            }
        }
        auto t_routeB1 = Clock::now();
        routing_sec_sum += Sec(t_routeB1 - t_routeB0).count();

        stats.num_candidates = candidates_count;

        if (target_leaves > 1) {
            for (unsigned int i = 0;
                 i < candidates_count && selected_leaves_vec.size() < target_leaves; ++i) {
                uint32_t lid = (uint32_t)candidates[i].node->id;
                selected_leaves_vec.push_back(lid);
                selected_pairs.emplace_back(lid, candidates[i].distance); // Min-dist stored in candidates.
            }
        }

        // =============================
        // A) Single-thread path
        // =============================
        if (!parallel) {
            // App leaf already searched; limit extra leaves by nprobes/candidates.
            unsigned int need = (target_leaves > 1) ? (target_leaves - 1) : 0;
            for (unsigned int i = 0; i < std::min(candidates_count, need); ++i) {
                if (candidates[i].node == App_node)
                    continue; // Skip already searched leaf.
                float local_bsf = FLT_MAX;

                auto t_h2 = Clock::now();
                searchGraphLeaf(candidates[i].node, query_ts, k, top_candidates, local_bsf, stats,
                                flags, curr_flag, this->index);
                auto t_h3 = Clock::now();
                hnsw_sec_sum += Sec(t_h3 - t_h2).count();
            }

            auto t_m0 = Clock::now();
            // Copy results (distance + id).
            while ((int)top_candidates.size() > (int)k)
                top_candidates.pop();
            int idx;
            while (!top_candidates.empty()) {
                auto pr = top_candidates.top();
                idx = (int)top_candidates.size() - 1;
                results[idx] = pr.first;
                result_ids[idx] = pr.second;
                top_candidates.pop();
            }

            double time = getElapsedTime(start);
            printKNN(results, k, time, visited, /*para=*/0);

            auto t_m1 = Clock::now();
            merge_sec_sum += Sec(t_m1 - t_m0).count();

            last_selected_leaves_ = selected_leaves_vec;
            last_selected_leaf_pairs_ = selected_pairs;

            // Recall logging (optional).
            if (recall_enabled && gt_ptr && gt_k > 0 && gt_rows > 0 && (int)running_qid < gt_rows) {
                if (running_qid < 3) {
                    const uint32_t *gt_row = gt_ptr + (size_t)running_qid * gt_k;
                    fprintf(stderr, "[DBG] qid=%u selected(global):", running_qid);
                    for (auto L : selected_leaves_vec)
                        fprintf(stderr, " %u", L);
                    fprintf(stderr, " | gt_leaves(global):");
                    for (int i = 0; i < gt_k; i++) {
                        uint32_t id = gt_row[i];
                        if (id < index->index_setting->corpus_size_N)
                            fprintf(stderr, " %u", leaf_reader.leaf_of(id));
                        else
                            fprintf(stderr, " X");
                    }
                    fprintf(stderr, "\n");
                }
                log_cluster_recall_(selected_leaves_vec);
            }

            // Cleanup.
            while ((n = static_cast<query_result *>(pqueue_pop(pq))))
                free(n);
            if (candidate_leaves) {
                while ((n = static_cast<query_result *>(pqueue_pop(candidate_leaves))))
                    free(n);
            }
            free(candidates);
            return;
        }

        for (int i = 1; i < nworker; i++) {
            qwdata[i].id = i;
            qwdata[i].kth_bsf = &kth_bsf;
            qwdata[i].stats->reset();
            qwdata[i].bsf = FLT_MAX;
        }
        qwdata[0].kth_bsf = &kth_bsf;
        qwdata[0].bsf = FLT_MAX;
        qwdata[0].id = 0;
        qwdata[0].flags = flags;
        qwdata[0].curr_flag = curr_flag;

        copypq(qwdata, top_candidates);

        pthread_rwlock_t lock_bsf = PTHREAD_RWLOCK_INITIALIZER;

        query_result node;
        query_worker_data *worker;

        {
#pragma omp parallel num_threads(nworker) private(node, bsf, worker)                               \
    shared(qwdata, candidates_count, candidates, query_ts, k)
            {
                bsf = FLT_MAX;
                worker = qwdata + omp_get_thread_num();

                unsigned int add_need = (target_leaves > 1) ? (target_leaves - 1) : 0;
#pragma omp for schedule(static, 1)
                for (int i = 0; i < (int)std::min(candidates_count, add_need); i++) {

                    node = candidates[i];
                    pthread_rwlock_rdlock(&lock_bsf);
                    bsf = *worker->kth_bsf;
                    pthread_rwlock_unlock(&lock_bsf);
                    worker->stats->num_leaf_checked++;
                    //                    worker->checked_leaf.push(node.node->id);
                    if (node.distance <= worker->bsf) {
                        worker->stats->num_leaf_searched++;

                        double local_hnsw = 0.0;
                        auto t_hs = Clock::now();
                        searchGraphLeaf(node.node, query_ts, k, *(worker->top_candidates),
                                        worker->bsf, *(worker->stats), worker->flags,
                                        worker->curr_flag, this->index);
                        auto t_he = Clock::now();
                        local_hnsw += Sec(t_he - t_hs).count();

#pragma omp atomic
                        hnsw_sec_sum += local_hnsw;

                        if (!worker->top_candidates->empty() &&
                            worker->top_candidates->top().first < bsf) {
                            pthread_rwlock_wrlock(&lock_bsf);
                            *(worker->kth_bsf) = worker->top_candidates->top().first;
                            pthread_rwlock_unlock(&lock_bsf);
                        }
                    }
                }
            }
        }

        auto t_m2 = Clock::now();

        std::priority_queue<std::pair<float, unsigned int>,
                            std::vector<std::pair<float, unsigned int>>>
            merged;
        { // Merge master heap.
            auto tmp = top_candidates;
            while (!tmp.empty()) {
                merged.emplace(tmp.top());
                if ((int)merged.size() > (int)k)
                    merged.pop();
                tmp.pop();
            }
        }
        for (int i = 1; i < nworker; i++) { // Merge worker heaps.
            auto *heap = qwdata[i].top_candidates;
            while (heap && !heap->empty()) {
                merged.emplace(heap->top());
                if ((int)merged.size() > (int)k)
                    merged.pop();
                heap->pop();
            }
        }
        top_candidates = std::move(merged);

        while ((int)top_candidates.size() > (int)k)
            top_candidates.pop();
        int idx;
        while (!top_candidates.empty()) {
            auto pr = top_candidates.top();
            idx = (int)top_candidates.size() - 1;
            results[idx] = pr.first;
            result_ids[idx] = pr.second;
            top_candidates.pop();
        }

        double time = getElapsedTime(start);
        printKNN(results, k, time, visited, 1);

        auto t_m3 = Clock::now();
        merge_sec_sum += Sec(t_m3 - t_m2).count();

        for (int i = 1; i < nworker; i++) {

            stats.num_knn_alters += qwdata[i].stats->num_knn_alters;
            stats.num_leaf_checked += qwdata[i].stats->num_leaf_checked;
            stats.num_leaf_searched += qwdata[i].stats->num_leaf_searched;
            stats.distance_computations_hrl += qwdata[i].stats->distance_computations_hrl;
            stats.distance_computations_bsl += qwdata[i].stats->distance_computations_bsl;
        }

        last_selected_leaves_ = selected_leaves_vec;
        last_selected_leaf_pairs_ = selected_pairs;

        // Recall logging (optional).
        if (recall_enabled && gt_ptr && gt_k > 0 && gt_rows > 0 && (int)running_qid < gt_rows) {
            if (running_qid < 3) {
                const uint32_t *gt_row = gt_ptr + (size_t)running_qid * gt_k;
                fprintf(stderr, "[DBG] qid=%u selected(global):", running_qid);
                for (auto L : selected_leaves_vec)
                    fprintf(stderr, " %u", L);
                fprintf(stderr, " | gt_leaves(global):");
                for (int i = 0; i < gt_k; i++) {
                    uint32_t id = gt_row[i];
                    if (id < index->index_setting->corpus_size_N)
                        fprintf(stderr, " %u", leaf_reader.leaf_of(id));
                    else
                        fprintf(stderr, " X");
                }
                fprintf(stderr, "\n");
            }
            log_cluster_recall_(selected_leaves_vec);
        }
        // Free the nodes that were not popped.
        while ((n = static_cast<query_result *>(pqueue_pop(pq))))
            free(n);
        //while ((n = static_cast<query_result *>(pqueue_pop(candidate_leaves))))free(n);
        if (candidate_leaves) {
            while ((n = static_cast<query_result *>(pqueue_pop(candidate_leaves))))
                free(n);
        }
        free(candidates);
    }
}

inline void QueryEngine::printKNN(float *results, int k, double time, queue<unsigned int> &visited,
                                  bool para) {
    if (silent) {
        // Suppress verbose output but keep the PRED line for the evaluator.
        printf("PRED ");
        for (int i = 0; i < k; i++) {
            printf("%u", result_ids ? result_ids[i] : 0);
            if (i + 1 < k)
                printf(" ");
        }
        printf("\n");

        // Reset stats.
        for (; !visited.empty(); visited.pop()) {
        }
        for (int i = 0; i < k; i++)
            stats.reset();
        return;
    }
    cout << "----------" << k << "-NN RESULTS----------- | " << para;
    if (para)
        cout << " - num candidates " << stats.num_candidates << " - num leaf checked "
             << stats.num_leaf_checked << " - num leaf searched " << stats.num_leaf_searched
             << " - num update kth_bsf " << stats.num_knn_alters;
    cout << " | visited nodes : ";
    for (; !visited.empty(); visited.pop())
        cout << visited.front() << " ";
    cout << endl;
    for (int i = 0; i < k; i++) {
        printf(" K N°%i  => Distance : %f | Node ID : %u | Time  : %f |Total DC : %lu | HDC : %lu "
               "| BDC : %lu \n",
               i + 1, sqrt(results[i]), result_ids ? result_ids[i] : 0, time,
               stats.distance_computations_hrl + stats.distance_computations_bsl,
               stats.distance_computations_hrl, stats.distance_computations_bsl);
        stats.reset();

        time = 0;
    }

    printf("PRED ");
    for (int i = 0; i < k; i++) {
        printf("%u", result_ids ? result_ids[i] : 0);
        if (i + 1 < k)
            printf(" ");
    }
    printf("\n");
}

inline void QueryEngine::copypq(query_worker_data *pData,
                                priority_queue<pair<float, unsigned int>> queue) {
    while (!queue.empty()) {
        auto p = queue.top();
        for (int i = 1; i < nworker;
             i++) { //0 is reserved to top_candidates itself, AND worker 0 has a reference to PQ
            pData[i].top_candidates->emplace(p);
        }
        queue.pop();
    }
}

void QueryEngine::log_cluster_recall_(const std::vector<uint32_t> &selected) {
    if (!(recall_enabled && gt_ptr && gt_k > 0))
        return;
    if (gt_rows > 0 && (int)running_qid >= gt_rows)
        return;

    std::unordered_set<uint32_t> selected_set(selected.begin(), selected.end());
    uint32_t qid = this->running_qid;

    int hits = 0;                    // Hit count.
    std::vector<uint32_t> gt_leaves; // GT leaf list.
    gt_leaves.reserve(gt_k);
    const uint32_t *gt_row = gt_ptr + (size_t)qid * (size_t)gt_k;
    for (int i = 0; i < gt_k; ++i) {
        uint32_t true_nn = gt_row[i];
        if (true_nn >= index->index_setting->corpus_size_N) {
            gt_leaves.push_back(0xFFFFFFFFu);
            continue;
        }
        uint32_t leaf = leaf_reader.leaf_of(true_nn);
        gt_leaves.push_back(leaf);
        if (selected_set.find(leaf) != selected_set.end())
            hits++;
    }
    if (recall_logger.fp) {
        recall_logger.write_row_full(qid, hits, (int)selected.size(), selected, gt_leaves);
    }
}

// searchSingle implementation (sprobes path).
bool QueryEngine::searchSingle(ts_type *query_ts, unsigned int k, unsigned int nprobes,
                               std::vector<std::pair<float, uint32_t>> &out_ids_and_dists,
                               std::vector<uint32_t> *optional_selected_leaves,
                               std::vector<std::pair<uint32_t, float>> *optional_leaf_pairs) {
    if (!results || !result_ids) {
        results = static_cast<float *>(malloc(sizeof(float) * k));
        result_ids = static_cast<unsigned int *>(malloc(sizeof(unsigned int) * k));
    }
    this->top_candidates = std::priority_queue<std::pair<float, unsigned int>,
                                               std::vector<std::pair<float, unsigned int>>>();
    while (!visited.empty())
        visited.pop();
    this->curr_flag++;

    // Single-query path (reuse internal search).
    searchNpLeafParallel(query_ts, k, nprobes);

    if (optional_selected_leaves) {
        *optional_selected_leaves = last_selected_leaves_;
    }
    if (optional_leaf_pairs) {
        *optional_leaf_pairs = last_selected_leaf_pairs_;
    }

    out_ids_and_dists.clear();
    out_ids_and_dists.reserve(k);
    for (unsigned int i = 0; i < k; ++i) {
        out_ids_and_dists.emplace_back(results[i], result_ids[i]); // (dist, gid)
    }
    (void)optional_selected_leaves;
    return true;
}

bool QueryEngine::searchAtLeaf(uint32_t leaf_id_local, ts_type *query_ts, unsigned int k,
                               std::vector<std::pair<float, uint32_t>> &out_results) {
    Node *leaf = findLeafById_(this->index->first_node, leaf_id_local);
    if (!leaf)
        return false;

    this->top_candidates = std::priority_queue<std::pair<float, unsigned int>>();
    float bsf = FLT_MAX;

    searchGraphLeaf(leaf, query_ts, k, this->top_candidates, bsf, this->stats, this->flags,
                    this->curr_flag, this->index);

    out_results.clear();
    out_results.reserve(k);
    while (!this->top_candidates.empty()) {
        out_results.emplace_back(this->top_candidates.top().first,
                                 this->top_candidates.top().second);
        this->top_candidates.pop();
    }
    std::reverse(out_results.begin(), out_results.end());
    return true;
}

bool QueryEngine::routeOnly(ts_type *query_ts, unsigned int max_leaves,
                            std::vector<std::pair<uint32_t, float>> &out_leaf_pairs) {
    out_leaf_pairs.clear();
    if (!index || !index->first_node)
        return false;

    // 1) Find app leaf (reuse root-down routing).
    Node *app = index->first_node;
    while (app && !app->is_leaf) {
        if (app->node_split_policy_route_to_left(query_ts))
            app = app->left_child;
        else
            app = app->right_child;
    }
    if (!app)
        return false;

    // 2) Collect candidates by min-distance lower bound (app leaf first).
    out_leaf_pairs.reserve(max_leaves > 0 ? max_leaves : 1);
    float app_lb = app->calculate_node_min_distance(index, query_ts, stats);
    out_leaf_pairs.emplace_back((uint32_t)app->id, app_lb);
    if (max_leaves == 1)
        return true;

    // Best-first expansion.
    pqueue_t *pq_local =
        pqueue_init(Node::num_leaf_node, cmp_pri, get_pri, set_pri, get_pos, set_pos);
    auto push_node = [&](Node *n, float d) {
        auto *item = (query_result *)malloc_search(sizeof(query_result));
        item->node = n;
        item->distance = d;
        pqueue_insert(pq_local, item);
    };
    push_node(index->first_node,
              index->first_node->calculate_node_min_distance(index, query_ts, stats));

    std::unordered_set<Node *> seen;
    seen.reserve(max_leaves * 2);
    seen.insert(app);

    while (out_leaf_pairs.size() < max_leaves) {
        auto *it = (query_result *)pqueue_pop(pq_local);
        if (!it)
            break;
        Node *n = it->node;
        if (n->is_leaf) {
            if (!seen.count(n)) {
                out_leaf_pairs.emplace_back((uint32_t)n->id, it->distance);
                seen.insert(n);
            }
            free(it);
            continue;
        }
        // Expand left/right children.
        float dl = n->left_child->calculate_node_min_distance(index, query_ts, stats);
        float dr = n->right_child->calculate_node_min_distance(index, query_ts, stats);
        if (!seen.count(n->left_child))
            push_node(n->left_child, dl);
        if (!seen.count(n->right_child))
            push_node(n->right_child, dr);
        free(it);
    }

    // Free remaining nodes.
    query_result *rest;
    while ((rest = (query_result *)pqueue_pop(pq_local)))
        free(rest);
    free(pq_local);
    return true;
}

bool QueryEngine::hnswAtLeaf(ts_type *query_ts, unsigned int k, uint32_t leaf_id_global,
                             std::vector<std::pair<float, uint32_t>> &out_ids_and_dists) {
    Node *leaf = findLeafById_(index->first_node, leaf_id_global);
    if (!leaf)
        return false;

    // Ensure leafgraph and set ef (searchGraphLeaf also guards this).
    if (leaf->leafgraph)
        leaf->leafgraph->setEf(std::max(index->ef, (int)k));

    // Run HNSW in a single leaf.
    std::priority_queue<std::pair<float, unsigned int>, std::vector<std::pair<float, unsigned int>>>
        heap;
    float bsf = FLT_MAX;
    searchGraphLeaf(leaf, query_ts, k, heap, bsf, stats, flags, curr_flag, index);

    out_ids_and_dists.clear();
    out_ids_and_dists.reserve(k);
    // Return in ascending distance order.
    std::vector<std::pair<float, uint32_t>> tmp;
    while (!heap.empty()) {
        tmp.emplace_back(heap.top().first, heap.top().second);
        heap.pop();
    }
    std::reverse(tmp.begin(), tmp.end());
    out_ids_and_dists.swap(tmp);
    return true;
}

Node *QueryEngine::findLeafById_(Node *cur, uint32_t want) {
    if (!cur)
        return nullptr;
    if (cur->is_leaf) {
        // Node::id may be size_t/uint64_t; cast before compare.
        return (static_cast<uint32_t>(cur->id) == want) ? cur : nullptr;
    }
    if (auto *l = findLeafById_(cur->left_child, want))
        return l;
    if (auto *r = findLeafById_(cur->right_child, want))
        return r;
    return nullptr;
}

void QueryEngine::dump_all_leaves_lb_eapca(uint32_t qid, const float *qvec) {
    if (!dump_cfg_.dump_all_leaves)
        return;

    static std::mutex mtx;
    static std::string opened_path;
    static FILE *fp = nullptr;

    std::lock_guard<std::mutex> g(mtx);
    std::string path = dump_cfg_.dump_dir + "/leaf_lb_full.csv";
    if (!fp || opened_path != path) {
        if (fp)
            std::fclose(fp);
        std::string dir = dump_cfg_.dump_dir;
        if (!dir.empty() && dir.back() != '/')
            dir.push_back('/');
        struct stat st{};
        if (::stat(dir.c_str(), &st) != 0)
            ::mkdir(dir.c_str(), 0755);

        bool exists = (::access(path.c_str(), F_OK) == 0);
        fp = std::fopen(path.c_str(), exists ? "a" : "w");
        if (!fp)
            throw std::runtime_error(("open " + path + " failed").c_str());
        if (!exists)
            std::fprintf(fp, "qid,leaf_id,lb_eapca\n");
        opened_path = path;
    }

    std::vector<uint32_t> leaf_ids;
    std::function<void(Node *)> dfs = [&](Node *n) {
        if (!n)
            return;
        if (n->is_leaf)
            leaf_ids.push_back((uint32_t)n->id);
        else {
            dfs(n->left_child);
            dfs(n->right_child);
        }
    };
    dfs(index->first_node);

    for (uint32_t leaf_gid : leaf_ids) {
        float lb = index->compute_LB_EAPCA(qvec, leaf_gid);
        std::fprintf(fp, "%u,%u,%.9g\n", qid, leaf_gid, lb);
    }
    std::fflush(fp);
}

void QueryEngine::dump_all_shard_centroid_dists(uint32_t qid, const float *qvec) {
    if (!dump_cfg_.dump_all_leaves || !index->is_sharded())
        return;
    static FILE *fp = nullptr;
    static std::mutex mtx;
    std::lock_guard<std::mutex> g(mtx);
    if (!fp) {
        std::string path = dump_cfg_.dump_dir + "/shard_centroid_dist.csv";
        fp = std::fopen(path.c_str(), "w");
        if (!fp)
            throw std::runtime_error("open shard_centroid_dist.csv failed");
        std::fprintf(fp, "qid,shard_id,centroid_dist\n");
        std::fflush(fp);
    }
    const uint32_t S = index->num_shards();
    for (uint32_t s = 0; s < S; ++s) {
        float d = index->centroid_distance(qvec, s);
        std::fprintf(fp, "%u,%u,%.9g\n", qid, s, d);
    }
    std::fflush(fp);
}

void QueryEngine::dump_all_shard_leaf_lb(uint32_t qid, const float *qvec) {
    if (!dump_cfg_.dump_all_leaves || dump_cfg_.shard_id < 0)
        return;

    static std::mutex mtx;
    static std::string opened_path;
    static FILE *fp = nullptr;

    std::lock_guard<std::mutex> g(mtx);
    std::string path = dump_cfg_.dump_dir + "/leaf_lb_full_sharded.csv";
    if (!fp || opened_path != path) {
        if (fp)
            std::fclose(fp);
        std::string dir = dump_cfg_.dump_dir;
        if (!dir.empty() && dir.back() != '/')
            dir.push_back('/');
        struct stat st{};
        if (::stat(dir.c_str(), &st) != 0)
            ::mkdir(dir.c_str(), 0755);

        bool exists = (::access(path.c_str(), F_OK) == 0);
        fp = std::fopen(path.c_str(), exists ? "a" : "w");
        if (!fp)
            throw std::runtime_error(("open " + path + " failed").c_str());
        if (!exists)
            std::fprintf(fp, "qid,shard_id,leaf_id,lb_eapca,centroid_dist\n");
        opened_path = path;
    }

    const uint32_t sid = (uint32_t)dump_cfg_.shard_id;
    const float cdist = index->centroid_distance(qvec, sid);

    std::vector<uint32_t> leaf_ids;
    std::function<void(Node *)> dfs = [&](Node *n) {
        if (!n)
            return;
        if (n->is_leaf)
            leaf_ids.push_back((uint32_t)n->id);
        else {
            dfs(n->left_child);
            dfs(n->right_child);
        }
    };
    dfs(index->first_node);

    for (uint32_t gid : leaf_ids) {
        float lb = index->compute_LB_EAPCA(qvec, gid);
        std::fprintf(fp, "%u,%u,%u,%.9g,%.9g\n", qid, sid, gid, lb, cdist);
    }
    std::fflush(fp);
}
