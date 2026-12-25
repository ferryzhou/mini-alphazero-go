#pragma once

#include "go_board.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <random>
#include <vector>
#include <algorithm>
#include <limits>

namespace azgo {

struct MCTSConfig {
    float c_init = 1.25f;
    float c_base = 19652.0f;
    float fpu_reduction = 0.2f;
    float dirichlet_alpha_scale = 10.83f;
    float dirichlet_eps = 0.25f;
    float forced_playout_k = 2.0f;
    float p_full = 0.25f;
    int full_sims = 128;
    int fast_sims = 24;
    int temp_drop_move = 12;
    float temp_high = 1.0f;
    float temp_low = 0.1f;
    int use_playout_cap = 1;
    int use_forced_playouts = 1;
    int use_fpu = 1;
    int use_dirichlet = 1;
};

struct Edge {
    int32_t child_idx; // -1 if not yet allocated
    int16_t action;
    int32_t N;
    float W;           // Sum of values from PARENT's to_play perspective
    float P;           // Prior probability
};

struct Node {
    int32_t edge_start;
    int16_t edge_count;
    int16_t total_visits;
    int32_t visits_i32; // Full int32 visit counter (sum of edge N)
    float nn_value;     // Value from THIS node's to_play perspective
    uint8_t expanded;
    uint8_t terminal;
    uint8_t in_flight;  // True while awaiting NN eval in batched SingleSearch
    float terminal_value; // From THIS node's to_play perspective
};

struct SearchPathStep {
    int32_t node_idx;
    int32_t edge_idx;
};

inline float compute_cpuct(int32_t parent_visits, const MCTSConfig& cfg) {
    return cfg.c_init + std::log((1.0f + static_cast<float>(parent_visits) + cfg.c_base) / cfg.c_base);
}

// Fast gamma(alpha, 1) sampler for Dirichlet noise
inline void sample_dirichlet(std::mt19937& rng, float alpha, int k, float* out) {
    if (k <= 0) return;
    if (k == 1) {
        out[0] = 1.0f;
        return;
    }
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        float g = gamma(rng);
        out[i] = g;
        sum += g;
    }
    if (sum > 1e-12f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < k; ++i) out[i] *= inv;
    } else {
        float inv = 1.0f / static_cast<float>(k);
        for (int i = 0; i < k; ++i) out[i] = inv;
    }
}

class MCTSTree {
public:
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<SearchPathStep> path_buf;
    std::vector<float> dir_buf;

    MCTSTree() {
        nodes.reserve(512);
        edges.reserve(8192);
        path_buf.reserve(128);
        dir_buf.reserve(MAX_CELLS + 1);
    }

    void reset() {
        nodes.clear();
        edges.clear();
        Node root{};
        root.edge_start = 0;
        root.edge_count = 0;
        root.total_visits = 0;
        root.visits_i32 = 0;
        root.nn_value = 0.0f;
        root.expanded = 0;
        root.terminal = 0;
        root.in_flight = 0;
        root.terminal_value = 0.0f;
        nodes.push_back(root);
    }

    int32_t alloc_node() {
        Node n{};
        n.edge_start = 0;
        n.edge_count = 0;
        n.total_visits = 0;
        n.visits_i32 = 0;
        n.nn_value = 0.0f;
        n.expanded = 0;
        n.terminal = 0;
        n.in_flight = 0;
        n.terminal_value = 0.0f;
        int32_t idx = static_cast<int32_t>(nodes.size());
        nodes.push_back(n);
        return idx;
    }

    // Select child edge index at `node_idx`.
    int32_t select_edge(
        int32_t node_idx,
        bool is_root,
        bool noisy_root,
        const MCTSConfig& cfg
    ) const {
        const Node& node = nodes[node_idx];
        const int32_t start = node.edge_start;
        const int32_t count = node.edge_count;

        // KataGo Forced Playouts at noisy root
        if (is_root && noisy_root && cfg.use_forced_playouts && node.visits_i32 > 0) {
            int32_t best_forced = -1;
            float best_deficit = 0.0f;
            float best_prior = -1.0f;
            const float n_root_f = static_cast<float>(node.visits_i32);
            for (int32_t i = 0; i < count; ++i) {
                const Edge& e = edges[start + i];
                if (e.N <= 0) continue;
                float n_forced = std::floor(std::sqrt(cfg.forced_playout_k * e.P * n_root_f));
                float deficit = n_forced - static_cast<float>(e.N);
                if (deficit > best_deficit || (deficit > 0.0f && deficit == best_deficit && e.P > best_prior)) {
                    best_deficit = deficit;
                    best_prior = e.P;
                    best_forced = start + i;
                }
            }
            if (best_forced >= 0) {
                return best_forced;
            }
        }

        const float c_puct = compute_cpuct(node.visits_i32, cfg);
        const float sqrt_n = std::sqrt(static_cast<float>(std::max(1, node.visits_i32)));

        // Compute FPU for unvisited children
        float fpu_q = 0.0f;
        if (cfg.use_fpu) {
            float visited_policy = 0.0f;
            for (int32_t i = 0; i < count; ++i) {
                if (edges[start + i].N > 0) visited_policy += edges[start + i].P;
            }
            float red = (is_root && noisy_root) ? 0.0f : cfg.fpu_reduction;
            fpu_q = node.nn_value - red * std::sqrt(std::max(0.0f, visited_policy));
        }

        int32_t best_edge = start;
        float best_score = -1e30f;
        for (int32_t i = 0; i < count; ++i) {
            const Edge& e = edges[start + i];
            float q = (e.N > 0) ? (e.W / static_cast<float>(e.N)) : fpu_q;
            float u = c_puct * e.P * sqrt_n / (1.0f + static_cast<float>(e.N));
            float score = q + u;
            if (score > best_score) {
                best_score = score;
                best_edge = start + i;
            }
        }
        return best_edge;
    }

    // Expand `node_idx` given policy logits (len num_actions), nn_value (from node.to_play perspective),
    // and current board state.
    void expand_node(
        int32_t node_idx,
        const GoBoard& board,
        const float* policy_logits,
        float nn_value,
        bool add_dirichlet,
        std::mt19937& rng,
        const MCTSConfig& cfg
    ) {
        if (nodes[node_idx].expanded) return;

        if (board.is_game_over()) {
            int8_t winner = board.compute_score_and_ownership(nullptr, nullptr, nullptr);
            float tv = 0.0f;
            if (winner == board.to_play) tv = 1.0f;
            else if (winner != 0) tv = -1.0f;
            nodes[node_idx].expanded = 1;
            nodes[node_idx].terminal = 1;
            nodes[node_idx].terminal_value = tv;
            nodes[node_idx].nn_value = tv;
            nodes[node_idx].in_flight = 0;
            return;
        }

        uint8_t legal[MAX_CELLS + 1];
        board.get_legal_mask(legal);
        const int num_actions = board.num_actions();

        float max_logit = -1e30f;
        int legal_count = 0;
        for (int a = 0; a < num_actions; ++a) {
            if (legal[a]) {
                ++legal_count;
                if (policy_logits[a] > max_logit) max_logit = policy_logits[a];
            }
        }

        int32_t start = static_cast<int32_t>(edges.size());
        float sum_exp = 0.0f;
        for (int a = 0; a < num_actions; ++a) {
            if (!legal[a]) continue;
            float p = std::exp(policy_logits[a] - max_logit);
            sum_exp += p;
            Edge e{};
            e.child_idx = -1;
            e.action = static_cast<int16_t>(a);
            e.N = 0;
            e.W = 0.0f;
            e.P = p;
            edges.push_back(e);
        }

        float inv_sum = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : (1.0f / static_cast<float>(std::max(1, legal_count)));
        for (int i = 0; i < legal_count; ++i) {
            edges[start + i].P *= inv_sum;
        }

        if (add_dirichlet && cfg.use_dirichlet && legal_count > 1) {
            float alpha = cfg.dirichlet_alpha_scale / static_cast<float>(legal_count);
            dir_buf.resize(static_cast<size_t>(legal_count));
            sample_dirichlet(rng, alpha, legal_count, dir_buf.data());
            float eps = cfg.dirichlet_eps;
            for (int i = 0; i < legal_count; ++i) {
                edges[start + i].P = (1.0f - eps) * edges[start + i].P + eps * dir_buf[i];
            }
        }

        nodes[node_idx].edge_start = start;
        nodes[node_idx].edge_count = static_cast<int16_t>(legal_count);
        nodes[node_idx].nn_value = nn_value;
        nodes[node_idx].expanded = 1;
        nodes[node_idx].terminal = 0;
        nodes[node_idx].in_flight = 0;
    }

    // Back up `leaf_value` (from leaf.to_play perspective) along `path`.
    // At each edge (parent -> child), negate v so edge.W is always from parent.to_play perspective.
    void backup(const std::vector<SearchPathStep>& path, float leaf_value) {
        float v = leaf_value;
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            v = -v;
            Edge& e = edges[path[i].edge_idx];
            e.W += v;
            e.N += 1;
            nodes[path[i].node_idx].visits_i32 += 1;
        }
    }

    // Compute normalized policy target vector (length num_actions) from root visits.
    // Applies KataGo policy target pruning if `noisy_root && cfg.use_forced_playouts`.
    void get_policy_target(int num_actions, bool noisy_root, const MCTSConfig& cfg, float* policy_out) const {
        std::memset(policy_out, 0, static_cast<size_t>(num_actions) * sizeof(float));
        const Node& root = nodes[0];
        const int32_t start = root.edge_start;
        const int32_t count = root.edge_count;
        if (count == 0) {
            policy_out[num_actions - 1] = 1.0f;
            return;
        }

        if (!(noisy_root && cfg.use_forced_playouts) || root.visits_i32 <= 0) {
            float sum = 0.0f;
            for (int32_t i = 0; i < count; ++i) {
                const Edge& e = edges[start + i];
                float v = static_cast<float>(e.N);
                policy_out[e.action] = v;
                sum += v;
            }
            if (sum > 0.0f) {
                float inv = 1.0f / sum;
                for (int32_t i = 0; i < count; ++i) policy_out[edges[start + i].action] *= inv;
            } else {
                for (int32_t i = 0; i < count; ++i) policy_out[edges[start + i].action] = edges[start + i].P;
            }
            return;
        }

        // KataGo Policy Target Pruning
        const float c_puct = compute_cpuct(root.visits_i32, cfg);
        const float sqrt_n = std::sqrt(static_cast<float>(std::max(1, root.visits_i32)));
        const float n_root_f = static_cast<float>(root.visits_i32);

        // Find c_star: child with most visits (tie-break by highest Q + U)
        int32_t star_i = 0;
        int32_t max_n = -1;
        float star_puct = -1e30f;
        for (int32_t i = 0; i < count; ++i) {
            const Edge& e = edges[start + i];
            float q = (e.N > 0) ? (e.W / static_cast<float>(e.N)) : root.nn_value;
            float u = c_puct * e.P * sqrt_n / (1.0f + static_cast<float>(e.N));
            float puct_val = q + u;
            if (e.N > max_n || (e.N == max_n && puct_val > star_puct)) {
                max_n = e.N;
                star_i = i;
                star_puct = puct_val;
            }
        }

        float sum_adj = 0.0f;
        for (int32_t i = 0; i < count; ++i) {
            const Edge& e = edges[start + i];
            if (e.N <= 0) continue;
            int32_t n_adj = e.N;
            if (i != star_i) {
                int32_t n_forced = static_cast<int32_t>(
                    std::floor(std::sqrt(cfg.forced_playout_k * e.P * n_root_f))
                );
                float q_c = e.W / static_cast<float>(e.N);
                int32_t subtracted = 0;
                while (subtracted < n_forced && n_adj > 0) {
                    int32_t cand = n_adj - 1;
                    float u_cand = c_puct * e.P * sqrt_n / (1.0f + static_cast<float>(cand));
                    if (q_c + u_cand <= star_puct) {
                        n_adj = cand;
                        ++subtracted;
                    } else {
                        break;
                    }
                }
                // Prune noisy single-visit outliers if forced playout threshold >= 1
                if (n_adj == 1 && n_forced >= 1) {
                    n_adj = 0;
                }
            }
            policy_out[e.action] = static_cast<float>(n_adj);
            sum_adj += static_cast<float>(n_adj);
        }

        if (sum_adj > 0.0f) {
            float inv = 1.0f / sum_adj;
            for (int32_t i = 0; i < count; ++i) policy_out[edges[start + i].action] *= inv;
        } else {
            // Fallback to raw visit counts
            float sum = 0.0f;
            for (int32_t i = 0; i < count; ++i) {
                const Edge& e = edges[start + i];
                policy_out[e.action] = static_cast<float>(e.N);
                sum += static_cast<float>(e.N);
            }
            if (sum > 0.0f) {
                float inv = 1.0f / sum;
                for (int32_t i = 0; i < count; ++i) policy_out[edges[start + i].action] *= inv;
            }
        }
    }

    int select_move_from_policy(const float* policy, int num_actions, float temperature, std::mt19937& rng) const {
        if (temperature <= 1e-3f) {
            int best = 0;
            float best_p = -1.0f;
            for (int a = 0; a < num_actions; ++a) {
                if (policy[a] > best_p) {
                    best_p = policy[a];
                    best = a;
                }
            }
            return best;
        }

        std::vector<float> probs(static_cast<size_t>(num_actions), 0.0f);
        float max_log = -1e30f;
        float inv_t = 1.0f / temperature;
        for (int a = 0; a < num_actions; ++a) {
            if (policy[a] > 0.0f) {
                float lp = std::log(policy[a]) * inv_t;
                probs[a] = lp;
                if (lp > max_log) max_log = lp;
            }
        }
        float sum = 0.0f;
        for (int a = 0; a < num_actions; ++a) {
            if (policy[a] > 0.0f) {
                probs[a] = std::exp(probs[a] - max_log);
                sum += probs[a];
            }
        }
        if (sum <= 0.0f) return num_actions - 1;
        std::uniform_real_distribution<float> uni(0.0f, sum);
        float r = uni(rng);
        float acc = 0.0f;
        int last_nz = num_actions - 1;
        for (int a = 0; a < num_actions; ++a) {
            if (probs[a] > 0.0f) {
                last_nz = a;
                acc += probs[a];
                if (acc >= r) return a;
            }
        }
        return last_nz;
    }

    // Best move from root visits (used in Arena / eval).
    int best_visit_move() const {
        const Node& root = nodes[0];
        int32_t start = root.edge_start;
        int32_t count = root.edge_count;
        if (count == 0) return -1;
        int32_t best_n = -1;
        float best_q = -1e30f;
        int best_act = edges[start].action;
        for (int32_t i = 0; i < count; ++i) {
            const Edge& e = edges[start + i];
            float q = (e.N > 0) ? (e.W / static_cast<float>(e.N)) : -1e30f;
            if (e.N > best_n || (e.N == best_n && q > best_q)) {
                best_n = e.N;
                best_q = q;
                best_act = e.action;
            }
        }
        return best_act;
    }

    // Root value estimate from root.to_play's perspective.
    float root_q() const {
        const Node& root = nodes[0];
        if (root.visits_i32 <= 0) return root.nn_value;
        float w_sum = 0.0f;
        int32_t n_sum = 0;
        for (int32_t i = 0; i < root.edge_count; ++i) {
            const Edge& e = edges[root.edge_start + i];
            w_sum += e.W;
            n_sum += e.N;
        }
        return (n_sum > 0) ? (w_sum / static_cast<float>(n_sum)) : root.nn_value;
    }
};

struct PendingSample {
    std::vector<float> features;
    std::vector<float> policy;
    int8_t player_color;
};

struct CompletedSample {
    std::vector<float> features;
    std::vector<float> policy;
    float value;
    std::vector<int8_t> ownership; // From current player's perspective (+1 self, -1 opp)
    float score;                   // Score diff from current player's perspective / (N*N)
};

struct SelfPlayGame {
    GoBoard board;
    MCTSTree tree;
    int sims_done = 0;
    int sims_target = 0;
    bool is_full_cap = false;
    bool awaiting_eval = false;
    int32_t pending_node = 0;
    GoBoard pending_board;
    std::vector<SearchPathStep> pending_path;
    std::vector<PendingSample> history;
};

class BatchedSelfPlay {
public:
    int board_size;
    int num_cells;
    int num_actions;
    int batch_games;
    float komi;
    MCTSConfig cfg;
    std::mt19937 rng;

    std::vector<SelfPlayGame> games;
    std::vector<int> eval_game_indices;
    std::deque<CompletedSample> ready_samples;

    int64_t total_games_finished = 0;
    int64_t total_black_wins = 0;
    int64_t total_white_wins = 0;
    int64_t total_draws = 0;
    int64_t total_evals = 0;
    int64_t total_moves = 0;
    int64_t total_samples_generated = 0;

    BatchedSelfPlay(int n, float komi_val, int b_games, const MCTSConfig& config, uint32_t seed)
        : board_size(n),
          num_cells(n * n),
          num_actions(n * n + 1),
          batch_games(b_games),
          komi(komi_val),
          cfg(config),
          rng(seed) {
        games.resize(static_cast<size_t>(batch_games));
        eval_game_indices.reserve(static_cast<size_t>(batch_games));
        for (int i = 0; i < batch_games; ++i) {
            start_new_game(games[i]);
        }
    }

    void start_new_game(SelfPlayGame& g) {
        g.board.reset(board_size, komi);
        g.history.clear();
        prepare_next_move(g);
    }

    void prepare_next_move(SelfPlayGame& g) {
        g.tree.reset();
        g.sims_done = 0;
        g.awaiting_eval = false;
        g.pending_path.clear();
        if (cfg.use_playout_cap) {
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            g.is_full_cap = (uni(rng) < cfg.p_full);
            g.sims_target = g.is_full_cap ? cfg.full_sims : cfg.fast_sims;
        } else {
            g.is_full_cap = true;
            g.sims_target = cfg.full_sims;
        }
    }

    // Advance every game until it needs an NN eval (writes features into features_out).
    // Returns K = number of leaves queued for NN evaluation.
    int step_until_eval(float* features_out) {
        eval_game_indices.clear();
        const int feat_size = NUM_FEATURE_PLANES * num_cells;
        int k = 0;

        for (int gi = 0; gi < batch_games; ++gi) {
            SelfPlayGame& g = games[gi];
            // Loop while hitting terminal nodes immediately, bounded so we never hang
            int guard = 0;
            while (!g.awaiting_eval && guard < g.sims_target + 4) {
                ++guard;
                if (g.board.is_game_over()) {
                    finalize_game(g);
                    start_new_game(g);
                    continue;
                }
                if (g.sims_done >= g.sims_target) {
                    commit_move(g);
                    continue;
                }

                // Descend tree
                g.pending_path.clear();
                g.pending_board = g.board;
                int32_t cur = 0;
                bool hit_terminal = false;
                while (g.tree.nodes[cur].expanded) {
                    if (g.tree.nodes[cur].terminal) {
                        float tv = g.tree.nodes[cur].terminal_value;
                        g.tree.backup(g.pending_path, tv);
                        g.sims_done += 1;
                        hit_terminal = true;
                        break;
                    }
                    int32_t e_idx = g.tree.select_edge(cur, cur == 0, g.is_full_cap, cfg);
                    Edge& e = g.tree.edges[e_idx];
                    g.pending_board.play(e.action);
                    if (e.child_idx < 0) {
                        int32_t child = g.tree.alloc_node();
                        // Re-fetch reference in case vector reallocated
                        g.tree.edges[e_idx].child_idx = child;
                    }
                    g.pending_path.push_back({cur, e_idx});
                    cur = g.tree.edges[e_idx].child_idx;
                }

                if (hit_terminal) {
                    if (g.sims_done >= g.sims_target) {
                        commit_move(g);
                    }
                    continue;
                }

                // Reached unexpanded node `cur`
                if (g.pending_board.is_game_over()) {
                    int8_t winner = g.pending_board.compute_score_and_ownership(nullptr, nullptr, nullptr);
                    float tv = 0.0f;
                    if (winner == g.pending_board.to_play) tv = 1.0f;
                    else if (winner != 0) tv = -1.0f;
                    Node& nd = g.tree.nodes[cur];
                    nd.expanded = 1;
                    nd.terminal = 1;
                    nd.terminal_value = tv;
                    nd.nn_value = tv;
                    g.tree.backup(g.pending_path, tv);
                    g.sims_done += 1;
                    if (g.sims_done >= g.sims_target) {
                        commit_move(g);
                    }
                    continue;
                }

                // Needs NN eval
                g.awaiting_eval = true;
                g.pending_node = cur;
                g.pending_board.extract_features(features_out + static_cast<size_t>(k) * feat_size);
                eval_game_indices.push_back(gi);
                ++k;
                break;
            }
        }
        total_evals += k;
        return k;
    }

    void apply_evals(const float* policy_logits, const float* values, int k) {
        for (int i = 0; i < k; ++i) {
            int gi = eval_game_indices[i];
            SelfPlayGame& g = games[gi];
            const float* logits = policy_logits + static_cast<size_t>(i) * num_actions;
            float val = values[i];

            bool add_dir = (g.pending_node == 0) && g.is_full_cap;
            g.tree.expand_node(g.pending_node, g.pending_board, logits, val, add_dir, rng, cfg);
            g.tree.backup(g.pending_path, val);
            g.sims_done += 1;
            g.awaiting_eval = false;

            if (g.sims_done >= g.sims_target) {
                commit_move(g);
            }
        }
    }

    void commit_move(SelfPlayGame& g) {
        std::vector<float> policy(static_cast<size_t>(num_actions), 0.0f);
        g.tree.get_policy_target(num_actions, g.is_full_cap, cfg, policy.data());

        if (g.is_full_cap) {
            PendingSample ps;
            ps.features.resize(static_cast<size_t>(NUM_FEATURE_PLANES * num_cells));
            g.board.extract_features(ps.features.data());
            ps.policy = policy;
            ps.player_color = g.board.to_play;
            g.history.push_back(std::move(ps));
        }

        float temp = (g.board.move_count < cfg.temp_drop_move) ? cfg.temp_high : cfg.temp_low;
        int move = g.tree.select_move_from_policy(policy.data(), num_actions, temp, rng);
        if (!g.board.play(move)) {
            g.board.play(g.board.pass_action());
        }
        ++total_moves;

        if (g.board.is_game_over()) {
            finalize_game(g);
            start_new_game(g);
        } else {
            prepare_next_move(g);
        }
    }

    void finalize_game(SelfPlayGame& g) {
        std::vector<int8_t> own_black(static_cast<size_t>(num_cells), 0);
        float b_score = 0.0f, w_score = 0.0f;
        int8_t winner = g.board.compute_score_and_ownership(own_black.data(), &b_score, &w_score);
        float score_diff_black = b_score - w_score;
        float inv_area = 1.0f / static_cast<float>(num_cells);

        ++total_games_finished;
        if (winner == BLACK) ++total_black_wins;
        else if (winner == WHITE) ++total_white_wins;
        else ++total_draws;

        for (auto& ps : g.history) {
            CompletedSample cs;
            cs.features = std::move(ps.features);
            cs.policy = std::move(ps.policy);
            if (winner == 0) cs.value = 0.0f;
            else cs.value = (winner == ps.player_color) ? 1.0f : -1.0f;

            float sign = (ps.player_color == BLACK) ? 1.0f : -1.0f;
            cs.score = score_diff_black * sign * inv_area;
            cs.ownership.resize(static_cast<size_t>(num_cells));
            int8_t osign = (ps.player_color == BLACK) ? 1 : -1;
            for (int i = 0; i < num_cells; ++i) {
                cs.ownership[i] = static_cast<int8_t>(own_black[i] * osign);
            }
            ready_samples.push_back(std::move(cs));
            ++total_samples_generated;
        }
        g.history.clear();
    }

    int num_ready_samples() const {
        return static_cast<int>(ready_samples.size());
    }

    int pop_samples(
        int max_count,
        float* features_out,
        float* policy_out,
        float* value_out,
        int8_t* ownership_out,
        float* score_out
    ) {
        int n = std::min(max_count, static_cast<int>(ready_samples.size()));
        const int feat_size = NUM_FEATURE_PLANES * num_cells;
        for (int i = 0; i < n; ++i) {
            CompletedSample& cs = ready_samples.front();
            std::memcpy(features_out + static_cast<size_t>(i) * feat_size, cs.features.data(), static_cast<size_t>(feat_size) * sizeof(float));
            std::memcpy(policy_out + static_cast<size_t>(i) * num_actions, cs.policy.data(), static_cast<size_t>(num_actions) * sizeof(float));
            value_out[i] = cs.value;
            std::memcpy(ownership_out + static_cast<size_t>(i) * num_cells, cs.ownership.data(), static_cast<size_t>(num_cells) * sizeof(int8_t));
            score_out[i] = cs.score;
            ready_samples.pop_front();
        }
        return n;
    }
};

// Single-position batched MCTS search with virtual loss (for GTP, interactive play, eval).
class SingleSearch {
public:
    GoBoard root_board;
    MCTSTree tree;
    MCTSConfig cfg;
    std::mt19937 rng;

    struct PendingLeaf {
        int32_t node_idx;
        GoBoard board;
        std::vector<SearchPathStep> path;
    };
    std::vector<PendingLeaf> pending;
    float virtual_loss = 1.0f;

    explicit SingleSearch(const MCTSConfig& config, uint32_t seed = 42)
        : cfg(config), rng(seed) {}

    void init(const GoBoard& board) {
        root_board = board;
        tree.reset();
        pending.clear();
    }

    // Collect up to `batch_size` unexpanded leaf nodes for batched NN evaluation.
    int step_batch(int batch_size, float* features_out) {
        pending.clear();
        const int nc = root_board.num_cells;
        const int feat_size = NUM_FEATURE_PLANES * nc;
        int k = 0;

        if (root_board.is_game_over()) return 0;

        for (int attempt = 0; attempt < batch_size * 2 && k < batch_size; ++attempt) {
            std::vector<SearchPathStep> path;
            GoBoard cur_board = root_board;
            int32_t cur = 0;
            bool hit_in_flight = false;
            bool hit_terminal = false;

            while (tree.nodes[cur].expanded) {
                if (tree.nodes[cur].terminal) {
                    float tv = tree.nodes[cur].terminal_value;
                    tree.backup(path, tv);
                    hit_terminal = true;
                    break;
                }
                int32_t e_idx = tree.select_edge(cur, cur == 0, false, cfg);
                Edge& e = tree.edges[e_idx];
                cur_board.play(e.action);
                if (e.child_idx < 0) {
                    int32_t child = tree.alloc_node();
                    tree.edges[e_idx].child_idx = child;
                }
                // Apply virtual loss
                tree.edges[e_idx].N += 1;
                tree.edges[e_idx].W -= virtual_loss;
                tree.nodes[cur].visits_i32 += 1;
                path.push_back({cur, e_idx});
                cur = tree.edges[e_idx].child_idx;

                if (tree.nodes[cur].in_flight) {
                    hit_in_flight = true;
                    break;
                }
            }

            if (hit_terminal) {
                // Undo virtual loss? Wait: if terminal was hit, we applied VL along path AND
                // backed up tv! So undo VL along path so net effect is 1 real backup.
                for (auto& st : path) {
                    tree.edges[st.edge_idx].N -= 1;
                    tree.edges[st.edge_idx].W += virtual_loss;
                    tree.nodes[st.node_idx].visits_i32 -= 1;
                }
                continue;
            }

            if (hit_in_flight) {
                // Undo virtual loss and skip (don't double-queue)
                for (auto& st : path) {
                    tree.edges[st.edge_idx].N -= 1;
                    tree.edges[st.edge_idx].W += virtual_loss;
                    tree.nodes[st.node_idx].visits_i32 -= 1;
                }
                continue;
            }

            if (cur_board.is_game_over()) {
                // Undo virtual loss, expand terminal, do real backup
                for (auto& st : path) {
                    tree.edges[st.edge_idx].N -= 1;
                    tree.edges[st.edge_idx].W += virtual_loss;
                    tree.nodes[st.node_idx].visits_i32 -= 1;
                }
                int8_t winner = cur_board.compute_score_and_ownership(nullptr, nullptr, nullptr);
                float tv = 0.0f;
                if (winner == cur_board.to_play) tv = 1.0f;
                else if (winner != 0) tv = -1.0f;
                Node& nd = tree.nodes[cur];
                nd.expanded = 1;
                nd.terminal = 1;
                nd.terminal_value = tv;
                nd.nn_value = tv;
                tree.backup(path, tv);
                continue;
            }

            tree.nodes[cur].in_flight = 1;
            cur_board.extract_features(features_out + static_cast<size_t>(k) * feat_size);
            pending.push_back({cur, cur_board, std::move(path)});
            ++k;

            // If root isn't expanded yet, stop batch at 1 so root gets expanded first
            if (cur == 0) break;
        }
        return k;
    }

    void apply_batch(const float* policy_logits, const float* values, int k) {
        const int num_actions = root_board.num_actions();
        for (int i = 0; i < k; ++i) {
            PendingLeaf& pl = pending[i];
            // Undo virtual loss along path
            for (auto& st : pl.path) {
                tree.edges[st.edge_idx].N -= 1;
                tree.edges[st.edge_idx].W += virtual_loss;
                tree.nodes[st.node_idx].visits_i32 -= 1;
            }
            const float* logits = policy_logits + static_cast<size_t>(i) * num_actions;
            float val = values[i];
            tree.expand_node(pl.node_idx, pl.board, logits, val, false, rng, cfg);
            tree.backup(pl.path, val);
        }
        pending.clear();
    }

    int best_move() const {
        return tree.best_visit_move();
    }

    void get_root_stats(float* visits_out, float* q_out, float* prior_out) const {
        const int num_actions = root_board.num_actions();
        std::memset(visits_out, 0, static_cast<size_t>(num_actions) * sizeof(float));
        std::memset(q_out, 0, static_cast<size_t>(num_actions) * sizeof(float));
        std::memset(prior_out, 0, static_cast<size_t>(num_actions) * sizeof(float));
        const Node& root = tree.nodes[0];
        for (int32_t i = 0; i < root.edge_count; ++i) {
            const Edge& e = tree.edges[root.edge_start + i];
            visits_out[e.action] = static_cast<float>(e.N);
            q_out[e.action] = (e.N > 0) ? (e.W / static_cast<float>(e.N)) : root.nn_value;
            prior_out[e.action] = e.P;
        }
    }

    float root_value() const {
        return tree.root_q();
    }
};

// Parallel Arena matching Model A (slot 0) vs Model B (slot 1) with balanced colors.
class BatchedArena {
public:
    struct ArenaGame {
        GoBoard board;
        MCTSTree tree;
        int model_for_black; // 0 = A, 1 = B
        int sims_done = 0;
        int sims_target = 64;
        bool awaiting_eval = false;
        int active_model = 0;
        int32_t pending_node = 0;
        GoBoard pending_board;
        std::vector<SearchPathStep> pending_path;
        bool active = true;
    };

    int board_size;
    int num_cells;
    int num_actions;
    int total_games;
    int batch_games;
    int sims_a;
    int sims_b;
    float komi;
    MCTSConfig cfg;
    std::mt19937 rng;

    std::vector<ArenaGame> games;
    std::vector<int> eval_idx_a;
    std::vector<int> eval_idx_b;
    int next_game_id = 0;

    int wins_a = 0;
    int losses_a = 0;
    int draws = 0;
    int a_black_wins = 0;
    int a_white_wins = 0;
    int finished_games = 0;

    BatchedArena(int n, float komi_val, int num_games, int b_games, int s_a, int s_b, const MCTSConfig& config, uint32_t seed)
        : board_size(n),
          num_cells(n * n),
          num_actions(n * n + 1),
          total_games(num_games),
          batch_games(std::min(b_games, num_games)),
          sims_a(s_a),
          sims_b(s_b),
          komi(komi_val),
          cfg(config),
          rng(seed) {
        games.resize(static_cast<size_t>(batch_games));
        eval_idx_a.reserve(static_cast<size_t>(batch_games));
        eval_idx_b.reserve(static_cast<size_t>(batch_games));
        for (int i = 0; i < batch_games; ++i) {
            assign_game(games[i]);
        }
    }

    void assign_game(ArenaGame& g) {
        if (next_game_id >= total_games) {
            g.active = false;
            g.awaiting_eval = false;
            return;
        }
        g.active = true;
        g.model_for_black = (next_game_id % 2 == 0) ? 0 : 1;
        ++next_game_id;
        g.board.reset(board_size, komi);
        prepare_move(g);
    }

    int current_model(const ArenaGame& g) const {
        return (g.board.to_play == BLACK) ? g.model_for_black : (1 - g.model_for_black);
    }

    void prepare_move(ArenaGame& g) {
        g.tree.reset();
        g.sims_done = 0;
        g.active_model = current_model(g);
        g.sims_target = (g.active_model == 0) ? sims_a : sims_b;
        g.awaiting_eval = false;
        g.pending_path.clear();
    }

    void commit_move(ArenaGame& g) {
        int move = g.tree.best_visit_move();
        if (move < 0 || !g.board.play(move)) {
            g.board.play(g.board.pass_action());
        }
        if (g.board.is_game_over()) {
            int8_t winner = g.board.compute_score_and_ownership(nullptr, nullptr, nullptr);
            ++finished_games;
            if (winner == 0) {
                ++draws;
            } else {
                int winner_model = (winner == BLACK) ? g.model_for_black : (1 - g.model_for_black);
                if (winner_model == 0) {
                    ++wins_a;
                    if (winner == BLACK) ++a_black_wins;
                    else ++a_white_wins;
                } else {
                    ++losses_a;
                }
            }
            assign_game(g);
        } else {
            prepare_move(g);
        }
    }

    void step(float* feat_a, int* k_a_out, float* feat_b, int* k_b_out) {
        eval_idx_a.clear();
        eval_idx_b.clear();
        const int feat_size = NUM_FEATURE_PLANES * num_cells;
        int ka = 0, kb = 0;

        for (int gi = 0; gi < batch_games; ++gi) {
            ArenaGame& g = games[gi];
            if (!g.active) continue;
            int guard = 0;
            while (g.active && !g.awaiting_eval && guard < g.sims_target + 4) {
                ++guard;
                if (g.board.is_game_over()) {
                    commit_move(g);
                    continue;
                }
                if (g.sims_done >= g.sims_target) {
                    commit_move(g);
                    continue;
                }

                g.pending_path.clear();
                g.pending_board = g.board;
                int32_t cur = 0;
                bool hit_terminal = false;
                while (g.tree.nodes[cur].expanded) {
                    if (g.tree.nodes[cur].terminal) {
                        g.tree.backup(g.pending_path, g.tree.nodes[cur].terminal_value);
                        g.sims_done += 1;
                        hit_terminal = true;
                        break;
                    }
                    int32_t e_idx = g.tree.select_edge(cur, cur == 0, false, cfg);
                    Edge& e = g.tree.edges[e_idx];
                    g.pending_board.play(e.action);
                    if (e.child_idx < 0) {
                        int32_t child = g.tree.alloc_node();
                        g.tree.edges[e_idx].child_idx = child;
                    }
                    g.pending_path.push_back({cur, e_idx});
                    cur = g.tree.edges[e_idx].child_idx;
                }
                if (hit_terminal) {
                    if (g.sims_done >= g.sims_target) commit_move(g);
                    continue;
                }
                if (g.pending_board.is_game_over()) {
                    int8_t winner = g.pending_board.compute_score_and_ownership(nullptr, nullptr, nullptr);
                    float tv = (winner == 0) ? 0.0f : ((winner == g.pending_board.to_play) ? 1.0f : -1.0f);
                    Node& nd = g.tree.nodes[cur];
                    nd.expanded = 1;
                    nd.terminal = 1;
                    nd.terminal_value = tv;
                    nd.nn_value = tv;
                    g.tree.backup(g.pending_path, tv);
                    g.sims_done += 1;
                    if (g.sims_done >= g.sims_target) commit_move(g);
                    continue;
                }

                g.awaiting_eval = true;
                g.pending_node = cur;
                if (g.active_model == 0) {
                    g.pending_board.extract_features(feat_a + static_cast<size_t>(ka) * feat_size);
                    eval_idx_a.push_back(gi);
                    ++ka;
                } else {
                    g.pending_board.extract_features(feat_b + static_cast<size_t>(kb) * feat_size);
                    eval_idx_b.push_back(gi);
                    ++kb;
                }
                break;
            }
        }
        *k_a_out = ka;
        *k_b_out = kb;
    }

    void apply_evals(int model_id, const float* policy_logits, const float* values, int k) {
        const auto& idx_list = (model_id == 0) ? eval_idx_a : eval_idx_b;
        for (int i = 0; i < k; ++i) {
            ArenaGame& g = games[idx_list[i]];
            const float* logits = policy_logits + static_cast<size_t>(i) * num_actions;
            float val = values[i];
            g.tree.expand_node(g.pending_node, g.pending_board, logits, val, false, rng, cfg);
            g.tree.backup(g.pending_path, val);
            g.sims_done += 1;
            g.awaiting_eval = false;
            if (g.sims_done >= g.sims_target) {
                commit_move(g);
            }
        }
    }

    bool done() const {
        return finished_games >= total_games;
    }
};

// Pure UCT MCTS baseline with random rollouts (eye-preserving) for benchmarking.
inline bool is_simple_eye(const GoBoard& b, int pos, int8_t color) {
    if (b.board[pos] != EMPTY) return false;
    const NeighborTable& nt = get_neighbors(b.board_size);
    const uint8_t nc = nt.count[pos];
    for (uint8_t k = 0; k < nc; ++k) {
        if (b.board[nt.nb[pos][k]] != color) return false;
    }
    // Check diagonals
    int r = pos / b.board_size;
    int c = pos % b.board_size;
    int opp = opponent(color);
    int diag_opp = 0;
    int diag_total = 0;
    for (int dr = -1; dr <= 1; dr += 2) {
        for (int dc = -1; dc <= 1; dc += 2) {
            int nr = r + dr, nc_pos = c + dc;
            if (nr >= 0 && nr < b.board_size && nc_pos >= 0 && nc_pos < b.board_size) {
                ++diag_total;
                if (b.board[nr * b.board_size + nc_pos] == opp) ++diag_opp;
            }
        }
    }
    if (diag_total == 4) return diag_opp <= 1;
    return diag_opp == 0;
}

inline int pure_mcts_select_move(const GoBoard& root_board, int num_sims, uint32_t seed) {
    if (root_board.is_game_over()) return root_board.pass_action();
    std::mt19937 rng(seed);
    MCTSConfig cfg;
    cfg.c_init = 1.414f;
    cfg.c_base = 1e9f;
    cfg.use_fpu = 0;
    cfg.use_forced_playouts = 0;
    cfg.use_dirichlet = 0;

    struct UCTNode {
        int32_t parent;
        int16_t action;
        int32_t visits;
        float wins; // From parent's to_play perspective
        std::vector<int32_t> children;
        std::vector<int16_t> untried;
    };

    auto get_untried = [&](const GoBoard& b) -> std::vector<int16_t> {
        std::vector<int16_t> out;
        if (b.is_game_over()) return out;
        for (int a = 0; a < b.num_cells; ++a) {
            if (b.is_legal(a) && !is_simple_eye(b, a, b.to_play)) {
                out.push_back(static_cast<int16_t>(a));
            }
        }
        out.push_back(static_cast<int16_t>(b.pass_action()));
        return out;
    };

    std::vector<UCTNode> nodes;
    nodes.reserve(static_cast<size_t>(num_sims + 16));
    nodes.push_back({-1, -1, 0, 0.0f, {}, get_untried(root_board)});

    int16_t cand[MAX_CELLS];

    for (int sim = 0; sim < num_sims; ++sim) {
        int32_t cur = 0;
        GoBoard b = root_board;

        // Selection
        while (nodes[cur].untried.empty() && !nodes[cur].children.empty() && !b.is_game_over()) {
            float log_n = std::log(static_cast<float>(std::max(1, nodes[cur].visits)));
            int32_t best_c = nodes[cur].children[0];
            float best_uct = -1e30f;
            for (int32_t c_idx : nodes[cur].children) {
                const UCTNode& ch = nodes[c_idx];
                float q = (ch.visits > 0) ? (ch.wins / static_cast<float>(ch.visits)) : 0.5f;
                float u = 1.414f * std::sqrt(log_n / static_cast<float>(std::max(1, ch.visits)));
                if (q + u > best_uct) {
                    best_uct = q + u;
                    best_c = c_idx;
                }
            }
            cur = best_c;
            b.play(nodes[cur].action);
        }

        // Expansion
        if (!nodes[cur].untried.empty() && !b.is_game_over()) {
            std::uniform_int_distribution<size_t> pick(0, nodes[cur].untried.size() - 1);
            size_t idx = pick(rng);
            int16_t act = nodes[cur].untried[idx];
            nodes[cur].untried[idx] = nodes[cur].untried.back();
            nodes[cur].untried.pop_back();
            b.play(act);
            int32_t child_idx = static_cast<int32_t>(nodes.size());
            nodes.push_back({cur, act, 0, 0.0f, {}, get_untried(b)});
            nodes[cur].children.push_back(child_idx);
            cur = child_idx;
        }

        // Random eye-preserving rollout
        int rollout_cap = b.num_cells * 2;
        int steps = 0;
        while (!b.is_game_over() && steps < rollout_cap) {
            ++steps;
            int n_cand = 0;
            for (int a = 0; a < b.num_cells; ++a) {
                if (b.board[a] == EMPTY && a != b.simple_ko && !is_simple_eye(b, a, b.to_play)) {
                    cand[n_cand++] = static_cast<int16_t>(a);
                }
            }
            bool played = false;
            // Try random candidates
            while (n_cand > 0) {
                std::uniform_int_distribution<int> pick(0, n_cand - 1);
                int r = pick(rng);
                int16_t a = cand[r];
                cand[r] = cand[--n_cand];
                if (b.play(a)) {
                    played = true;
                    break;
                }
            }
            if (!played) {
                b.play(b.pass_action());
            }
        }

        int8_t winner = b.compute_score_and_ownership(nullptr, nullptr, nullptr);
        // Backprop: node.wins is from parent.to_play perspective
        // Start at `cur` where `b.to_play` is the player to move after `cur.action`.
        // So parent of `cur` played `cur.action` and has color `opponent(b.to_play)`.
        int8_t cur_player_to_move = b.to_play;
        while (cur >= 0) {
            nodes[cur].visits += 1;
            if (nodes[cur].parent >= 0) {
                int8_t parent_color = opponent(cur_player_to_move);
                if (winner == parent_color) nodes[cur].wins += 1.0f;
                else if (winner == 0) nodes[cur].wins += 0.5f;
            }
            cur_player_to_move = opponent(cur_player_to_move);
            cur = nodes[cur].parent;
        }
    }

    if (nodes[0].children.empty()) return root_board.pass_action();
    int32_t best_visits = -1;
    int best_act = root_board.pass_action();
    for (int32_t c_idx : nodes[0].children) {
        if (nodes[c_idx].visits > best_visits) {
            best_visits = nodes[c_idx].visits;
            best_act = nodes[c_idx].action;
        }
    }
    return best_act;
}

} // namespace azgo
