#include "go_board.hpp"
#include "mcts.hpp"
#include <cstdint>
#include <cstring>

using namespace azgo;

extern "C" {

// ==================== GoBoard C API ====================

GoBoard* board_create(int board_size, float komi, int max_moves) {
    return new GoBoard(board_size, komi, max_moves);
}

void board_destroy(GoBoard* b) {
    delete b;
}

GoBoard* board_clone(const GoBoard* b) {
    return new GoBoard(*b);
}

void board_reset(GoBoard* b, int board_size, float komi, int max_moves) {
    b->reset(board_size, komi, max_moves);
}

int board_is_legal(const GoBoard* b, int action) {
    return b->is_legal(action) ? 1 : 0;
}

int board_play(GoBoard* b, int action) {
    return b->play(action) ? 1 : 0;
}

void board_get_legal_mask(const GoBoard* b, uint8_t* mask_out) {
    b->get_legal_mask(mask_out);
}

void board_extract_features(const GoBoard* b, float* features_out) {
    b->extract_features(features_out);
}

void board_get_grid(const GoBoard* b, int8_t* grid_out) {
    std::memcpy(grid_out, b->board, static_cast<size_t>(b->num_cells));
}

int board_to_play(const GoBoard* b) {
    return b->to_play;
}

int board_move_count(const GoBoard* b) {
    return b->move_count;
}

int board_simple_ko(const GoBoard* b) {
    return b->simple_ko;
}

int board_consecutive_passes(const GoBoard* b) {
    return b->consecutive_passes;
}

int board_is_game_over(const GoBoard* b) {
    return b->is_game_over() ? 1 : 0;
}

int board_size(const GoBoard* b) {
    return b->board_size;
}

float board_komi(const GoBoard* b) {
    return b->komi;
}

uint64_t board_hash(const GoBoard* b) {
    return b->board_hash;
}

int board_compute_score(
    const GoBoard* b,
    int8_t* ownership_out,
    float* black_score_out,
    float* white_score_out
) {
    return b->compute_score_and_ownership(ownership_out, black_score_out, white_score_out);
}

void board_set_state(
    GoBoard* b,
    const int8_t* grid,
    int to_play,
    int simple_ko,
    int consecutive_passes,
    int move_count
) {
    const ZobristTable& zt = get_zobrist();
    b->board_hash = 0ULL;
    for (int i = 0; i < b->num_cells; ++i) {
        b->board[i] = grid[i];
        if (grid[i] == BLACK || grid[i] == WHITE) {
            b->board_hash ^= zt.keys[grid[i]][i];
        }
    }
    b->hash_history[0] = b->board_hash;
    b->hash_count = 1;
    b->to_play = static_cast<int8_t>(to_play);
    b->simple_ko = static_cast<int16_t>(simple_ko);
    b->consecutive_passes = static_cast<uint8_t>(consecutive_passes);
    b->move_count = static_cast<int16_t>(move_count);
    b->game_over = (consecutive_passes >= 2 || move_count >= b->max_moves) ? 1 : 0;
    for (int i = 0; i < 4; ++i) b->last_moves[i] = -1;
}

// ==================== Pure MCTS Baseline ====================

int pure_mcts_move(const GoBoard* b, int num_sims, uint32_t seed) {
    return pure_mcts_select_move(*b, num_sims, seed);
}

// ==================== BatchedSelfPlay C API ====================

BatchedSelfPlay* selfplay_create(
    int board_size,
    float komi,
    int batch_games,
    const MCTSConfig* cfg,
    uint32_t seed
) {
    return new BatchedSelfPlay(board_size, komi, batch_games, *cfg, seed);
}

void selfplay_destroy(BatchedSelfPlay* sp) {
    delete sp;
}

int selfplay_step(BatchedSelfPlay* sp, float* features_out) {
    return sp->step_until_eval(features_out);
}

void selfplay_apply_evals(BatchedSelfPlay* sp, const float* policy_logits, const float* values, int k) {
    sp->apply_evals(policy_logits, values, k);
}

int selfplay_num_ready_samples(const BatchedSelfPlay* sp) {
    return sp->num_ready_samples();
}

int selfplay_pop_samples(
    BatchedSelfPlay* sp,
    int max_count,
    float* features_out,
    float* policy_out,
    float* value_out,
    int8_t* ownership_out,
    float* score_out
) {
    return sp->pop_samples(max_count, features_out, policy_out, value_out, ownership_out, score_out);
}

void selfplay_get_stats(
    const BatchedSelfPlay* sp,
    int64_t* games_finished,
    int64_t* black_wins,
    int64_t* white_wins,
    int64_t* draws,
    int64_t* total_evals,
    int64_t* total_moves,
    int64_t* total_samples
) {
    *games_finished = sp->total_games_finished;
    *black_wins = sp->total_black_wins;
    *white_wins = sp->total_white_wins;
    *draws = sp->total_draws;
    *total_evals = sp->total_evals;
    *total_moves = sp->total_moves;
    *total_samples = sp->total_samples_generated;
}

// ==================== SingleSearch C API ====================

SingleSearch* search_create(const MCTSConfig* cfg, uint32_t seed) {
    return new SingleSearch(*cfg, seed);
}

void search_destroy(SingleSearch* s) {
    delete s;
}

void search_init(SingleSearch* s, const GoBoard* b) {
    s->init(*b);
}

int search_step_batch(SingleSearch* s, int batch_size, float* features_out) {
    return s->step_batch(batch_size, features_out);
}

void search_apply_batch(SingleSearch* s, const float* policy_logits, const float* values, int k) {
    s->apply_batch(policy_logits, values, k);
}

int search_best_move(const SingleSearch* s) {
    return s->best_move();
}

void search_get_root_stats(const SingleSearch* s, float* visits_out, float* q_out, float* prior_out) {
    s->get_root_stats(visits_out, q_out, prior_out);
}

float search_root_value(const SingleSearch* s) {
    return s->root_value();
}

// Expose a helper for testing forced playouts & policy target pruning directly on MCTSTree
void test_tree_policy_target(
    const GoBoard* b,
    const float* priors,
    const int32_t* visits,
    const float* w_sums,
    float nn_value,
    const MCTSConfig* cfg,
    int noisy_root,
    float* policy_out
) {
    MCTSTree tree;
    tree.reset();
    int num_actions = b->num_actions();
    tree.nodes[0].expanded = 1;
    tree.nodes[0].edge_start = 0;
    tree.nodes[0].nn_value = nn_value;
    int32_t total_v = 0;
    int16_t count = 0;
    for (int a = 0; a < num_actions; ++a) {
        if (priors[a] <= 0.0f && visits[a] <= 0) continue;
        Edge e{};
        e.child_idx = -1;
        e.action = static_cast<int16_t>(a);
        e.N = visits[a];
        e.W = w_sums[a];
        e.P = priors[a];
        tree.edges.push_back(e);
        total_v += visits[a];
        ++count;
    }
    tree.nodes[0].edge_count = count;
    tree.nodes[0].visits_i32 = total_v;
    tree.get_policy_target(num_actions, noisy_root != 0, *cfg, policy_out);
}

// ==================== BatchedArena C API ====================

BatchedArena* arena_create(
    int board_size,
    float komi,
    int total_games,
    int batch_games,
    int sims_a,
    int sims_b,
    const MCTSConfig* cfg,
    uint32_t seed
) {
    return new BatchedArena(board_size, komi, total_games, batch_games, sims_a, sims_b, *cfg, seed);
}

void arena_destroy(BatchedArena* a) {
    delete a;
}

void arena_step(BatchedArena* a, float* feat_a, int* k_a_out, float* feat_b, int* k_b_out) {
    a->step(feat_a, k_a_out, feat_b, k_b_out);
}

void arena_apply_evals(BatchedArena* a, int model_id, const float* policy_logits, const float* values, int k) {
    a->apply_evals(model_id, policy_logits, values, k);
}

int arena_done(const BatchedArena* a) {
    return a->done() ? 1 : 0;
}

void arena_get_results(
    const BatchedArena* a,
    int* wins_a,
    int* losses_a,
    int* draws,
    int* a_black_wins,
    int* a_white_wins,
    int* finished
) {
    *wins_a = a->wins_a;
    *losses_a = a->losses_a;
    *draws = a->draws;
    *a_black_wins = a->a_black_wins;
    *a_white_wins = a->a_white_wins;
    *finished = a->finished_games;
}

} // extern "C"
