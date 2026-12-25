#pragma once

#include <cstdint>
#include <cstring>
#include <algorithm>

namespace azgo {

static constexpr int MAX_N = 19;
static constexpr int MAX_CELLS = MAX_N * MAX_N; // 361
static constexpr int MAX_HASH_HISTORY = 1024;
static constexpr int NUM_FEATURE_PLANES = 17;

static constexpr int8_t EMPTY = 0;
static constexpr int8_t BLACK = 1;
static constexpr int8_t WHITE = 2;

inline int8_t opponent(int8_t color) {
    return static_cast<int8_t>(3 - color);
}

struct ZobristTable {
    uint64_t keys[3][MAX_CELLS];

    ZobristTable() {
        uint64_t state = 0x9E3779B97F4A7C15ULL;
        auto next_u64 = [&]() -> uint64_t {
            state += 0x9E3779B97F4A7C15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            return z ^ (z >> 31);
        };
        for (int c = 0; c < 3; ++c) {
            for (int i = 0; i < MAX_CELLS; ++i) {
                keys[c][i] = (c == EMPTY) ? 0ULL : next_u64();
            }
        }
    }
};

inline const ZobristTable& get_zobrist() {
    static const ZobristTable table;
    return table;
}

struct NeighborTable {
    int16_t nb[MAX_CELLS][4];
    uint8_t count[MAX_CELLS];

    NeighborTable() {
        std::memset(nb, 0, sizeof(nb));
        std::memset(count, 0, sizeof(count));
    }

    explicit NeighborTable(int n) {
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                int p = r * n + c;
                uint8_t k = 0;
                if (r > 0) nb[p][k++] = static_cast<int16_t>(p - n);
                if (r + 1 < n) nb[p][k++] = static_cast<int16_t>(p + n);
                if (c > 0) nb[p][k++] = static_cast<int16_t>(p - 1);
                if (c + 1 < n) nb[p][k++] = static_cast<int16_t>(p + 1);
                count[p] = k;
            }
        }
    }
};

inline const NeighborTable& get_neighbors(int n) {
    static const NeighborTable tables[MAX_N + 1] = {
        NeighborTable(), NeighborTable(1), NeighborTable(2), NeighborTable(3),
        NeighborTable(4), NeighborTable(5), NeighborTable(6), NeighborTable(7),
        NeighborTable(8), NeighborTable(9), NeighborTable(10), NeighborTable(11),
        NeighborTable(12), NeighborTable(13), NeighborTable(14), NeighborTable(15),
        NeighborTable(16), NeighborTable(17), NeighborTable(18), NeighborTable(19)
    };
    return tables[n];
}

class GoBoard {
public:
    int8_t board[MAX_CELLS];
    uint64_t hash_history[MAX_HASH_HISTORY];
    uint64_t board_hash;
    int16_t hash_count;
    int16_t last_moves[4];
    int16_t simple_ko;
    int16_t move_count;
    int16_t max_moves;
    int16_t board_size;
    int16_t num_cells;
    float komi;
    int8_t to_play;
    uint8_t consecutive_passes;
    uint8_t game_over;

    GoBoard() {
        reset(7, 7.5f, -1);
    }

    GoBoard(int n, float komi_val, int max_moves_val = -1) {
        reset(n, komi_val, max_moves_val);
    }

    void reset(int n, float komi_val, int max_moves_val = -1) {
        if (n < 1) n = 1;
        if (n > MAX_N) n = MAX_N;
        board_size = static_cast<int16_t>(n);
        num_cells = static_cast<int16_t>(n * n);
        komi = komi_val;
        max_moves = static_cast<int16_t>(max_moves_val > 0 ? max_moves_val : (2 * num_cells + 20));
        if (max_moves >= MAX_HASH_HISTORY) {
            max_moves = MAX_HASH_HISTORY - 1;
        }
        std::memset(board, EMPTY, sizeof(board));
        board_hash = 0ULL;
        hash_history[0] = 0ULL;
        hash_count = 1;
        for (int i = 0; i < 4; ++i) last_moves[i] = -1;
        simple_ko = -1;
        move_count = 0;
        to_play = BLACK;
        consecutive_passes = 0;
        game_over = 0;
    }

    inline int pass_action() const { return num_cells; }
    inline int num_actions() const { return num_cells + 1; }
    inline bool is_game_over() const { return game_over != 0; }

    inline bool hash_in_history(uint64_t h) const {
        for (int i = hash_count - 1; i >= 0; --i) {
            if (hash_history[i] == h) return true;
        }
        return false;
    }

    // Check whether playing `action` is legal for `to_play`.
    bool is_legal(int action) const {
        if (game_over) return false;
        if (action == num_cells) return true; // PASS is always legal while game not over
        if (action < 0 || action >= num_cells) return false;
        if (board[action] != EMPTY) return false;
        if (action == simple_ko) return false;

        const NeighborTable& nt = get_neighbors(board_size);
        const ZobristTable& zt = get_zobrist();
        const int8_t color = to_play;
        const int8_t opp = opponent(color);

        // Quick check: if any adjacent intersection is EMPTY, placement has a liberty
        // (cannot be suicide), and it captures nothing (cannot repeat a board hash
        // assuming Zobrist collision-free? Actually superko CAN still occur if placing
        // a stone restores an earlier position after captures? No, placing a stone on an
        // empty intersection with no captures increases stone count by 1, so it can only
        // repeat a previous hash if an enemy group IS captured!).
        bool has_empty_nb = false;
        bool has_opp_nb = false;
        const uint8_t nc = nt.count[action];
        for (uint8_t k = 0; k < nc; ++k) {
            int nb = nt.nb[action][k];
            int8_t st = board[nb];
            if (st == EMPTY) has_empty_nb = true;
            else if (st == opp) has_opp_nb = true;
        }

        uint64_t base_hash = board_hash ^ zt.keys[color][action];

        // Check enemy neighbors for captures (groups whose ONLY liberty is `action`)
        uint16_t group_seen[MAX_CELLS];
        std::memset(group_seen, 0, static_cast<size_t>(num_cells) * sizeof(uint16_t));
        uint16_t stamp = 1;
        uint64_t new_hash = base_hash;
        int captured_count = 0;

        int16_t stack[MAX_CELLS];
        int16_t group_stones[MAX_CELLS];

        if (has_opp_nb) {
            for (uint8_t k = 0; k < nc; ++k) {
                int nb = nt.nb[action][k];
                if (board[nb] != opp || group_seen[nb] != 0) continue;

                // Flood fill enemy group at nb; check if it has any liberty != action
                int sp = 0;
                int gcount = 0;
                bool has_other_lib = false;
                stack[sp++] = static_cast<int16_t>(nb);
                group_seen[nb] = stamp;

                while (sp > 0) {
                    int cur = stack[--sp];
                    group_stones[gcount++] = static_cast<int16_t>(cur);
                    const uint8_t cnc = nt.count[cur];
                    for (uint8_t j = 0; j < cnc; ++j) {
                        int n2 = nt.nb[cur][j];
                        if (n2 == action) continue;
                        int8_t st2 = board[n2];
                        if (st2 == EMPTY) {
                            has_other_lib = true;
                        } else if (st2 == opp && group_seen[n2] != stamp) {
                            group_seen[n2] = stamp;
                            stack[sp++] = static_cast<int16_t>(n2);
                        }
                    }
                }
                ++stamp;

                if (!has_other_lib) {
                    // This enemy group is captured
                    captured_count += gcount;
                    for (int i = 0; i < gcount; ++i) {
                        new_hash ^= zt.keys[opp][group_stones[i]];
                    }
                }
            }
        }

        if (captured_count > 0 || has_empty_nb) {
            // Not suicide. Check positional superko (even for 0-capture moves!).
            return !hash_in_history(new_hash);
        }

        // No empty neighbor and no captures: legal only if an adjacent own group
        // has a liberty other than `action`.
        bool has_own_lib = false;
        for (uint8_t k = 0; k < nc && !has_own_lib; ++k) {
            int nb = nt.nb[action][k];
            if (board[nb] != color || group_seen[nb] != 0) continue;

            int sp = 0;
            stack[sp++] = static_cast<int16_t>(nb);
            group_seen[nb] = stamp;
            while (sp > 0) {
                int cur = stack[--sp];
                const uint8_t cnc = nt.count[cur];
                for (uint8_t j = 0; j < cnc; ++j) {
                    int n2 = nt.nb[cur][j];
                    if (n2 == action) continue;
                    int8_t st2 = board[n2];
                    if (st2 == EMPTY) {
                        has_own_lib = true;
                        break;
                    } else if (st2 == color && group_seen[n2] != stamp) {
                        group_seen[n2] = stamp;
                        stack[sp++] = static_cast<int16_t>(n2);
                    }
                }
                if (has_own_lib) break;
            }
            ++stamp;
        }

        if (!has_own_lib) {
            return false; // Suicide
        }
        return !hash_in_history(new_hash);
    }

    // Play a move. Returns true if legal and executed, false otherwise.
    bool play(int action) {
        if (!is_legal(action)) return false;

        if (action == num_cells) {
            // PASS: does NOT trigger superko, clears simple_ko
            simple_ko = -1;
            ++consecutive_passes;
            ++move_count;
            to_play = opponent(to_play);
            if (consecutive_passes >= 2 || move_count >= max_moves) {
                game_over = 1;
            }
            return true;
        }

        const NeighborTable& nt = get_neighbors(board_size);
        const ZobristTable& zt = get_zobrist();
        const int8_t color = to_play;
        const int8_t opp = opponent(color);

        board[action] = color;
        board_hash ^= zt.keys[color][action];

        int total_captured = 0;
        int16_t single_captured_pos = -1;
        int16_t stack[MAX_CELLS];
        int16_t group_stones[MAX_CELLS];
        uint8_t visited[MAX_CELLS];
        std::memset(visited, 0, static_cast<size_t>(num_cells));

        const uint8_t nc = nt.count[action];
        for (uint8_t k = 0; k < nc; ++k) {
            int nb = nt.nb[action][k];
            if (board[nb] != opp || visited[nb]) continue;

            int sp = 0;
            int gcount = 0;
            bool has_lib = false;
            stack[sp++] = static_cast<int16_t>(nb);
            visited[nb] = 1;
            while (sp > 0) {
                int cur = stack[--sp];
                group_stones[gcount++] = static_cast<int16_t>(cur);
                const uint8_t cnc = nt.count[cur];
                for (uint8_t j = 0; j < cnc; ++j) {
                    int n2 = nt.nb[cur][j];
                    int8_t st2 = board[n2];
                    if (st2 == EMPTY) {
                        has_lib = true;
                    } else if (st2 == opp && !visited[n2]) {
                        visited[n2] = 1;
                        stack[sp++] = static_cast<int16_t>(n2);
                    }
                }
            }

            if (!has_lib) {
                total_captured += gcount;
                if (gcount == 1) {
                    single_captured_pos = group_stones[0];
                }
                for (int i = 0; i < gcount; ++i) {
                    int p = group_stones[i];
                    board[p] = EMPTY;
                    board_hash ^= zt.keys[opp][p];
                }
            }
        }

        // Update simple ko: captured exactly 1 stone, and placed stone has no own neighbor
        // and exactly 1 liberty (which is necessarily single_captured_pos).
        simple_ko = -1;
        if (total_captured == 1) {
            int own_nbs = 0;
            int empty_nbs = 0;
            for (uint8_t k = 0; k < nc; ++k) {
                int nb = nt.nb[action][k];
                if (board[nb] == color) ++own_nbs;
                else if (board[nb] == EMPTY) ++empty_nbs;
            }
            if (own_nbs == 0 && empty_nbs == 1) {
                simple_ko = single_captured_pos;
            }
        }

        // Shift last 4 on-board moves
        last_moves[3] = last_moves[2];
        last_moves[2] = last_moves[1];
        last_moves[1] = last_moves[0];
        last_moves[0] = static_cast<int16_t>(action);

        consecutive_passes = 0;
        ++move_count;
        if (hash_count < MAX_HASH_HISTORY) {
            hash_history[hash_count++] = board_hash;
        }
        to_play = opp;
        if (move_count >= max_moves) {
            game_over = 1;
        }
        return true;
    }

    // Fast play without checking superko (for already-verified legal moves? No, still safe).
    void get_legal_mask(uint8_t* mask_out) const {
        if (game_over) {
            std::memset(mask_out, 0, static_cast<size_t>(num_cells + 1));
            return;
        }
        for (int i = 0; i < num_cells; ++i) {
            mask_out[i] = is_legal(i) ? 1 : 0;
        }
        mask_out[num_cells] = 1; // PASS always legal when game not over
    }

    // Exact Tromp-Taylor / Chinese Area Scoring.
    // ownership_out (if non-null): length num_cells, +1 Black, -1 White, 0 neutral.
    // Returns winner: BLACK (1), WHITE (2), or 0 (draw).
    int8_t compute_score_and_ownership(
        int8_t* ownership_out,
        float* black_score_out,
        float* white_score_out
    ) const {
        const NeighborTable& nt = get_neighbors(board_size);
        uint8_t visited[MAX_CELLS];
        std::memset(visited, 0, static_cast<size_t>(num_cells));
        int16_t stack[MAX_CELLS];
        int16_t region[MAX_CELLS];

        int black_area = 0;
        int white_area = 0;

        for (int i = 0; i < num_cells; ++i) {
            if (board[i] == BLACK) {
                ++black_area;
                if (ownership_out) ownership_out[i] = 1;
            } else if (board[i] == WHITE) {
                ++white_area;
                if (ownership_out) ownership_out[i] = -1;
            } else if (!visited[i]) {
                int sp = 0;
                int rcount = 0;
                bool touches_black = false;
                bool touches_white = false;
                stack[sp++] = static_cast<int16_t>(i);
                visited[i] = 1;
                while (sp > 0) {
                    int cur = stack[--sp];
                    region[rcount++] = static_cast<int16_t>(cur);
                    const uint8_t cnc = nt.count[cur];
                    for (uint8_t j = 0; j < cnc; ++j) {
                        int n2 = nt.nb[cur][j];
                        int8_t st2 = board[n2];
                        if (st2 == EMPTY) {
                            if (!visited[n2]) {
                                visited[n2] = 1;
                                stack[sp++] = static_cast<int16_t>(n2);
                            }
                        } else if (st2 == BLACK) {
                            touches_black = true;
                        } else if (st2 == WHITE) {
                            touches_white = true;
                        }
                    }
                }
                int8_t owner = 0;
                if (touches_black && !touches_white) {
                    owner = 1;
                    black_area += rcount;
                } else if (touches_white && !touches_black) {
                    owner = -1;
                    white_area += rcount;
                }
                if (ownership_out) {
                    for (int k = 0; k < rcount; ++k) {
                        ownership_out[region[k]] = owner;
                    }
                }
            }
        }

        float b_score = static_cast<float>(black_area);
        float w_score = static_cast<float>(white_area) + komi;
        if (black_score_out) *black_score_out = b_score;
        if (white_score_out) *white_score_out = w_score;

        float diff = b_score - w_score;
        if (diff > 0.0f) return BLACK;
        if (diff < 0.0f) return WHITE;
        return 0;
    }

    // Extract 17 feature planes of shape (17, N, N) from `to_play`'s perspective.
    // Planes:
    //  0: self stones
    //  1: opp stones
    //  2: empty
    //  3: self groups with 1 liberty
    //  4: self groups with 2 liberties
    //  5: self groups with 3+ liberties
    //  6: opp groups with 1 liberty
    //  7: opp groups with 2 liberties
    //  8: opp groups with 3+ liberties
    //  9: simple ko point
    // 10: last move 1 (most recent on-board move)
    // 11: last move 2
    // 12: last move 3
    // 13: last move 4
    // 14: constant 1.0 if previous move was PASS else 0.0
    // 15: constant 1.0 if to_play == BLACK else 0.0
    // 16: legal on-board move mask for to_play
    void extract_features(float* out) const {
        const int nc_total = num_cells;
        std::memset(out, 0, static_cast<size_t>(NUM_FEATURE_PLANES * nc_total) * sizeof(float));

        const int8_t self_c = to_play;
        const int8_t opp_c = opponent(self_c);

        float* p_self = out + 0 * nc_total;
        float* p_opp  = out + 1 * nc_total;
        float* p_emp  = out + 2 * nc_total;

        for (int i = 0; i < nc_total; ++i) {
            int8_t s = board[i];
            if (s == self_c) p_self[i] = 1.0f;
            else if (s == opp_c) p_opp[i] = 1.0f;
            else p_emp[i] = 1.0f;
        }

        // Compute group liberty counts with single pass over stones
        const NeighborTable& nt = get_neighbors(board_size);
        uint8_t stone_visited[MAX_CELLS];
        uint16_t lib_stamp[MAX_CELLS];
        std::memset(stone_visited, 0, static_cast<size_t>(nc_total));
        std::memset(lib_stamp, 0, static_cast<size_t>(nc_total) * sizeof(uint16_t));
        uint16_t cur_stamp = 1;
        int16_t stack[MAX_CELLS];
        int16_t group_stones[MAX_CELLS];

        for (int i = 0; i < nc_total; ++i) {
            int8_t color = board[i];
            if (color == EMPTY || stone_visited[i]) continue;

            int sp = 0;
            int gcount = 0;
            int libs = 0;
            stack[sp++] = static_cast<int16_t>(i);
            stone_visited[i] = 1;

            while (sp > 0) {
                int cur = stack[--sp];
                group_stones[gcount++] = static_cast<int16_t>(cur);
                const uint8_t cnc = nt.count[cur];
                for (uint8_t j = 0; j < cnc; ++j) {
                    int n2 = nt.nb[cur][j];
                    int8_t st2 = board[n2];
                    if (st2 == EMPTY) {
                        if (lib_stamp[n2] != cur_stamp) {
                            lib_stamp[n2] = cur_stamp;
                            ++libs;
                        }
                    } else if (st2 == color && !stone_visited[n2]) {
                        stone_visited[n2] = 1;
                        stack[sp++] = static_cast<int16_t>(n2);
                    }
                }
            }
            ++cur_stamp;

            int plane_offset = (libs == 1) ? 0 : ((libs == 2) ? 1 : 2);
            int base_plane = (color == self_c) ? 3 : 6;
            float* dst = out + (base_plane + plane_offset) * nc_total;
            for (int k = 0; k < gcount; ++k) {
                dst[group_stones[k]] = 1.0f;
            }
        }

        // Plane 9: simple ko
        if (simple_ko >= 0 && simple_ko < nc_total) {
            out[9 * nc_total + simple_ko] = 1.0f;
        }

        // Planes 10..13: last 4 on-board moves
        for (int m = 0; m < 4; ++m) {
            int pos = last_moves[m];
            if (pos >= 0 && pos < nc_total) {
                out[(10 + m) * nc_total + pos] = 1.0f;
            }
        }

        // Plane 14: previous move was PASS
        if (consecutive_passes > 0) {
            float* p_pass = out + 14 * nc_total;
            for (int i = 0; i < nc_total; ++i) p_pass[i] = 1.0f;
        }

        // Plane 15: color to play is BLACK
        if (self_c == BLACK) {
            float* p_blk = out + 15 * nc_total;
            for (int i = 0; i < nc_total; ++i) p_blk[i] = 1.0f;
        }

        // Plane 16: legal on-board moves
        if (!game_over) {
            float* p_leg = out + 16 * nc_total;
            for (int i = 0; i < nc_total; ++i) {
                if (is_legal(i)) p_leg[i] = 1.0f;
            }
        }
    }
};

} // namespace azgo
