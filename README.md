# mini-alphazero-go

A fast, configurable-board-size (`5×5`, `7×7`, `9×9`, up to `19×19`) **AlphaZero Go** implementation enhanced with **KataGo sample-efficiency accelerators**, built to push playing strength as far as possible on limited CPU resources (4 Intel Xeon vCPUs, no GPU).

- **Play in the Browser (Zero Backend — Mini-AlphaZero + Online KataGo):** https://ferryzhou.github.io/mini-alphazero-go/play.html
- **Interactive System Explorer (Live Demo):** https://ferryzhou.github.io/mini-alphazero-go/
- **Concrete End-to-End Examples:** https://ferryzhou.github.io/mini-alphazero-go/examples.html
- **Full Benchmark & Game Replay Report:** https://ferryzhou.github.io/mini-alphazero-go/report.html

## Architecture Overview

Pure self-play with zero human game data, combining a zero-allocation C++17 game/search engine with a clean PyTorch residual network:

- **C++17 Go Rules Engine ([`cpp/go_board.hpp`](cpp/go_board.hpp))**
  - Stack-allocated board state supporting `5×5` through `19×19` (`MAX_N = 19`).
  - **Tromp-Taylor / Chinese Area Scoring** with no suicide, simple ko, and 64-bit Zobrist **positional superko** (`PASS` never triggers superko and clears simple ko).
  - Precomputed neighbor tables and fast stamp-based flood-fill for group liberties and captures.
  - 17-plane feature representation from the side-to-play's perspective: self/opp/empty stones, self/opp 1/2/3+ liberty groups, simple ko point, last 4 on-board moves, previous-move-was-pass flag, side-to-play color, and legal on-board move mask.

- **C++17 Arena-Allocated PUCT MCTS ([`cpp/mcts.hpp`](cpp/mcts.hpp))**
  - Contiguous arena pools (`std::vector<Node>` / `std::vector<Edge>`) with zero per-node heap allocations.
  - Strict parent-perspective value sign convention (`W / N` always from `parent.to_play`, negated at every edge during backup).
  - **KataGo Accelerators** (all toggleable via `--vanilla` for ablation):
    - **Playout Cap Randomization**: runs `full_sims` with Dirichlet noise (`α = 10.83 / num_legal`, `ε = 0.25`) with probability `p_full` (default `0.25`) and records only full-cap positions for training; otherwise runs `fast_sims` without noise for fast self-play rollout.
    - **Forced Playouts**: forces exploration of noisy root moves up to `n_forced = floor(sqrt(k · P · N_root))` (`k = 2.0`).
    - **Policy Target Pruning**: subtracts forced visits from non-best children while preserving PUCT ordering and drops noisy single-visit outliers to zero before normalizing `π`.
    - **FPU Reduction**: lowers value initialization on unvisited children (`parent_v - 0.2 · sqrt(visited_policy_sum)`).
  - `BatchedSelfPlay` and `BatchedArena` step `B` concurrent games in parallel to saturate vectorized CPU convolutions.
  - `SingleSearch` uses virtual loss (`vl = 1.0`) for batched leaf eval in GTP, interactive CLI play, and GNU Go evaluation.
  - Built-in eye-preserving UCT + random rollout baseline (`pure_mcts_select_move`).

- **PyTorch ResNet ([`azgo/model.py`](azgo/model.py))**
  - Presets: `tiny` (`b4c48`, 187,349 params), `small` (`b6c64`, 483,397 params), `medium` (`b8c96`).
  - **KataGo Global Pooling** on every 2nd residual block (mean + max spatial pool → linear → broadcast-add bias).
  - Multi-task heads:
    - **Policy** (`N×N` board logits + global-pool pass logit)
    - **Value** (`tanh` win/loss estimate)
    - **Ownership** (per-intersection `tanh` territory prediction — dense supervision!)
    - **Score** (auxiliary scalar predicting normalized score difference)
  - Optional `--channels-last` (NHWC) support gives a **+17% to +26% free CPU speedup** on AVX2 Xeon.

- **Exact D4 Symmetries & Replay Buffer ([`azgo/symmetry.py`](azgo/symmetry.py), [`azgo/replay_buffer.py`](azgo/replay_buffer.py))**
  - Independent random rotation/reflection (8-fold dihedral group `D4`) applied per training sample for features, policies (leaving `PASS` unchanged), and ownership maps.
  - Circular NumPy replay buffer with KataGo-style dynamic window growth so weak early self-play games age out quickly.

## Project File Map

| Path | Description |
|---|---|
| `cpp/go_board.hpp` | Tromp-Taylor Go rules, Zobrist superko, scoring, 17-plane feature extractor |
| `cpp/mcts.hpp` | Arena PUCT MCTS, KataGo tricks, `BatchedSelfPlay`, `BatchedArena`, `SingleSearch`, Pure MCTS |
| `cpp/bindings.cpp` | `extern "C"` ABI wrappers for `ctypes` |
| `scripts/build_cpp.sh` | Compiles `cpp/bindings.cpp` → `azgo/libgo_engine.so` (`-O3 -march=native`) |
| `azgo/engine.py` | `ctypes` bindings and Python classes (`GoBoard`, `BatchedSelfPlay`, `BatchedArena`, `MCTSPlayer`, `PureMCTSPlayer`) |
| `azgo/model.py` | `AlphaZeroNet` ResNet, global pooling, multi-task heads, checkpoint save/load |
| `azgo/symmetry.py` | Exact 8-fold `D4` symmetries for features, policies, and ownership |
| `azgo/replay_buffer.py` | Circular replay buffer with dynamic window and on-the-fly `D4` augmentation |
| `azgo/train.py` | Main self-play + AdamW training loop with cosine LR and JSONL logging |
| `azgo/evaluate.py` | Evaluators for `BatchedArena`, Random, Pure MCTS, and GNU Go GTP (with SGF recording) |
| `azgo/gtp.py` | Complete GTP v2 engine (compatible with Sabaki, Lizzie, and GNU Go) |
| `azgo/play.py` | Interactive terminal human-vs-AI CLI with top-5 visits and ownership preview |
| `scripts/benchmark.py` | CPU throughput microbenchmark across board sizes, presets, batch sizes, and `channels_last` |
| `scripts/run_evals.py` | Full benchmark runner (Random, Pure MCTS, GNU Go levels, Elo checkpoint ladder) |
| `scripts/build_report.py` | Generates self-contained interactive HTML report (`runs/report.html`) |
| `tests/` | 27 unit, differential fuzz (50 games on `5×5`/`7×7`), MCTS, symmetry, and GNU Go integration tests |

## Results on 4 Intel Xeon vCPUs (CPU-only)

### CPU Self-Play Throughput (`scripts/benchmark.py`)

C++ rules + batched MCTS account for only **3–7%** of wall time; **93–97%** is PyTorch ResNet inference.

| Board | Preset | Params | Batch | `channels_last` | Evals/sec | Est. games/min | NN % |
|---:|---|---:|---:|:---:|---:|---:|---:|
| 5×5 | `tiny` | 187,349 | 32 | N | 4,403 | ~240 | 95.7% |
| 5×5 | `tiny` | 187,349 | 32 | Y | 5,136 | ~286 | 95.0% |
| 5×5 | `tiny` | 187,349 | 64 | N | **6,305** | ~354 | 94.4% |
| 5×5 | `small` | 483,397 | 32 | N | 2,780 | ~150 | 97.3% |
| 7×7 | `tiny` | 187,349 | 32 | N | 3,532 | ~108 | 95.4% |
| 7×7 | `tiny` | 187,349 | 32 | Y | **4,443** | ~181 | 93.9% |
| 7×7 | `tiny` | 187,349 | 64 | N | 3,819 | ~106 | 94.6% |
| 7×7 | `small` | 483,397 | 32 | N | 2,036 | ~90 | 97.1% |
| 9×9 | `tiny` | 187,349 | 32 | N | 2,741 | ~48 | 95.3% |
| 9×9 | `small` | 483,397 | 32 | N | 1,522 | ~28 | 97.4% |

*(During full training with `B=64` + `channels_last`, sustained self-play reached **~7,800–8,300 ev/s** on 5×5, **~5,400–5,685 ev/s** on 7×7, and **~3,000 ev/s** on 9×9.)*

### Training Runs & Benchmark Strength (`eval_sims=128`, balanced colors)

- **5×5 (`runs/exp_5x5_katago`)**: `tiny (b4c48)`, `komi=2.5`, 3.5 min (**909 games**, 1,314,630 evals, loss `4.912 → 3.357`).
- **7×7 (`runs/exp_7x7_katago`)**: `tiny (b4c48)`, `komi=7.5`, ~9.5 min (**736 games**, iter 22, loss `5.062 → 4.054`).
- **9×9 smoke check (`runs/exp_9x9_smoke`)**: `tiny (b4c48)`, `komi=7.5`, 37.4s (**53 games**, 99,931 evals, ~3,000 ev/s, policy loss `4.199 → 3.816`).

| Opponent | 5×5 (3.5 min) | 7×7 (9.5 min) | Notes |
|---|---:|---:|---|
| Random (20g) | **20-0-0 (100.0%)** | **20-0-0 (100.0%)** | |
| Pure MCTS 100 rollouts (20g) | **20-0-0 (100.0%)** | **20-0-0 (100.0%)** | 5×5 hit 100% by iter 4; 7×7 hit 90% at iter 5, 100% by iter 10 |
| GNU Go L1 (12g) | **6-6-0 (50.0%)** *(B:6 W:0)* | **7-5-0 (58.3%)** *(B:1 W:6)* | 5×5 forced L1 resign in 13 moves (`B+R`) |
| GNU Go L5 (12g) | **6-6-0 (50.0%)** *(B:6 W:0)* | **7-5-0 (58.3%)** *(B:1 W:6)* | |
| GNU Go L10 | **6-6-0 (50.0%)** *(12g, B:6 W:0)* | **3-3-0 (50.0%)** *(6g, B:0 W:3)* | 5×5 beat L10 in 15 moves as B, held L10 to `B+0.5` as W |

> **Komi note:** On 5×5 under Chinese/Tromp-Taylor rules, `komi=2.5` is a strong Black advantage (both `final` and `iter_016`/`iter_024` won every game as Black). On 7×7, `komi=7.5` slightly favors White; our 7×7 bot went 6-0 as White and took 1 win as Black against both GNU Go L1 and L5.

### Checkpoint Progression Ladder (20g @ 64 sims)

| Board | Matchup | W-L-D | Score / Elo |
|---|---|---:|---:|
| 5×5 | `final` vs `iter_000` | 20-0-0 | 100% (+1200 Elo) |
| 5×5 | `final` vs `iter_008` | 20-0-0 | 100% (+1200 Elo) |
| 5×5 | `final` vs `iter_016` / `iter_024` | 10-10-0 | 50% (0 Elo) |
| 7×7 | `final` vs `iter_000` | 20-0-0 | 100% (+1200 Elo) |
| 7×7 | `final` vs `iter_005` | 20-0-0 | 100% (+1200 Elo) |
| 7×7 | `final` vs `iter_015` | 20-0-0 | 100% (+1200 Elo) |
| 7×7 | `final` vs `iter_020` | 10-10-0 | 50% (0 Elo) |

## Quickstart Commands

### 1. Rebuild C++ Engine & Run Verification Tests
```bash
./scripts/build_cpp.sh
.venv/bin/python -m pytest -v tests/
```
All 27 tests cover captures, suicide, simple ko, positional superko, snapback, Tromp-Taylor scoring, 50-game differential fuzzing on `5×5`/`7×7`, MCTS sign convention, policy target pruning, `D4` symmetries, GTP, and live GNU Go matches.

### 2. Train Longer Runs (7×7 or 9×9)
```bash
# Longer 7x7 run (resume from checkpoint or train fresh)
PYTHONPATH=. .venv/bin/python -m azgo.train \
  --board-size 7 --preset small --komi 7.5 \
  --full-sims 200 --fast-sims 40 --p-full 0.25 \
  --batch-games 64 --channels-last \
  --time-budget-min 30 --eval-every 5 \
  --run-dir runs/exp_7x7_small

# 9x9 training run
PYTHONPATH=. .venv/bin/python -m azgo.train \
  --board-size 9 --preset tiny --komi 7.5 \
  --full-sims 160 --fast-sims 32 --p-full 0.25 \
  --batch-games 32 --channels-last \
  --time-budget-min 30 --eval-every 5 \
  --run-dir runs/exp_9x9_tiny
```

### 3. Run a Vanilla AlphaZero vs KataGo Ablation
```bash
PYTHONPATH=. .venv/bin/python -m azgo.train \
  --board-size 7 --preset tiny --komi 7.5 --vanilla \
  --full-sims 160 --batch-games 64 --channels-last \
  --time-budget-min 9 --run-dir runs/exp_7x7_vanilla
```

### 4. Benchmark a Checkpoint vs Random, Pure MCTS, and GNU Go
```bash
PYTHONPATH=. .venv/bin/python scripts/run_evals.py \
  --run-dir runs/exp_7x7_katago --eval-sims 128 \
  --gnugo-levels 1 5 10 --gnugo-games 12
```

### 5. Play Interactively in the Terminal
```bash
PYTHONPATH=. .venv/bin/python -m azgo.play \
  --checkpoint runs/exp_7x7_katago/checkpoints/final.pt \
  --color black --sims 128 --show-ownership
```

### 6. Connect via GTP (Sabaki, Lizzie, etc.)
```bash
PYTHONPATH=. .venv/bin/python -m azgo.gtp \
  --checkpoint runs/exp_7x7_katago/checkpoints/final.pt --sims 128
```

### 7. Play in the Browser (Zero Backend)
Open `https://ferryzhou.github.io/mini-alphazero-go/play.html` (or serve `docs/` locally with `python3 -m http.server -d docs 8000`). The UI (`docs/play/ui/`) is decoupled from the pluggable `GoPlayer` interface (`docs/play/core/player_interface.js`):
- **Local Mini-AlphaZero (`5×5`, `7×7`)**: exported via `scripts/export_onnx.py` to `docs/models/az_5x5_tiny.onnx` and `docs/models/az_7x7_tiny.onnx` (760 KB each, FP32, `max_diff < 5e-6`).
- **Online KataGo `b10c128` (`7×7`, `9×9`, `13×13`, `19×19`)**: streamed client-side from Hugging Face ([`dlwj/gobanlens-v3`](https://huggingface.co/dlwj/gobanlens-v3), MIT License, official `kata1-b10c128` weights) and cached via the browser Cache API. Runs on WebGPU when available, with automatic fallback to single-threaded WASM.
- **Baselines & BYO Models**: built-in eye-preserving Pure MCTS (UCT), eye-safe Random, and local `.onnx` file loading.

