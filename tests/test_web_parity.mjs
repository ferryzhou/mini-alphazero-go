import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  BLACK,
  EMPTY,
  GoBoard,
  NUM_AZ_PLANES,
  WHITE,
  actionToGtp,
  gtpToAction,
  hashToHex,
} from "../docs/play/core/go_board.js";
import {
  KATAGO_GLOBAL_FEATURES,
  KATAGO_SPATIAL_PLANES,
  analyzeLadders,
  computeKomiParityWave,
  decodeKataGoOutputs,
  encodeKataGoFeatures,
} from "../docs/play/core/katago_features.js";
import { runBatchedPuctMcts, runPureMcts } from "../docs/play/core/mcts.js";
import { GameController } from "../docs/play/core/game_controller.js";
import { PlayerRegistry } from "../docs/play/core/player_interface.js";
import { humanPlayerDescriptor } from "../docs/play/players/human_player.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const fixtureData = JSON.parse(
  fs.readFileSync(path.join(__dirname, "web_fixtures.json"), "utf-8")
);

test("GoBoard matches C++ fixtures bit-for-bit across all 17 positions", () => {
  assert.ok(fixtureData.fixtures.length >= 12);

  for (const fx of fixtureData.fixtures) {
    const b = new GoBoard(fx.board_size, fx.komi, fx.max_moves);
    for (const a of fx.moves) {
      assert.equal(b.play(a), true, `${fx.name}: move ${a} should be legal`);
    }
    for (const a of fx.illegal_probes) {
      assert.equal(b.isLegal(a), false, `${fx.name}: probe ${a} should be illegal`);
    }

    assert.deepEqual(Array.from(b.grid), fx.grid, `${fx.name}: grid mismatch`);
    assert.equal(b.toPlay, fx.to_play, `${fx.name}: toPlay mismatch`);
    assert.equal(b.simpleKo, fx.simple_ko, `${fx.name}: simpleKo mismatch`);
    assert.equal(
      b.consecutivePasses,
      fx.consecutive_passes,
      `${fx.name}: consecutivePasses mismatch`
    );
    assert.equal(b.moveCount, fx.move_count, `${fx.name}: moveCount mismatch`);
    assert.equal(b.gameOver, fx.game_over, `${fx.name}: gameOver mismatch`);
    assert.equal(
      hashToHex(b.boardHash),
      fx.board_hash_hex,
      `${fx.name}: 64-bit Zobrist boardHash mismatch`
    );
    assert.deepEqual(Array.from(b.getLegalMask()), fx.legal_mask, `${fx.name}: legalMask mismatch`);

    const score = b.computeScoreAndOwnership();
    assert.equal(score.winner, fx.winner, `${fx.name}: winner mismatch`);
    assert.equal(score.blackScore, fx.black_score, `${fx.name}: blackScore mismatch`);
    assert.equal(score.whiteScore, fx.white_score, `${fx.name}: whiteScore mismatch`);
    assert.deepEqual(
      Array.from(score.ownership),
      fx.ownership,
      `${fx.name}: ownership mismatch`
    );

    const feats = b.extractAlphaZeroFeatures();
    assert.equal(feats.length, NUM_AZ_PLANES * fx.board_size * fx.board_size);
    for (let i = 0; i < feats.length; i++) {
      assert.ok(
        Math.abs(feats[i] - fx.features[i]) < 1e-6,
        `${fx.name}: feature[${i}] mismatch (${feats[i]} vs ${fx.features[i]})`
      );
    }

    // Round-trip snapshot fidelity
    const restored = GoBoard.fromSnapshot(b.toSnapshot());
    assert.equal(hashToHex(restored.boardHash), fx.board_hash_hex);
    assert.deepEqual(Array.from(restored.getLegalMask()), fx.legal_mask);
  }
});

test("Pure positional superko probe verifies simple_ko != target", () => {
  const fx = fixtureData.fixtures.find((f) => f.name === "7x7_positional_superko_only");
  assert.ok(fx, "Missing 7x7_positional_superko_only fixture");
  const b = new GoBoard(fx.board_size, fx.komi, fx.max_moves);
  for (const a of fx.moves) b.play(a);
  const target = fx.illegal_probes[0];
  assert.notEqual(b.simpleKo, target, "simpleKo must differ from pure superko target");
  assert.equal(b.isLegal(target), false);
  assert.equal(b.isSuperKoBanned(target), true);
});

test("GTP coordinate conversions round-trip properly (skipping I)", () => {
  assert.equal(actionToGtp(0, 9), "A1");
  assert.equal(actionToGtp(8, 9), "J1");
  assert.equal(actionToGtp(80, 9), "J9");
  assert.equal(actionToGtp(81, 9), "pass");
  assert.equal(gtpToAction("J9", 9), 80);
  assert.equal(gtpToAction("pass", 9), 81);
  assert.equal(gtpToAction("I5", 9), null);
});

test("KataGo fillRowV7 encoder shapes, history, liberties, ko, and ladder planes", () => {
  const b = new GoBoard(9, 7.5);
  // Play alternating moves: B at E5 (4,4), W at D4 (3,3), B pass
  b.play(4 * 9 + 4); // E5
  b.play(3 * 9 + 3); // D4
  b.play(81); // B pass -> now W to play

  const { binInputs, globalInputs } = encodeKataGoFeatures(b);
  assert.equal(binInputs.length, KATAGO_SPATIAL_PLANES * 81);
  assert.equal(globalInputs.length, KATAGO_GLOBAL_FEATURES);

  // Plane 0 all 1s
  for (let i = 0; i < 81; i++) assert.equal(binInputs[i], 1.0);
  // Plane 1 (pla=WHITE) has D4 -> top-down y=9-1-3=5, x=3
  const kpD4 = 5 * 9 + 3;
  const kpE5 = 4 * 9 + 4;
  assert.equal(binInputs[1 * 81 + kpD4], 1.0);
  assert.equal(binInputs[2 * 81 + kpE5], 1.0);
  // Previous move (-1 = opp = BLACK) was PASS -> global[0] == 1.0
  assert.equal(globalInputs[0], 1.0);
  assert.equal(globalInputs[14], 1.0); // passWouldEndPhase
  // Move -2 (pla = WHITE) was D4 -> spatial plane 10
  assert.equal(binInputs[10 * 81 + kpD4], 1.0);
  // Move -3 (opp = BLACK) was E5 -> spatial plane 11
  assert.equal(binInputs[11 * 81 + kpE5], 1.0);
  // self_komi for WHITE is +7.5
  assert.ok(Math.abs(globalInputs[5] - 7.5 / 20.0) < 1e-6);
  // Positional superko rule flags
  assert.equal(globalInputs[6], 1.0);
  assert.equal(globalInputs[7], 0.5);
  // Komi parity triangle wave for 9x9 (odd area), selfKomi=+7.5 -> drawable=7 -> delta=0.5 -> wave=0.5
  assert.ok(Math.abs(computeKomiParityWave(7.5, 9) - 0.5) < 1e-6);
  assert.ok(Math.abs(computeKomiParityWave(-7.5, 9) - -0.5) < 1e-6);
  assert.ok(Math.abs(globalInputs[18] - 0.5) < 1e-6);

  // Verify plane 6 catches simple ko & pure superko on the 7x7 fixture
  const pskFx = fixtureData.fixtures.find((f) => f.name === "7x7_positional_superko_only");
  const bp = new GoBoard(7, 7.5);
  for (const a of pskFx.moves) bp.play(a);
  const kpEnc = encodeKataGoFeatures(bp);
  const target = pskFx.illegal_probes[0]; // (2,1)
  const targetKp = (6 - Math.floor(target / 7)) * 7 + (target % 7);
  const koKp = (6 - Math.floor(bp.simpleKo / 7)) * 7 + (bp.simpleKo % 7);
  assert.equal(kpEnc.binInputs[6 * 49 + targetKp], 1.0, "plane 6 must mark pure superko");
  assert.equal(kpEnc.binInputs[6 * 49 + koKp], 1.0, "plane 6 must mark simple ko");

  // Classic 2-liberty corner ladder: Black stone at (0,0) with White at (0,1),
  // Wait: White at (1,0) and (0,1) leaves (0,0) with 0 liberties (captured).
  // Use edge 2-lib ladder: B@(0,1) with W@(1,1) and W@(0,2) -> B has only 1 lib (0,0)!
  const grid = new Int8Array(81);
  grid[0 * 9 + 1] = BLACK;
  grid[1 * 9 + 1] = WHITE;
  grid[0 * 9 + 2] = WHITE;
  const lad1 = analyzeLadders(grid, 9, WHITE);
  assert.equal(lad1.ladderStones[0 * 9 + 1], 1, "1-lib trapped corner stone should be in ladder");

  // Classic 2-lib edge ladder where B@(1,1) has W@(0,1) and W@(1,0) -> libs are (1,2) and (2,1)
  // Put W stones down diagonal? Actually put B@(2,2) surrounded on two sides with 2 libs:
  // W@(1,2), W@(2,1), plus W wall at row 0 so pushing toward edge captures:
  const grid2 = new Int8Array(81);
  grid2[0 * 9 + 1] = BLACK;
  grid2[1 * 9 + 1] = WHITE; // B at (0,1) has 2 libs: (0,0) and (0,2)
  const lad2 = analyzeLadders(grid2, 9, WHITE);
  assert.equal(lad2.ladderStones[0 * 9 + 1], 1, "Playing (0,2) puts B(0,1) in corner atari");
  assert.equal(lad2.workingMoves[0 * 9 + 2], 1, "Working move should include (0,2)");
});

test("decodeKataGoOutputs flips Y coordinate back to engine indexing", () => {
  const n = 5;
  const nc = n * n;
  const policyBoard = new Float32Array(nc);
  // Put peak at KataGo top-row y=0, x=2 -> engine r=4, c=2 (C5, action=22)
  policyBoard[0 * n + 2] = 9.5;
  const own = new Float32Array(nc);
  own[0 * n + 2] = 0.88;
  const out = decodeKataGoOutputs(
    {
      policy_board: policyBoard,
      policy_pass: new Float32Array([-2.0]),
      value_logits: new Float32Array([3.0, 0.0, -5.0]),
      score_raw: new Float32Array([0.25, 0.1, 0.35, 0.5]),
      ownership: own,
    },
    n,
    0
  );
  assert.equal(out.policyLogits[4 * n + 2], 9.5);
  assert.equal(out.policyLogits[nc], -2.0);
  assert.ok(out.ownership[4 * n + 2] > 0.87);
  assert.ok(out.winrate > 0.9);
  assert.ok(Math.abs(out.scoreLead - 7.0) < 1e-5);
});

test("runBatchedPuctMcts respects sign flips, raw-policy mode, and terminal scoring", async () => {
  const b = new GoBoard(5, 2.5);
  const targetMove = 2 * 5 + 2; // C3

  const fakeEval = async (boards) =>
    boards.map((bd) => {
      const logits = new Float32Array(26);
      logits[targetMove] = bd.moveCount === 0 ? 5.0 : 0.0;
      const own = new Float32Array(25).fill(0.4);
      // Consistent position eval from side-to-play perspective:
      // C3 on board -> +0.9 for BLACK, -0.9 for WHITE; otherwise even (0.0).
      const hasC3 = bd.grid[targetMove] === BLACK;
      const val = hasC3 ? (bd.toPlay === BLACK ? 0.9 : -0.9) : 0.0;
      return { policyLogits: logits, value: val, scoreLead: 2.0, ownership: own };
    });

  // Raw policy mode (sims=1)
  const rawRes = await runBatchedPuctMcts(b, fakeEval, { numSims: 1 });
  assert.equal(rawRes.action, targetMove);
  assert.equal(rawRes.simsCompleted, 1);
  assert.equal(rawRes.topMoves[0].action, targetMove);
  assert.ok(rawRes.blackOwnership[0] > 0.39);

  // Full batched PUCT search (sims=24, batch=4)
  const searchRes = await runBatchedPuctMcts(b, fakeEval, { numSims: 24, batchSize: 4 });
  assert.equal(searchRes.action, targetMove);
  assert.ok(
    searchRes.blackWinrate > 0.75,
    `Expected strong positive root winrate from negated child value, got ${searchRes.blackWinrate}`
  );
  assert.ok(searchRes.simsCompleted >= 24);

  // Pure MCTS returns legal move
  const pmRes = runPureMcts(b, { numSims: 30 });
  assert.equal(b.isLegal(pmRes.action), true);
  assert.ok(pmRes.topMoves.length > 0);
});

test("GameController handles Human vs AI, AI vs AI pause/step, undo, double-pass scoring, and SGF", async () => {
  const reg = new PlayerRegistry();
  reg.register(humanPlayerDescriptor);
  let aiCalls = 0;
  reg.register({
    id: "det-ai",
    name: "Deterministic AI",
    shortName: "DetAI",
    supportedBoardSizes: [5],
    settingsSchema: [],
    create: () => ({
      async init() {},
      async chooseMove(snap, { signal }) {
        aiCalls++;
        const bd = GoBoard.fromSnapshot(snap);
        await new Promise((r) => setTimeout(r, 10));
        if (signal?.aborted) return null;
        // Play first legal empty intersection or pass if requested
        const action = bd.moveCount >= 3 ? bd.passAction : (() => {
          for (let a = 0; a < bd.numCells; a++) if (bd.isLegal(a)) return a;
          return bd.passAction;
        })();
        return {
          action,
          analysis: {
            blackWinrate: 0.62,
            blackScoreLead: 1.5,
            topMoves: [{ action, coord: actionToGtp(action, 5), visits: 8, prior: 0.5, blackWinrate: 0.62 }],
            simsCompleted: 8,
          },
        };
      },
      async dispose() {},
    }),
  });

  const ctrl = new GameController(reg);
  await ctrl.newGame({
    boardSize: 5,
    komi: 2.5,
    blackSpec: { id: "human", config: {} },
    whiteSpec: { id: "det-ai", config: {} },
  });
  assert.equal(ctrl.getState().isHumanTurn, true);

  // Human plays C3 -> AI responds
  assert.equal(ctrl.playHumanMove(12), true);
  await new Promise((r) => setTimeout(r, 80));
  assert.equal(ctrl.getState().snapshot.moveCount, 2);
  assert.ok(aiCalls >= 1);

  // Undo in H-vs-A pops 2 plies back to empty board, human to move
  ctrl.undo();
  assert.equal(ctrl.getState().snapshot.moveCount, 0);
  assert.equal(ctrl.getState().isHumanTurn, true);

  // AI-vs-AI paused step execution
  await ctrl.newGame({
    boardSize: 5,
    komi: 2.5,
    blackSpec: { id: "det-ai", config: {} },
    whiteSpec: { id: "det-ai", config: {} },
    autoStart: false,
  });
  assert.equal(ctrl.getState().status, "paused");
  await ctrl.stepOnce();
  assert.equal(ctrl.getState().snapshot.moveCount, 1);
  assert.equal(ctrl.getState().status, "paused");

  // Step through until double-pass ends the game (moveCount >= 3 -> both pass)
  for (let i = 0; i < 6 && ctrl.getState().status !== "gameover"; i++) {
    await ctrl.stepOnce();
  }
  assert.equal(ctrl.getState().status, "gameover");
  const goState = ctrl.getState();
  assert.ok(goState.resultInfo, "Expected structured resultInfo on gameover");
  // Moves 1..3: B@A1, W@B1, B@C1 -> B=2.0, W=1.0+komi(2.5)=3.5 -> WHITE wins!
  assert.equal(goState.resultInfo.winner, WHITE);
  assert.equal(goState.resultInfo.loser, BLACK);
  assert.equal(goState.resultInfo.reason, "score");
  assert.ok(goState.resultInfo.headline.includes("White Wins by"));
  assert.ok(goState.resultInfo.summary.includes("DetAI"));

  const sgf = ctrl.exportSgf();
  assert.ok(sgf.startsWith("(;GM[1]FF[4]") && sgf.includes("SZ[5]") && sgf.includes("KM[2.5]"));

  // Verify resignCurrent in Human-vs-AI always resigns the HUMAN even during AI's turn
  await ctrl.newGame({
    boardSize: 5,
    komi: 2.5,
    blackSpec: { id: "human", config: {} },
    whiteSpec: { id: "det-ai", config: {} },
  });
  ctrl.playHumanMove(12); // Resolve human promise; let GameController start White's AI turn
  await new Promise((r) => setTimeout(r, 2));
  assert.equal(ctrl.getState().snapshot.toPlay, WHITE);
  ctrl.resignCurrent();
  const rState = ctrl.getState();
  assert.equal(rState.status, "gameover");
  assert.equal(rState.resignedBy, BLACK, "Human (Black) must be the one who resigned during AI turn");
  assert.equal(rState.resultInfo.winner, WHITE);
  assert.equal(rState.resultInfo.loser, BLACK);
  assert.equal(rState.resultInfo.shortCode, "W+R");
  assert.equal(rState.resultInfo.headline, "White Wins by Resignation");

  await ctrl.dispose();
});

test("runPureMcts backprop returns consistent Black winrate regardless of side to play", () => {
  // Unconditionally alive winning Black position on 5x5: rows 0..2 with two corner eyes at (0,0) and (0,4)
  const b = new GoBoard(5, 2.5);
  const bMoves = [
    1, 2, 3,
    5, 6, 7, 8, 9,
    10, 11, 12, 13, 14,
  ];
  for (const a of bMoves) {
    b.grid[a] = BLACK;
  }
  b.grid[24] = WHITE;
  b.toPlay = BLACK;
  const resB = runPureMcts(b, { numSims: 80 });
  assert.ok(resB.blackWinrate > 0.75, `Expected B winrate > 0.75 with B to play, got ${resB.blackWinrate}`);

  b.toPlay = WHITE;
  const resW = runPureMcts(b, { numSims: 80 });
  assert.ok(resW.blackWinrate > 0.75, `Expected B winrate > 0.75 with W to play, got ${resW.blackWinrate}`);
});
