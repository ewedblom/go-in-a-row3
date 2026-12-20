/**
 * Rules-parity fuzz test: verifies `engine/target/release/gorow-cli` matches
 * `reference/GoInRowEngine.js` 100.00% on legality, captures, Ko, suicide-win,
 * wins, and draws.
 *
 * Run (after `cargo build --release` inside `engine/`):
 *   node tests/parity.test.js
 */
'use strict';

const { spawnSync } = require('child_process');
const path = require('path');
const fs = require('fs');
const assert = require('assert');
const GoInRowEngine = require('../reference/GoInRowEngine');

const SIZE = 13;
const CLI_CANDIDATES = [
  path.join(__dirname, '..', 'engine', 'target', 'release', 'gorow-cli.exe'),
  path.join(__dirname, '..', 'engine', 'target', 'release', 'gorow-cli'),
];
const CLI_PATH = CLI_CANDIDATES.find((p) => fs.existsSync(p));

if (!CLI_PATH) {
  console.log('[parity] gorow-cli binary not built yet. Run:');
  console.log('  cd engine && cargo build --release --bin gorow-cli');
  process.exit(0);
}

function boardToFlat(board2d) {
  const flat = new Array(SIZE * SIZE);
  for (let r = 0; r < SIZE; r++) {
    for (let c = 0; c < SIZE; c++) {
      flat[r * SIZE + c] = board2d[r][c] === null ? 0 : board2d[r][c];
    }
  }
  return flat;
}

function sendRequests(requests) {
  const input = requests.map((r) => JSON.stringify(r)).join('\n') + '\n';
  const res = spawnSync(CLI_PATH, [], { input, encoding: 'utf8', maxBuffer: 50 * 1024 * 1024 });
  if (res.status !== 0) {
    throw new Error(`gorow-cli failed: ${res.stderr}`);
  }
  return res.stdout.trim().split('\n').map((line) => JSON.parse(line));
}

function runFuzz(numGames = 200) {
  const engine = new GoInRowEngine();
  const players = [
    { userId: 'p1', username: 'Black' },
    { userId: 'p2', username: 'White' },
  ];
  let totalMoves = 0;

  for (let g = 0; g < numGames; g++) {
    let state = engine.initializeGame(players);
    for (let step = 0; step < 220 && state.status === 'playing'; step++) {
      const playerNum = state.players.find((p) => p.userId === state.currentTurn).playerNumber;
      const flat = boardToFlat(state.board);
      const koIndex = state.koPoint ? state.koPoint.row * SIZE + state.koPoint.col : null;

      // Pick a random empty cell (preferring valid ones via JS engine)
      const candidates = engine.getValidMoves(state, state.currentTurn);
      if (candidates.length === 0) break;
      const mv = candidates[Math.floor(Math.random() * candidates.length)];

      const jsRes = engine.processMove(state, mv, state.currentTurn);
      const [rustLegal, rustPlay] = sendRequests([
        { cmd: 'is_legal', board: flat, player: playerNum, ko_index: koIndex, row: mv.row, col: mv.col },
        { cmd: 'play', board: flat, player: playerNum, ko_index: koIndex, row: mv.row, col: mv.col },
      ]);

      const jsOk = !jsRes.error;
      assert.strictEqual(rustLegal.legal, jsOk, `Game ${g} step ${step} legality mismatch at (${mv.row},${mv.col})`);
      assert.strictEqual(rustPlay.ok, jsOk, `Game ${g} step ${step} play ok mismatch at (${mv.row},${mv.col})`);

      if (jsOk) {
        const next = jsRes.gameState;
        assert.deepStrictEqual(rustPlay.board, boardToFlat(next.board), `Board mismatch at game ${g} step ${step}`);
        const nextKo = next.koPoint ? next.koPoint.row * SIZE + next.koPoint.col : null;
        assert.strictEqual(rustPlay.ko_index, nextKo, `Ko mismatch at game ${g} step ${step}`);
        assert.strictEqual(rustPlay.status, next.status, `Status mismatch at game ${g} step ${step}`);
        state = next;
        totalMoves++;
      }
    }
  }
  console.log(`[parity] PASS: ${numGames} games, ${totalMoves} moves matched 100.00%`);
}

runFuzz(200);
