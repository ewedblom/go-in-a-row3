# Implementation Plan: Strong Singleplayer Bot for Go-in-Row (Deployed App)

**Repo:** `/Users/axelh/Documents/go-in-row`, branch `fix/multiplayer-ui` (deployed on Railway from `railway`-lineage code).
**Scope:** server/ (Node 18 + express + socket.io) and client/ (CRA). Do NOT touch `backend/` or `frontend/` (dead scaffolding).
**Chosen approach:** Native JS port of the Python MixNet-pattern evaluation + iterative-deepening alpha-beta (the engine that beat the repo's NN 100–0 in `match_results.json`), running in a `worker_threads` worker, integrated as a bot pseudo-player. No new services, no native npm deps, nixpacks/railway.json unchanged.

---

## 0. Facts the plan is built on

### 0.1 There is no bot today
- Games start only when 2 human sockets fill a room (`server/src/socket/index.js:197-203` → `gameHandlers.startGame`).
- `GameRegistry` registers only `tic-tac-toe` (3x3, win 3) and `go-in-row` (13x13, win 5), both exactly 2 players.
- Client `Lobby.js` create modal sends only `{ roomName, gameType }`. No bot UI anywhere.

### 0.2 AI reference code lives on the `model-showdown` branch (NOT on this branch)
Retrieve read-only copies with `git show model-showdown:<path>` (do not merge the branch):
- `algorithms/alpha_beta.py` — iterative deepening, transposition table (EXACT/LOWER/UPPER flags), PV-move ordering, center-proximity ordering, radius-2 candidate generation, wall-clock time limit.
- `algorithms/MixNet.py` — pattern codebook over 5-cell windows in all 4 directions (five=100000, four=5000, open three=2000, …), “spoon” patterns (+4000), captures worth ±5000/stone.
- `logic/game_logic.py` — fast bytearray board (reference for the FastBoard port, but rules differ, see 0.3).
- `simulate_match.py` — match harness to adapt for benchmarking.
- `algorithms/MCTS.py` (weak vanilla MCTS) and `ml/*` (NN lost 0–100 to alpha-beta; `model.bin.gz` weights not in repo; `ml/model.pth` is a small self-play checkpoint) — **not used**.

### 0.3 Deployed rules the bot MUST follow (they differ from the Python code)
Source of truth: `server/src/game/GoInRowEngine.js`.

| Rule | Deployed engine (target) | Python `GoRowGame` (reference only) |
|---|---|---|
| Board | **13x13** (`boardSize:13`) | 15x15 default |
| Ko | `koPoint`: after ANY single-stone capture, that one point is forbidden for the next move only | full previous-board snapshot comparison |
| Suicide | Forbidden **unless the move wins** (win checked before suicide, `processMove` lines 98–109) | always forbidden |
| Win | ≥5 in a row, checked only around `lastMove` | ≥5, full-board scan |
| Draw | **None** (board can deadlock; known gap) | `is_full()` |
| Captures | BFS group + liberty count (same idea) | same |

The FastBoard port must replicate the **left column exactly**, verified by a fuzz parity test (Phase 5).

### 0.4 Existing flow details the integration relies on
- `createRoom` already puts the creator into `room.players` and joins the socket to the room (`index.js:101-115`).
- `GameRoom` re-emits `joinRoom` on mount; the rejoin path (`index.js:152-169`) returns `{ room, game }` in the ack, so a game started before the client reaches `/game/:roomId` is still delivered.
- `processGameMove(io, roomId, move, userId, rooms)` is the single mutation entry point and emits `gameUpdate`/`gameOver` — the bot will submit moves through it, exactly like a human.
- Known pre-existing bug that bot rooms will trigger often: `leaveRoom` (`index.js:310`) sends a bogus `{type:'interrupt'}` pseudo-move **and passes `socket` where `io` is expected**; if the leaver is the current-turn player in go-in-row, `GoInRowEngine.isValidMove` evaluates `gameState.board[undefined][undefined]` → uncaught TypeError → process crash risk. Fixed in Phase 1.

---

## Phase 1 — Server hardening + bot room lifecycle (~1.5 days)

### 1.1 Fix the interrupt crash (prerequisite)
**Modify `server/src/socket/index.js`** `leaveRoom()`:
- Delete the `processGameMove(socket, roomId, {type:'interrupt'}, …)` call.
- **Modify `server/src/socket/gameHandlers.js`**: add and export
  ```js
  function interruptGame(io, roomId, rooms) // sets activeGames state.status='interrupted', deletes activeGames entry, no engine call
  ```
- `leaveRoom` calls `gameHandlers.interruptGame(io, roomId, rooms)` then emits `gameInterrupted` as before.

### 1.2 Bot identity
**Create `server/src/bot/index.js`** exporting a `botManager` singleton:
```js
botManager.createBotPlayer(difficulty) // -> { userId: `bot:${uuidv4()}`, username: `Bot (${difficulty})`, isBot: true, botDifficulty: difficulty }
botManager.isBotUserId(userId)         // -> userId.startsWith('bot:')
botManager.requestMove({ roomId, gameType, gameState, botUserId, difficulty }) // -> Promise<{row,col} | {position}>
botManager.cancel(roomId)              // abort pending request for a room
botManager.cleanup(roomId)             // drop per-room transposition table + pending requests
```
Bots never register a session, never chat, and hold no socket.

### 1.3 createRoom: `vsBot` support
**Modify `server/src/socket/index.js`** `createRoom` handler:
- Accept payload `{ roomName, maxPlayers = 2, gameType = 'tic-tac-toe', vsBot = false, botDifficulty = 'hard' }`. Validate `botDifficulty ∈ {'easy','medium','hard'}` (default `'hard'` on anything else).
- If `vsBot`: after building the room, push `botManager.createBotPlayer(botDifficulty)` into `room.players`, set `room.hasBot = true`, `room.botDifficulty = botDifficulty`.
- Room is now full at creation, so after the ack: `setTimeout(() => gameHandlers.startGame(io, roomId, rooms), 300)` (mirrors the existing 200ms pattern; the client’s `joinRoom` rejoin-ack independently delivers the running game, so ordering is safe either way).

### 1.4 Hide bot rooms from the public lobby
Add a helper in `index.js`:
```js
const publicRooms = () => Array.from(rooms.values()).filter(r => !r.hasBot);
```
Use it at every `roomsList` emission site (`createRoom`, `joinRoom`, `leaveRoom`, and `gameHandlers.processGameMove`’s finish branch — pass the helper or filter there too) and in the `getRooms` ack. Bot rooms are private to their creator.

### 1.5 Bot room teardown
**Modify `leaveRoom()`**: after removing the leaver, if every remaining player has `isBot === true`, then `botManager.cancel(roomId)`, `botManager.cleanup(roomId)`, `gameHandlers.cleanupGame(roomId)`, `rooms.delete(roomId)`. (A bot must never keep a room alive.)
**Modify `gameHandlers.cleanupGame`/`restartGame`** to call `botManager.cancel(roomId)` before deleting/replacing the active game.

### 1.6 Bot turn scheduling
**Modify `server/src/socket/gameHandlers.js`**: add
```js
function maybeScheduleBotMove(io, roomId, rooms) {
  const gameState = activeGames.get(roomId);
  if (!gameState || gameState.status !== 'playing') return;
  const bot = gameState.players.find(p => p.isBot);
  if (!bot || gameState.currentTurn !== bot.userId) return;
  const token = gameState; // object identity token; every accepted move swaps the stored object
  botManager.requestMove({ roomId, gameType: gameState.type, gameState, botUserId: bot.userId, difficulty: bot.botDifficulty })
    .then(move => {
      if (activeGames.get(roomId) !== token) return;            // game restarted/left/finished meanwhile
      const result = processGameMove(io, roomId, move, bot.userId, rooms);
      if (result && result.error) {                              // belt-and-braces fallback
        const engine = activeGames.get(roomId)?._engine;
        const legal = engine?.getValidMoves(activeGames.get(roomId), bot.userId) || [];
        if (legal.length) processGameMove(io, roomId, legal[0], bot.userId, rooms);
      }
    })
    .catch(err => console.error('[bot] move request failed', roomId, err));
}
```
Call it (a) at the end of `startGame` after emitting `gameStarted`, and (b) at the end of `processGameMove` after emitting `gameUpdate` when status is still `'playing'`. With one human + one bot there is no recursion loop. Strip `isBot` nothing — it is harmless and useful to the client; but keep making sure `_engine` handling is unchanged.

### 1.7 Socket contract changes (summary)
- `createRoom` payload gains optional `vsBot: boolean`, `botDifficulty: 'easy'|'medium'|'hard'`.
- `Room` objects gain `hasBot`, `botDifficulty`; the bot entry in `players[]`/game `players[]` carries `isBot: true`.
- No new events required. Optional nicety: emit `botThinking` `{ roomId }` to the room when a request starts (client shows a spinner); document it if added.

---

## Phase 2 — Go-in-Row engine port (~2 days)

All files under **`server/src/bot/goInRow/`**. Pure CommonJS, no deps.

### 2.1 `FastBoard.js` — deployed-rules board on typed arrays
```js
class FastBoard {
  constructor(size = 13)                    // board: Int8Array(size*size), 0 empty / 1 / 2
  static fromGameState(gameState)           // maps 2D null|1|2 board, koPoint {row,col}|null,
                                            // capturedPieces {'1','2'}, currentPlayer via
                                            // players.find(p=>p.userId===currentTurn).playerNumber
  clone()                                   // Int8Array copy — used for child nodes (mirror alpha_beta.py’s copy-based search)
  isLegal(r, c, player)                     // deployed semantics: in-bounds, empty, not koPoint;
                                            // simulate place+captures on a scratch buffer;
                                            // if resulting line >=5 → legal (suicide-win exception);
                                            // else if own group has 0 liberties && 0 captures → illegal
  play(r, c, player)                        // assumes legal; applies captures (BFS groups, liberty count);
                                            // sets koPoint = captured[0] iff exactly 1 stone captured, else null;
                                            // returns { capturedCount, win: bool, winLine }
  checkWinFrom(r, c)                        // 4-direction scan from last move, >=5
  candidates(radius = 2)                    // empty cells within radius of any stone, filtered by isLegal;
                                            // center cell if board empty; fall back to all legal cells
  hashKey()                                 // TT key — see 2.3
}
```
Implementation notes:
- BFS with a reusable `Int32Array` queue + `Uint8Array` visited mask (allocated once per FastBoard) — no string keys like the engine uses.
- Reproduce the deployed ko exactly: **any** single-stone capture sets `koPoint`, cleared by the next move. Do not “fix” it to real Go ko — the bot must match the referee.

### 2.2 `evaluate.js` — MixNet port
```js
function evaluate(fastBoard) // -> number, positive favours player 1
```
- Port the 22-entry pattern codebook from `algorithms/MixNet.py` verbatim (five=±100000, closed four=±5000, open three=±2000, …). Scan every 5-window of every row, column, and both diagonals (length ≥5).
- Port `_evaluate_spoons` (4 handle patterns, ±4000).
- Add `+5000 * captures[1] − 5000 * captures[2]`.
- Keep it a pure function of FastBoard first; only micro-optimise (incremental line caching) if the Phase 5 benchmark shows eval dominating profile — at 13x13 a full scan is ~2,000 window lookups, cheap in JS.

### 2.3 `search.js` — iterative-deepening alpha-beta with TT
```js
function chooseMove(fastBoard, opts)
// opts: { maxDepth, timeBudgetMs, tt: Map, rng }  -> { row, col, depthReached, nodes, ms }
```
Port `algorithms/alpha_beta.py` with these deliberate corrections:
1. **TT key must include side-to-move and koPoint** (the Python version keyed on board bytes only — with captures, the same position can occur with either side to move; ko changes legality). Key: `latin1 string of board bytes + '|' + player + '|' + koIndex` (169-byte string; upgrade to Zobrist only if profiling demands).
2. **Only trust fully-completed depths**: keep `bestMove` from the last iteration that finished inside the budget; discard partial-iteration results (the Python fallback could return a half-searched move).
3. Immediate-win / must-block pre-pass at the root: if any candidate wins now, play it; if the opponent has a winning reply square, restrict root candidates to blocking/winning moves.
4. Move ordering: TT/PV move first, then win-in-1, then capture moves, then center proximity (as Python). Optional: killer moves per ply.
5. Time check every 512 nodes via `performance.now()` (not per node).
6. TT size cap: clear when `tt.size > 1_000_000` (mirrors Python); TT lives per room in `botManager` so it persists across moves within one game, and dies on `cleanup(roomId)`.

### 2.4 `server/src/bot/ticTacToe.js`
```js
function chooseMove(board /* 9-array of 'X'|'O'|null */, symbol, difficulty) // -> { position }
```
- `hard`: full negamax (perfect play, 9 cells — trivial).
- `medium`: win-if-possible, else block, else center > corner > edge.
- `easy`: win-if-possible else uniform random legal.

### 2.5 `server/src/bot/worker.js` + manager plumbing
- `worker.js`: `parentPort.on('message', ({ requestId, gameType, snapshot, difficulty, timeBudgetMs }) => …)` — rebuilds FastBoard from a plain snapshot `{ board: number[169] (0/1/2), size, currentPlayer, koIndex, captures }`, runs the right engine, posts `{ requestId, move, stats }`.
- `botManager` (from 1.2) internals: one persistent worker (`BOT_WORKERS` env, default 1), FIFO queue of pending requests keyed by `requestId`; per-request timeout = `timeBudgetMs + 2000` → on timeout or worker crash, respawn worker, resolve with `null` (caller falls back to `engine.getValidMoves()[0]`, see 1.6).
- Serializing all bot games through one worker caps CPU on Railway’s shared vCPU; under queue pressure shrink budgets: `effectiveBudget = baseBudget / max(1, queueLength)`.
- Add a human-feel delay floor: resolve no earlier than 600ms after request (easy/medium) / 400ms (hard) so instant replies don’t feel robotic.

---

## Phase 3 — Difficulty design (~0.5 day)

| Level | Go-in-Row | Tic-tac-toe | Pacing |
|---|---|---|---|
| `easy` | 1-ply MixNet greedy over `candidates(1)`; always take an immediate win; otherwise sample uniformly from the top-3 scored moves (misses some blocks by design) | random + win-if-possible | 600–1200ms delay |
| `medium` | ID alpha-beta, `maxDepth: 2`, `timeBudgetMs: 400`, win/block pre-pass on | win/block/center heuristic | ≥600ms |
| `hard` | ID alpha-beta, `maxDepth: 6`, `timeBudgetMs: 1500` (env `BOT_MAX_TIME_MS` override), persistent per-room TT | perfect negamax | ≥400ms |

Difficulty is fixed at room creation (stored on the bot player object); rematches (`restartGame`) keep it because the bot stays in `room.players`.

---

## Phase 4 — Client UI (~1 day)

### 4.1 `client/src/components/Lobby.js`
- Create-room modal: add an **Opponent** radio group — “Against a friend” (default) / “Against the computer” — and, when bot is selected, a difficulty `<select>` (Easy/Medium/Hard, default Hard).
- State: `const [opponentType, setOpponentType] = useState('human'); const [botDifficulty, setBotDifficulty] = useState('hard');`
- `handleCreateRoom` payload becomes `{ roomName, gameType, vsBot: opponentType === 'bot', botDifficulty }`.
- No lobby-list change needed (server already filters bot rooms out of `roomsList`/`getRooms`).

### 4.2 `client/src/components/GameRoom.js`
- Player list: render a 🤖 badge (and the difficulty) for players with `isBot` (available on both `room.players` and `game.players`).
- Turn banner: when `game.currentTurn` belongs to the bot player, show “Bot is thinking…” instead of the opponent-turn label (pure derivation from existing state; no new events needed — `gameUpdate` arrives when the bot moves).
- The rest works unchanged: bot moves arrive as normal `gameUpdate`/`gameOver`; rematch (`restartGame`) already works for the creator.

---

## Phase 5 — Testing (~1 day)

### 5.1 Rules parity fuzz test (blocking gate)
**Create `server/test/fastboard-parity.test.js`** (run with `node --test`):
- Play 500 random games: at each step, pick a uniformly random move that `FastBoard.isLegal` accepts; apply it BOTH to the FastBoard and through `GoInRowEngine.processMove` on a parallel gameState.
- Assert after every move: identical boards, `capturedPieces`, `koPoint`, win/finished status, winner.
- Also assert the negative direction: for each position, sample 20 random cells and check `FastBoard.isLegal === engine.isValidMove(+suicide path)` agreement (this catches ko/suicide divergence the positive path would miss).

### 5.2 Tactical unit tests
**Create `server/test/bot-tactics.test.js`**: hard bot must (a) complete an open four, (b) block an opponent four, (c) block an open three at depth ≥2, (d) refuse the koPoint, (e) take a winning suicide-exception move, (f) exploit a capture that breaks an opponent line. Tic-tac-toe hard must never lose from empty board vs a perfect-play script.

### 5.3 Strength benchmark vs the proven Python engine (release gate for `hard`)
- **Create `server/src/bot/cli.js`**: line protocol — reads one JSON `{board, size, currentPlayer, koIndex, captures, difficulty, timeBudgetMs}` per line on stdin, writes `{row, col}` per line on stdout.
- **Create `tools/pit_js_vs_python.py`** (adapted from `model-showdown:simulate_match.py`): materialise the Python reference files with `git show model-showdown:{logic/game_logic.py,algorithms/alpha_beta.py,algorithms/MixNet.py} > tools/ref/…`; referee with `GoRowGame(size=13)`; Python `AlphaBetaPlayer(depth=4, max_time=1.0)` vs the JS bot via the CLI subprocess; alternate colors. (Ko-rule divergence between referee and JS bot is rare; if the referee rejects a JS move, request the JS bot’s next-best — log occurrences; they should be <1/game.)
- **Acceptance:** hard ≥55% score over 50 games vs `AlphaBetaPlayer(depth=4, max_time=1.0)`; hard beats medium ≥80%; medium beats easy ≥80%.

### 5.4 Latency / event-loop test
While a hard bot is thinking, `GET /health` must respond in <100ms and a concurrent human game must accept moves normally (proves worker isolation). p95 bot move latency < 2s.

### 5.5 Manual E2E
`npm run dev:server` + `npm run dev:client`: create bot room at each difficulty for both game types; play to win, loss; rematch; leave mid-game (room must vanish, no crash — regression test for 1.1/1.5); refresh mid-game (known reconnect limitations are pre-existing, not in scope).

---

## Phase 6 — Rollout on Railway (~0.5 day)

1. Land on the working branch, PR into the deploy lineage (`railway`) once Phases 1–5 gates pass. `nixpacks.toml` / `railway.json` / root `package.json` need **no changes** (no new build steps, `worker_threads` is Node core; only `server/src/bot/**` and small diffs elsewhere).
2. Env knobs (all optional, read in `botManager`): `BOT_ENABLED` (default true; if false, `createRoom` rejects `vsBot` with `{error:'Bot play is disabled'}`), `BOT_MAX_TIME_MS` (hard budget, default 1500), `BOT_WORKERS` (default 1).
3. Deploy → smoke-test on the Railway URL (one bot game per difficulty).
4. Watch logs for the added per-move line: `[bot] room=<id> diff=hard depth=5 nodes=48211 ms=1420 queue=0`. If CPU pressure appears (many concurrent bot games), lower `BOT_MAX_TIME_MS` — no redeploy of code needed.
5. Rollback story: `BOT_ENABLED=false` disables new bot rooms instantly; existing code paths for human rooms are untouched except the `leaveRoom` crash fix (a strict improvement).

---

## Risks & mitigations
| Risk | Mitigation |
|---|---|
| FastBoard diverges from GoInRowEngine → bot proposes illegal moves or misses legal ones | Phase 5.1 fuzz parity gate + runtime fallback to `engine.getValidMoves()[0]` (1.6) |
| Event-loop blocking on shared Railway vCPU | All search in worker thread; single-worker FIFO queue; adaptive budget under queue pressure |
| Memory growth (TT per room) | 1M-entry cap with clear (as Python); TT dropped on `cleanup(roomId)`; bot rooms deleted when human leaves |
| Worker crash / hang | Per-request timeout → respawn + fallback move; error → `gameError` never blocks the human |
| Board deadlock (engine has no draw/pass) | Pre-existing gap; bot fallback plays any legal move; optional follow-up: add draw detection to `GoInRowEngine` when `getValidMoves` is empty for the side to move |
| Bot too strong/weak feels bad | Three difficulties; Phase 5.3 calibration numbers; easy uses top-3 sampling for fallibility |

## Effort summary
Phase 1: 1.5d · Phase 2: 2d · Phase 3: 0.5d · Phase 4: 1d · Phase 5: 1d · Phase 6: 0.5d — **~6.5 dev days**.
Stretch (post-ship): threat-space (VCF/VCT) forcing-move search inside `search.js` for +1–2 days → substantially deeper tactical strength; later, an ONNX value-net evaluator could replace MixNet if a 13x13 net is ever trained (`ml/model.pth` and the missing `model.bin.gz` are not usable as-is).

## File manifest
**Create:** `server/src/bot/index.js`, `server/src/bot/worker.js`, `server/src/bot/goInRow/FastBoard.js`, `server/src/bot/goInRow/evaluate.js`, `server/src/bot/goInRow/search.js`, `server/src/bot/ticTacToe.js`, `server/src/bot/cli.js`, `server/test/fastboard-parity.test.js`, `server/test/bot-tactics.test.js`, `tools/pit_js_vs_python.py` (+ `tools/ref/` extracted Python reference files, git-ignored).
**Modify:** `server/src/socket/index.js` (createRoom vsBot, publicRooms filter, leaveRoom fix + bot teardown), `server/src/socket/gameHandlers.js` (interruptGame, maybeScheduleBotMove hooks, botManager cancel on cleanup/restart), `client/src/components/Lobby.js` (opponent/difficulty UI + payload), `client/src/components/GameRoom.js` (bot badge, thinking banner).
**Untouched:** `server/src/game/*` engines (except optional draw-detection follow-up), `backend/`, `frontend/`, deploy configs.