# Bots

How computer players work in Go in Row v2, and how to plug in a different
engine. Read docs/ARCHITECTURE.md first for the overall layout.

```
                        ┌──────────────── server/src/bots ────────────────┐
 lobby / challenges ──► │ keeper.ts   keeps the lobby lively (seeks,       │
                        │             showcase games, accepts human seeks) │
 "play the computer" ─► │ routes.ts   GET /api/bots, POST /api/bots/:u/play│
                        │ roster.ts   the 8 house bots: name, level, brain │
                        │ runner.ts   plays every bot turn: pacing, offers,│
                        │             chat, fallback moves                 │
                        │     │ asks for a move                            │
                        │     ▼                                            │
                        │ brain.ts    BotBrain interface + registry        │
                        │ builtinBrain.ts ─► worker.ts (worker threads)    │
                        └──────────────────────────┬──────────────────────┘
                                                   ▼
                          shared/src/ai   the search engine (also runs in the
                                          browser for the analysis board)
```

## Three layers

**Brains** only choose moves. A brain gets a position, a strength level and
a time budget and answers with a move index. It knows nothing about games,
clocks, chat or the database. The built-in brain (`'builtin'`) runs the
shared AI in worker threads; any other engine can be registered next to it.

**The runner** (`runner.ts`) plays the house bots' turns in every game they
are in. Whenever a bot is to move it asks the bot's brain for a move within
a budget (from `suggestedThinkTime`, capped by the clock), waits a
human-like pacing delay alongside, double-checks that the move is legal and
submits it. If the brain fails, times out (hard limit 2 × budget + 1 s, less
when the clock or the first-move deadline is closer) or
returns an illegal move, the runner plays its own safe fallback (win in one,
block a five, else a nearby move). Any change to the game — a move, a
takeback, the end — aborts the pending request through its `AbortSignal`.
The runner also answers draw/takeback/rematch offers, claims victory when a
human abandons and says "good luck" / "good game".

**The roster and the keeper** decide who plays. `roster.ts` defines the
eight house bots (ordinary user rows with `is_bot = true`, always shown with
a BOT tag): each has a name, a level 1–8, a pacing and a `brain` id.
`keeper.ts` keeps the lobby alive on a small server: a few bot seeks with
varied time controls that churn every few minutes, one or two
correspondence seeks, two bot-vs-bot showcase games to watch, and a bot of
similar rating accepting a human seek that allows bots after 30–60 s.
`routes.ts` serves "play with the computer".

| Level | House bot | Built-in strength |
| --- | --- | --- |
| 1 | Pebble | 1-ply, very noisy, misses a four ~30 % of the time and a win in one ~10 % |
| 2 | Moss | 2-ply, noisy, misses a four ~15 % |
| 3 | Heron | 2-ply + four-resolution, still makes clear mistakes |
| 4 | Juniper | 3-ply, occasional slips |
| 5 | Basalt | 4-ply, never misses a four |
| 6 | Kestrel | up to 6-ply, small randomness |
| 7 | Obsidian | up to 9-ply, almost no randomness |
| 8 | Tengen | full strength within the time budget |

Each level beats the one below it clearly in bot-vs-bot games. Bots start
at rating 800 + 160 × level and then earn their rating like everybody else.

## The BotBrain interface

`server/src/bots/brain.ts`:

```ts
export interface MoveRequest {
  gameId: string;
  moves: string[];          // moves so far, as coordinates ("G7")
  position: Position;       // position after `moves`; the bot is to move
  color: Color;
  level: number;            // 1–8
  timeControl: TimeControl;
  remainingMs: number | null; // bot's clock (real-time games), else null
  timeBudgetMs: number;     // how long the brain may think
}

export interface BotBrain {
  readonly id: string;
  /** A legal move index for `req.position`, or null to resign. */
  chooseMove(req: MoveRequest, signal: AbortSignal): Promise<number | null>;
  /** Optional: free resources tied to a finished game. */
  forgetGame?(gameId: string): void;
}

registerBrain(brain); getBrain(id); listBrains();
```

Contract:

- Return a **legal** move index (`y * size + x`, see shared/src/engine.ts) or
  `null` to resign. Use `isLegal(position, move)` from `@gir/shared` if your
  engine might be wrong — the runner checks anyway and substitutes its
  fallback for an illegal move.
- Respect `timeBudgetMs`. Past the runner's hard limit your answer is ignored.
- When `signal` fires, stop working and reject (any error). The runner
  aborts after every request, including answered ones: an abort that comes
  after you resolved must be harmless.
- Never block the event loop for more than a few milliseconds: search in a
  worker thread or another process.
- `forgetGame` is called when a game ends; use it to drop per-game state
  (for example a search tree kept between moves).

## The built-in brain

`builtinBrain.ts` runs `chooseMove()` from shared/src/ai in a pool of
worker threads (`worker.ts`):

- `BOT_WORKERS` sets the pool size (default 1, at most 2). Workers start on
  the first request, never keep the process alive and retire after 10 idle
  minutes. Requests queue first-in first-out.
- Abort: the promise rejects at once, a shared stop flag
  (`SharedArrayBuffer`) cuts the worker's search short, and the late answer
  is dropped — the worker is free again within milliseconds.
- A request may run for its budget + 2 s; after that the worker is
  replaced and a quick in-thread move (60 ms, 2-ply) is returned. A crashed
  worker is respawned the same way. Three failures within a minute switch to
  in-thread quick moves for five minutes, so a broken install degrades
  instead of crash-looping.
- Development runs `src/bots/worker.ts` through tsx (`--import tsx`);
  production runs `dist/bot-worker.js`, which `server/build.mjs` bundles next
  to `dist/index.js`. `resolveWorkerSpec()` picks the right one.

`createBuiltinBrain()` brains share one pool; `shutdownBuiltinBrain()` stops
it (graceful shutdown, tests).

## The engine (shared/src/ai)

Pure TypeScript, no Node or DOM APIs, so the same code runs in Node worker
threads and in browser Web Workers.

```ts
analyze(pos, { timeMs?, maxDepth?, multiPv?, shouldStop? }): AnalysisResult
chooseMove(pos, level, { timeMs?, maxDepth?, random?, shouldStop? }): number | null
suggestedThinkTime(level, remainingMs | null, incrementMs): number
formatScore(score) /* "+1.4", "#3" */, forcedWinIn(score), winChance(score)
WIN_SCORE, MATE_BOUND, MIN_LEVEL, MAX_LEVEL
```

Scores are from the side to move's point of view: 100 ≈ a clear edge, and
`±(WIN_SCORE − plies)` is a forced five found by the search (`|score| ≥
MATE_BOUND`). `chooseMove` always returns a legal move (verified with the
rules engine) unless there is none.

Inside:

- `board.ts` — a mutable board with typed arrays, make/unmake with capture
  undo, 2×32-bit Zobrist hashing (stones, side to move, ko point, capture
  counts). It mirrors shared/src/engine.ts exactly; a randomized parity test
  (`board.test.ts`) plays thousands of moves on both.
- `patterns.ts` — for every empty point, direction and colour the shape a
  stone there would make (five, straight four, four, open three, three,
  twos), precomputed for every 9-cell neighbourhood, so shapes update with a
  few table lookups per move. Points get values; forks (double four, four +
  open three, double open three) get bonuses.
- Evaluation — both sides' point values (the opponent's decisive threats
  count partly: we move first), capture dynamics specific to this game
  (groups in atari: what capturing them would remove from lines and reopen
  for us, and the cost of our own groups in atari) and, mildly, stones
  captured so far.
- `search.ts` — iterative-deepening negamax with alpha-beta, principal
  variation search, a transposition table, killer and history ordering, late
  move reductions and candidate pruning (points within distance 2 of a
  stone, best few by value). Game rules drive the tactics: a side that can
  complete five wins at once; a side facing a five point may only block it
  or capture a stone of the line (`genDefenses`, verified move by move; none
  → lost); forced single replies are extended; the quiescence search plays
  out sequences of fours (and captures that answer them).
- Levels (`index.ts`) set depth, time share, randomness and deliberate
  mistakes. Randomness only comes from `opts.random`, so tests can seed it.

Typical speed in Node: ~200k positions per second; depth 6–8 on a
mid-game position in one second.

## The analysis board engine

The analysis board runs `analyze()` in a browser Web Worker
(client/src/features/analysis/engine.worker.ts) with growing budgets
(300 ms → 1 s → 3 s) and shows the score, the best line and three
candidate moves (`multiPv: 3`), each with its own line. The transposition
table lives as long as the worker, so the longer budgets build on the
shorter ones. To stop a search early either terminate the worker (what the
page does) or pass `shouldStop`.

## Plugging in another engine

Pick whichever fits the engine; all three end in the same two steps:

1. Register the brain at startup in `registerBots()` (server/src/bots/index.ts):
   `registerBrain(createMyBrain())`.
2. Point house bots at it in `roster.ts`: `brain: 'my-engine'` on the
   profiles that should use it (keep `level` for strength if your engine
   supports levels; otherwise use it only for display and rating seeds).
   Bots whose brain is not registered fall back to `'builtin'`.

### A. In-process brain (fast engines, < 5 ms per move)

```ts
import { isLegal } from '@gir/shared';
import type { BotBrain } from './brain';

export function createGreedyBrain(): BotBrain {
  return {
    id: 'greedy',
    async chooseMove(req, signal) {
      if (signal.aborted) throw new Error('aborted');
      const move = myQuickEngine(req.position, req.level); // must not block for long
      return move !== null && isLegal(req.position, move) ? move : null;
    },
  };
}
```

### B. Worker-thread brain (JavaScript/TypeScript or WebAssembly engines)

Copy the pattern of `builtinBrain.ts` + `worker.ts`: the worker answers
`{ type: 'think', id, position, level, timeMs }` messages with
`{ type: 'move', id, move }`, and reads a shared stop flag for aborts. The
quickest route for a TypeScript engine is to export a function with the same
signature as `chooseMove(pos, level, { timeMs, shouldStop })` and import it
in a copy of `worker.ts`; `WorkerPool` (exported from builtinBrain.ts)
already handles queueing, timeouts, crashes and aborts. Add the new worker
entry to `server/build.mjs` (`entryPoints`) so production bundles it.

### C. External process (any language), JSON lines

Run the engine as a child process that reads one JSON object per line on
stdin and writes one per line on stdout.

```
→ {"id":1,"cmd":"move","size":13,"moves":["G7","H8"],"toMove":"black","level":8,"timeMs":1500}
← {"id":1,"move":"J9"}          // or {"id":1,"move":null} to resign, {"id":1,"error":"..."}
→ {"id":1,"cmd":"stop"}         // optional: answer as soon as possible
```

Moves are coordinates (`fromCoord`/`toCoord` in shared/src/notation.ts:
columns A–N skipping I, rows 1–13 from the bottom), so the engine only has
to replay the move list with the rules in docs/ARCHITECTURE.md. A Node
adapter:

```ts
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fromCoord, isLegal } from '@gir/shared';
import type { BotBrain } from './brain';

export function createProcessBrain(id: string, command: string, args: string[] = []): BotBrain {
  const child = spawn(command, args, { stdio: ['pipe', 'pipe', 'inherit'] });
  const pending = new Map<number, (reply: { move?: string | null; error?: string }) => void>();
  let nextId = 1;
  createInterface({ input: child.stdout }).on('line', (line) => {
    try {
      const reply = JSON.parse(line);
      pending.get(reply.id)?.(reply);
      pending.delete(reply.id);
    } catch {
      console.warn(`[bots] ${id}: ignoring output line`, line);
    }
  });
  child.on('exit', (code) => {
    for (const done of pending.values()) done({ error: `engine exited (${code})` });
    pending.clear();
  });
  return {
    id,
    chooseMove(req, signal) {
      const reqId = nextId++;
      return new Promise((resolve, reject) => {
        signal.addEventListener('abort', () => {
          pending.delete(reqId);
          child.stdin.write(JSON.stringify({ id: reqId, cmd: 'stop' }) + '\n');
          reject(new Error('aborted'));
        }, { once: true });
        pending.set(reqId, (reply) => {
          if (reply.error) return reject(new Error(reply.error));
          if (reply.move == null) return resolve(null);
          const move = fromCoord(reply.move, req.position.size);
          resolve(move !== null && isLegal(req.position, move) ? move : null);
        });
        child.stdin.write(JSON.stringify({
          id: reqId, cmd: 'move', size: req.position.size, moves: req.moves,
          toMove: req.color, level: req.level, timeMs: req.timeBudgetMs,
        }) + '\n');
      });
    },
  };
}

// registerBrain(createProcessBrain('strong', 'python3', ['engines/strong/main.py']));
```

A production version should also restart the process when it exits, time
out requests that never get an answer, and treat a `null` move for a
position that still has legal moves as an engine bug (the runner then plays
its fallback rather than resigning).

### Testing a brain

`server/src/bots/builtinBrain.test.ts` shows the essentials: legal moves at
several levels, abort before/while/after thinking, crash and timeout
recovery. To compare engines, play them against each other with
`chooseMove`-style functions on random openings, alternating colours — each
level of the built-in AI is a convenient yardstick.
