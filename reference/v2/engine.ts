/**
 * Go in Row — rules engine (pure, immutable, shared by server, client and bots).
 *
 * Rules
 *  - 13×13 board, Black moves first, players alternate placing one stone.
 *  - Captures as in Go: after placing, every opponent group left without
 *    liberties is removed.
 *  - Suicide (a move that leaves your own group without liberties and captures
 *    nothing) is illegal — unless that move completes five in a row.
 *  - Ko: you may not immediately recapture a single stone that just captured
 *    a single stone (it would recreate the previous position). The forbidden
 *    point is exposed as `position.ko` for the side to move.
 *  - Five or more stones in a row (horizontal, vertical, diagonal) wins.
 *  - If the side to move has no legal move, the game is drawn.
 *
 * Board indexing: `idx = y * size + x`, x = column (0 = left), y = row
 * (0 = top). Human coordinates (A1 = bottom-left) live in notation.ts.
 */

export const BOARD_SIZE = 13;
export const WIN_LENGTH = 5;

export type Color = 'black' | 'white';
/** 0 = empty, 1 = black, 2 = white */
export type Stone = 0 | 1 | 2;

export const stoneOf = (c: Color): 1 | 2 => (c === 'black' ? 1 : 2);
export const colorOfStone = (s: 1 | 2): Color => (s === 1 ? 'black' : 'white');
export const opposite = (c: Color): Color => (c === 'black' ? 'white' : 'black');

export type OutcomeReason = 'five' | 'noMoves';

export interface Outcome {
  /** null = draw */
  winner: Color | null;
  reason: OutcomeReason;
  /** Cells of the winning line (for 'five'), ordered along the line. */
  line: number[] | null;
}

export interface Position {
  readonly size: number;
  readonly board: readonly Stone[];
  readonly toMove: Color;
  /** Point the side to move may not play this turn (ko), or null. */
  readonly ko: number | null;
  /** Stones captured BY each color over the whole game. */
  readonly captures: { readonly black: number; readonly white: number };
  readonly lastMove: number | null;
  /** Cells emptied by the last move's captures. */
  readonly lastCaptured: readonly number[];
  /** Number of moves played so far. */
  readonly ply: number;
  /** Set when the position is terminal by rule (five / no legal move). */
  readonly outcome: Outcome | null;
}

export type IllegalReason = 'gameOver' | 'offBoard' | 'occupied' | 'ko' | 'suicide';

export type MoveResult =
  | { ok: true; position: Position; captured: number[] }
  | { ok: false; reason: IllegalReason };

export const ILLEGAL_MESSAGES: Record<IllegalReason, string> = {
  gameOver: 'The game is over.',
  offBoard: 'That point is not on the board.',
  occupied: 'That point is already occupied.',
  ko: 'Ko: you cannot immediately recapture here. Play elsewhere first.',
  suicide: 'Suicide: that stone would have no liberties.',
};

export function initialPosition(size: number = BOARD_SIZE): Position {
  return {
    size,
    board: new Array<Stone>(size * size).fill(0),
    toMove: 'black',
    ko: null,
    captures: { black: 0, white: 0 },
    lastMove: null,
    lastCaptured: [],
    ply: 0,
    outcome: null,
  };
}

const neighborCache = new Map<number, number[][]>();

/** Orthogonal neighbours of every cell, cached per board size. */
export function neighbors(size: number): number[][] {
  let n = neighborCache.get(size);
  if (!n) {
    n = [];
    for (let i = 0; i < size * size; i++) {
      const x = i % size;
      const y = (i - x) / size;
      const list: number[] = [];
      if (y > 0) list.push(i - size);
      if (y < size - 1) list.push(i + size);
      if (x > 0) list.push(i - 1);
      if (x < size - 1) list.push(i + 1);
      n.push(list);
    }
    neighborCache.set(size, n);
  }
  return n;
}

/** The group containing `start` and its liberties. */
export function groupAt(
  board: readonly Stone[],
  size: number,
  start: number,
): { stones: number[]; liberties: number[] } {
  const color = board[start];
  if (color === 0) return { stones: [], liberties: [] };
  const nb = neighbors(size);
  const seen = new Uint8Array(board.length);
  const libSeen = new Uint8Array(board.length);
  const stones: number[] = [];
  const liberties: number[] = [];
  const stack = [start];
  seen[start] = 1;
  while (stack.length) {
    const cur = stack.pop()!;
    stones.push(cur);
    for (const n of nb[cur]) {
      const v = board[n];
      if (v === 0) {
        if (!libSeen[n]) {
          libSeen[n] = 1;
          liberties.push(n);
        }
      } else if (v === color && !seen[n]) {
        seen[n] = 1;
        stack.push(n);
      }
    }
  }
  return { stones, liberties };
}

const DIRECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

/** Longest line through `idx` of the stone at `idx` (≥ WIN_LENGTH wins), or null. */
export function fiveThrough(board: readonly Stone[], size: number, idx: number): number[] | null {
  const s = board[idx];
  if (s === 0) return null;
  const x0 = idx % size;
  const y0 = (idx - x0) / size;
  for (const [dx, dy] of DIRECTIONS) {
    const back: number[] = [];
    let x = x0 - dx;
    let y = y0 - dy;
    while (x >= 0 && y >= 0 && x < size && y < size && board[y * size + x] === s) {
      back.push(y * size + x);
      x -= dx;
      y -= dy;
    }
    const fwd: number[] = [];
    x = x0 + dx;
    y = y0 + dy;
    while (x >= 0 && y >= 0 && x < size && y < size && board[y * size + x] === s) {
      fwd.push(y * size + x);
      x += dx;
      y += dy;
    }
    if (back.length + 1 + fwd.length >= WIN_LENGTH) {
      return [...back.reverse(), idx, ...fwd];
    }
  }
  return null;
}

/**
 * Place a stone for `color` at `idx` ignoring whose turn it is, without
 * checking for a following draw. Used by `play` and by threat analysis.
 */
function placeStone(
  pos: Position,
  idx: number,
  color: Color,
): { ok: true; board: Stone[]; captured: number[]; line: number[] | null; ko: number | null } | { ok: false; reason: IllegalReason } {
  const { size } = pos;
  if (!Number.isInteger(idx) || idx < 0 || idx >= size * size) return { ok: false, reason: 'offBoard' };
  if (pos.board[idx] !== 0) return { ok: false, reason: 'occupied' };
  if (color === pos.toMove && pos.ko === idx) return { ok: false, reason: 'ko' };

  const me = stoneOf(color);
  const them: Stone = me === 1 ? 2 : 1;
  const board = pos.board.slice() as Stone[];
  board[idx] = me;

  const nb = neighbors(size);
  const captured: number[] = [];
  const checked = new Set<number>();
  for (const n of nb[idx]) {
    if (board[n] !== them || checked.has(n)) continue;
    const g = groupAt(board, size, n);
    for (const s of g.stones) checked.add(s);
    if (g.liberties.length === 0) captured.push(...g.stones);
  }
  for (const c of captured) board[c] = 0;

  const line = fiveThrough(board, size, idx);
  if (!line) {
    const own = groupAt(board, size, idx);
    if (own.liberties.length === 0) return { ok: false, reason: 'suicide' };
  }

  // Simple ko: a lone stone that captured exactly one stone and now has a
  // single liberty (the captured point) may not be recaptured immediately.
  let ko: number | null = null;
  if (captured.length === 1 && !line) {
    const own = groupAt(board, size, idx);
    if (own.stones.length === 1 && own.liberties.length === 1 && own.liberties[0] === captured[0]) {
      ko = captured[0];
    }
  }
  return { ok: true, board, captured, line, ko };
}

/** Play a move for the side to move. */
export function play(pos: Position, idx: number): MoveResult {
  if (pos.outcome) return { ok: false, reason: 'gameOver' };
  const r = placeStone(pos, idx, pos.toMove);
  if (!r.ok) return r;
  const mover = pos.toMove;
  const next: Position = {
    size: pos.size,
    board: r.board,
    toMove: opposite(mover),
    ko: r.ko,
    captures: {
      black: pos.captures.black + (mover === 'black' ? r.captured.length : 0),
      white: pos.captures.white + (mover === 'white' ? r.captured.length : 0),
    },
    lastMove: idx,
    lastCaptured: r.captured,
    ply: pos.ply + 1,
    outcome: r.line ? { winner: mover, reason: 'five', line: r.line } : null,
  };
  if (!next.outcome && !hasLegalMove(next)) {
    return { ok: true, captured: r.captured, position: { ...next, outcome: { winner: null, reason: 'noMoves', line: null } } };
  }
  return { ok: true, position: next, captured: r.captured };
}

/** Why `idx` is illegal for the side to move, or null if legal. */
export function illegalReason(pos: Position, idx: number): IllegalReason | null {
  if (pos.outcome) return 'gameOver';
  const r = placeStone(pos, idx, pos.toMove);
  return r.ok ? null : r.reason;
}

export function isLegal(pos: Position, idx: number): boolean {
  return illegalReason(pos, idx) === null;
}

/** Fast check: does the side to move have at least one legal move? */
export function hasLegalMove(pos: Position): boolean {
  const nb = neighbors(pos.size);
  for (let i = 0; i < pos.board.length; i++) {
    if (pos.board[i] !== 0 || pos.ko === i) continue;
    // An empty neighbour guarantees a liberty, so the move is legal.
    for (const n of nb[i]) if (pos.board[n] === 0) return true;
    if (placeStone(pos, i, pos.toMove).ok) return true;
  }
  return false;
}

export function legalMoves(pos: Position): number[] {
  if (pos.outcome) return [];
  const out: number[] = [];
  for (let i = 0; i < pos.board.length; i++) {
    if (pos.board[i] === 0 && placeStone(pos, i, pos.toMove).ok) out.push(i);
  }
  return out;
}

/**
 * Empty points where `color` would complete five right now (legality checked
 * as if `color` were to move; ko only applies to the side actually to move).
 */
export function winningPoints(pos: Position, color: Color): number[] {
  const out: number[] = [];
  const me = stoneOf(color);
  const { size, board } = pos;
  for (let i = 0; i < board.length; i++) {
    if (board[i] !== 0) continue;
    // Cheap pre-filter: needs a friendly stone within distance 1 in some line.
    const x = i % size;
    const y = (i - x) / size;
    let near = false;
    for (let dy = -1; dy <= 1 && !near; dy++) {
      for (let dx = -1; dx <= 1 && !near; dx++) {
        if (!dx && !dy) continue;
        const nx = x + dx;
        const ny = y + dy;
        if (nx >= 0 && ny >= 0 && nx < size && ny < size && board[ny * size + nx] === me) near = true;
      }
    }
    if (!near) continue;
    const r = placeStone(pos, i, color);
    if (r.ok && r.line) out.push(i);
  }
  return out;
}

/** Groups with exactly one liberty (in atari). */
export function atariGroups(pos: Position): { color: Color; stones: number[]; liberty: number }[] {
  const seen = new Uint8Array(pos.board.length);
  const out: { color: Color; stones: number[]; liberty: number }[] = [];
  for (let i = 0; i < pos.board.length; i++) {
    const s = pos.board[i];
    if (s === 0 || seen[i]) continue;
    const g = groupAt(pos.board, pos.size, i);
    for (const st of g.stones) seen[st] = 1;
    if (g.liberties.length === 1) out.push({ color: colorOfStone(s), stones: g.stones, liberty: g.liberties[0] });
  }
  return out;
}

/** Build a position from setup stones (analysis / lessons). */
export function positionFromSetup(opts: {
  size?: number;
  black?: number[];
  white?: number[];
  toMove?: Color;
}): Position {
  const size = opts.size ?? BOARD_SIZE;
  const board = new Array<Stone>(size * size).fill(0);
  for (const i of opts.black ?? []) board[i] = 1;
  for (const i of opts.white ?? []) board[i] = 2;
  return { ...initialPosition(size), board, toMove: opts.toMove ?? 'black' };
}
