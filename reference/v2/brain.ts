/**
 * Bot brains: the pluggable "engine" behind every computer player.
 *
 * A brain only chooses moves. Everything else — seating bots in games,
 * pacing, offers, chat — is handled by the bot runner (bots/runner.ts).
 *
 * To plug in a new engine (e.g. a stronger search, a neural net, or an
 * external process), implement BotBrain and call registerBrain() at startup;
 * then point a house bot's `brain` at its id (bots/roster.ts). See
 * docs/BOTS.md.
 */
import type { Color, Position, TimeControl } from '@gir/shared';

export interface MoveRequest {
  gameId: string;
  /** Moves so far (coordinates). */
  moves: string[];
  /** Position after `moves` (side to move = the bot). */
  position: Position;
  color: Color;
  /** Strength 1–8. */
  level: number;
  timeControl: TimeControl;
  /** Bot's remaining clock in ms (realtime games), else null. */
  remainingMs: number | null;
  /** How long the brain may think (ms). */
  timeBudgetMs: number;
}

export interface BotBrain {
  readonly id: string;
  /** Return a legal move index for `req.position`, or null to resign. */
  chooseMove(req: MoveRequest, signal: AbortSignal): Promise<number | null>;
  /** Optional: free resources tied to a finished game. */
  forgetGame?(gameId: string): void;
}

const brains = new Map<string, BotBrain>();

export function registerBrain(brain: BotBrain): void {
  brains.set(brain.id, brain);
}

export function getBrain(id: string): BotBrain | undefined {
  return brains.get(id);
}

export function listBrains(): string[] {
  return [...brains.keys()];
}
