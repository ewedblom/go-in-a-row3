//! Batched multi-game Gumbel AlphaZero + Playout Cap Randomization (PCR) self-play pool.
//!
//! Steps `num_games` concurrent games in lockstep so every neural network call evaluates
//! a dense batch of `num_games` boards on GPU, then extracts all KataGo-style primary and
//! auxiliary supervision targets when games finish:
//! - `states`:     `[N, 22, 13, 13]` uint8 (side-to-move POV)
//! - `policy`:     `[N, 169]` float32 (completed-Q improved policy)
//! - `wdl`:        `[N]` uint8 (`0=Win, 1=Draw, 2=Loss` from side-to-move POV)
//! - `opp_policy`: `[N, 169]` float32 (opponent next-move improved policy)
//! - `has_opp`:    `[N]` float32 (`1.0` if non-terminal next ply exists, else `0.0`)
//! - `winline`:    `[N, 169]` uint8 (binary mask of the final winning 5+ line, 0 on draw)
//! - `survival`:   `[N, 13, 13]` uint8 (10-ply lookahead: `0=my, 1=opp, 2=empty/captured`)
//! - `log_plies`:  `[N]` float32 (`ln(1 + remaining_plies)`)

use crate::board::{Board, GameStatus, CELL_COUNT, P1, P2};
use crate::features::{extract_features, FEATURE_PLANES};
use crate::mcts::{GumbelConfig, GumbelSearch, Rng};

#[derive(Clone, Debug)]
pub struct SelfPlayConfig {
    pub num_games: usize,
    pub fast_sims: usize,
    pub full_sims: usize,
    pub full_search_prob: f32,
    pub fast_max_considered_actions: usize,
    pub full_max_considered_actions: usize,
    pub c_visit: f32,
    pub c_scale: f32,
    pub c_puct: f32,
    pub draw_utility: f32,
    pub max_plies: u16,
    pub random_opening_prob: f32,
    pub random_opening_max_plies: u16,
    pub seed: u64,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            num_games: 256,
            fast_sims: 16,
            full_sims: 80,
            full_search_prob: 0.25,
            fast_max_considered_actions: 8,
            full_max_considered_actions: 16,
            c_visit: 50.0,
            c_scale: 1.0,
            c_puct: 1.5,
            draw_utility: 0.0,
            max_plies: 220,
            random_opening_prob: 0.0,
            random_opening_max_plies: 0,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SelfPlayStats {
    pub games_completed: u64,
    pub p1_wins: u64,
    pub p2_wins: u64,
    pub draws: u64,
    pub total_plies_completed: u64,
    pub total_samples_emitted: u64,
    pub total_evals: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SampleBatch {
    pub count: usize,
    pub states: Vec<u8>,
    pub policy: Vec<f32>,
    pub wdl: Vec<u8>,
    pub opp_policy: Vec<f32>,
    pub has_opp: Vec<f32>,
    pub winline: Vec<u8>,
    pub survival: Vec<u8>,
    pub log_plies: Vec<f32>,
}

impl SampleBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.count = 0;
        self.states.clear();
        self.policy.clear();
        self.wdl.clear();
        self.opp_policy.clear();
        self.has_opp.clear();
        self.winline.clear();
        self.survival.clear();
        self.log_plies.clear();
    }

    pub fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

struct MoveRecord {
    cells: [u8; CELL_COUNT],
    player: u8,
    improved_policy: [f32; CELL_COUNT],
    is_full_search: bool,
    features: Option<Box<[u8; FEATURE_PLANES * CELL_COUNT]>>,
}

struct GameSlot {
    board: Board,
    history: Vec<MoveRecord>,
    search: GumbelSearch,
    is_full_search: bool,
}

pub struct SelfPlayPool {
    config: SelfPlayConfig,
    rng: Rng,
    slots: Vec<GameSlot>,
    samples: SampleBatch,
    stats: SelfPlayStats,
}

impl SelfPlayPool {
    pub fn new(config: SelfPlayConfig) -> Self {
        let num_games = config.num_games.max(1);
        let mut cfg = config;
        cfg.num_games = num_games;

        let mut rng = Rng::new(cfg.seed);
        let mut slots = Vec::with_capacity(num_games);
        for _ in 0..num_games {
            let board = Self::make_initial_board(&cfg, &mut rng);
            let (search_cfg, is_full) = Self::sample_search_config(&cfg, &mut rng);
            let mut search = GumbelSearch::new(search_cfg.clone());
            let move_seed = rng.next_u64();
            search.start(board.clone(), search_cfg, move_seed, true);
            slots.push(GameSlot {
                board,
                history: Vec::with_capacity(96),
                search,
                is_full_search: is_full,
            });
        }

        Self {
            config: cfg,
            rng,
            slots,
            samples: SampleBatch::new(),
            stats: SelfPlayStats::default(),
        }
    }

    pub fn num_games(&self) -> usize {
        self.slots.len()
    }

    pub fn pending_samples(&self) -> usize {
        self.samples.count
    }

    pub fn stats(&self) -> &SelfPlayStats {
        &self.stats
    }

    pub fn drain_samples(&mut self) -> SampleBatch {
        self.samples.take()
    }

    fn make_initial_board(cfg: &SelfPlayConfig, rng: &mut Rng) -> Board {
        let mut board = Board::new();
        if cfg.random_opening_max_plies == 0 || cfg.random_opening_prob <= 0.0 {
            return board;
        }
        if rng.next_f32() >= cfg.random_opening_prob {
            return board;
        }
        let target_plies = 1 + (rng.next_u64() as usize % cfg.random_opening_max_plies as usize);
        let mut candidates = Vec::with_capacity(CELL_COUNT);
        for _ in 0..target_plies {
            if board.status != GameStatus::Playing {
                break;
            }
            let mask = board.legal_mask();
            let prefer_center = rng.next_f32() < 0.8;
            candidates.clear();
            if prefer_center {
                for r in 2..=10 {
                    for c in 2..=10 {
                        let idx = r * 13 + c;
                        if mask[idx] {
                            candidates.push(idx);
                        }
                    }
                }
            }
            if candidates.is_empty() {
                for (idx, &legal) in mask.iter().enumerate() {
                    if legal {
                        candidates.push(idx);
                    }
                }
            }
            if candidates.is_empty() {
                break;
            }
            let pick = candidates[rng.next_u64() as usize % candidates.len()];
            let _ = board.play(pick);
        }
        if board.status != GameStatus::Playing {
            return Board::new();
        }
        board
    }

    fn sample_search_config(cfg: &SelfPlayConfig, rng: &mut Rng) -> (GumbelConfig, bool) {
        let is_full = rng.next_f32() < cfg.full_search_prob;
        let (num_simulations, max_considered_actions) = if is_full {
            (cfg.full_sims.max(1), cfg.full_max_considered_actions.max(1))
        } else {
            (cfg.fast_sims.max(1), cfg.fast_max_considered_actions.max(1))
        };
        (
            GumbelConfig {
                num_simulations,
                max_considered_actions,
                c_visit: cfg.c_visit,
                c_scale: cfg.c_scale,
                c_puct: cfg.c_puct,
                draw_utility: cfg.draw_utility,
            },
            is_full,
        )
    }

    /// Fill `out` (`num_games * 22 * 169` bytes) with feature planes for every slot's pending board.
    pub fn fill_eval_features(&self, out: &mut [u8]) {
        let stride = FEATURE_PLANES * CELL_COUNT;
        assert_eq!(out.len(), self.slots.len() * stride);
        for (i, slot) in self.slots.iter().enumerate() {
            let board = slot
                .search
                .pending_board()
                .expect("every active self-play slot must await an evaluation");
            let slice = &mut out[i * stride..(i + 1) * stride];
            let arr: &mut [u8; FEATURE_PLANES * CELL_COUNT] =
                slice.try_into().expect("exact feature stride");
            extract_features(board, arr);
        }
    }

    /// Apply one batched NN evaluation `(logits: [num_games * 169], wdl: [num_games * 3])`
    /// and advance every slot until its next NN evaluation. Returns `pending_samples()`.
    pub fn apply_evals(&mut self, logits: &[f32], wdl_probs: &[f32]) -> usize {
        let n = self.slots.len();
        assert_eq!(logits.len(), n * CELL_COUNT);
        assert_eq!(wdl_probs.len(), n * 3);
        self.stats.total_evals += n as u64;

        for i in 0..n {
            let slot_logits: &[f32; CELL_COUNT] = logits[i * CELL_COUNT..(i + 1) * CELL_COUNT]
                .try_into()
                .expect("exact logits stride");
            let slot_wdl: &[f32; 3] = wdl_probs[i * 3..(i + 1) * 3]
                .try_into()
                .expect("exact wdl stride");

            if let Some(res) = self.slots[i].search.apply_eval(slot_logits, slot_wdl) {
                let slot = &mut self.slots[i];

                // Record current ply before mutating board
                let features = if slot.is_full_search {
                    let mut feat_buf = Box::new([0u8; FEATURE_PLANES * CELL_COUNT]);
                    extract_features(&slot.board, &mut feat_buf);
                    Some(feat_buf)
                } else {
                    None
                };

                slot.history.push(MoveRecord {
                    cells: slot.board.cells,
                    player: slot.board.current_player,
                    improved_policy: res.improved_policy,
                    is_full_search: slot.is_full_search,
                    features,
                });

                // Play chosen move (with defensive legal fallback)
                let chosen = res.chosen_move;
                if slot.board.play(chosen).is_err() {
                    let mask = slot.board.legal_mask();
                    if let Some(fallback) = (0..CELL_COUNT).find(|&a| mask[a]) {
                        let _ = slot.board.play(fallback);
                    } else {
                        slot.board.status = GameStatus::Draw;
                    }
                }

                // Check terminal or max_plies cap
                let finished = slot.board.status != GameStatus::Playing
                    || slot.board.ply >= self.config.max_plies;
                if finished {
                    self.stats.games_completed += 1;
                    self.stats.total_plies_completed += slot.history.len() as u64;
                    match slot.board.status {
                        GameStatus::Win(P1) => self.stats.p1_wins += 1,
                        GameStatus::Win(P2) => self.stats.p2_wins += 1,
                        _ => self.stats.draws += 1,
                    }
                    let added = Self::finalize_game(&slot.history, &slot.board, &mut self.samples);
                    self.stats.total_samples_emitted += added as u64;

                    slot.board = Self::make_initial_board(&self.config, &mut self.rng);
                    slot.history.clear();
                }

                // Start next move's search (immediately enters AwaitRootEval)
                let (search_cfg, is_full) = Self::sample_search_config(&self.config, &mut self.rng);
                let move_seed = self.rng.next_u64();
                slot.is_full_search = is_full;
                slot.search.start(slot.board.clone(), search_cfg, move_seed, true);
            }
        }

        self.samples.count
    }

    fn finalize_game(history: &[MoveRecord], final_board: &Board, out: &mut SampleBatch) -> usize {
        let total_plies = history.len();
        let win_mask = match final_board.status {
            GameStatus::Win(_) => final_board.winning_line_mask(),
            _ => [0u8; CELL_COUNT],
        };
        let zero_policy = [0.0f32; CELL_COUNT];
        let mut emitted = 0usize;

        for (t, rec) in history.iter().enumerate() {
            if !rec.is_full_search {
                continue;
            }
            let Some(ref feats) = rec.features else {
                continue;
            };

            out.states.extend_from_slice(feats.as_slice());
            out.policy.extend_from_slice(&rec.improved_policy);

            let wdl_val: u8 = match final_board.status {
                GameStatus::Win(w) if w == rec.player => 0,
                GameStatus::Win(_) => 2,
                _ => 1,
            };
            out.wdl.push(wdl_val);

            if t + 1 < total_plies {
                out.opp_policy
                    .extend_from_slice(&history[t + 1].improved_policy);
                out.has_opp.push(1.0);
            } else {
                out.opp_policy.extend_from_slice(&zero_policy);
                out.has_opp.push(0.0);
            }

            out.winline.extend_from_slice(&win_mask);

            let me = rec.player;
            let opp = Board::opp(me);
            let future_cells = if t + 10 < total_plies {
                &history[t + 10].cells
            } else {
                &final_board.cells
            };
            for &cell in future_cells.iter() {
                let label: u8 = if cell == me {
                    0
                } else if cell == opp {
                    1
                } else {
                    2
                };
                out.survival.push(label);
            }

            let remaining = (total_plies - t) as f32;
            out.log_plies.push((1.0 + remaining).ln());

            out.count += 1;
            emitted += 1;
        }
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_play_pool_completes_games_and_emits_valid_targets() {
        let cfg = SelfPlayConfig {
            num_games: 4,
            fast_sims: 4,
            full_sims: 8,
            full_search_prob: 0.5,
            fast_max_considered_actions: 4,
            full_max_considered_actions: 6,
            max_plies: 40,
            seed: 99,
            ..SelfPlayConfig::default()
        };
        let mut pool = SelfPlayPool::new(cfg);
        let mut feat_buf = vec![0u8; 4 * FEATURE_PLANES * CELL_COUNT];
        let logits = vec![0.0f32; 4 * CELL_COUNT];
        let wdl = vec![0.33f32, 0.34, 0.33].repeat(4);

        let mut iters = 0usize;
        while pool.stats().games_completed < 2 && iters < 2000 {
            pool.fill_eval_features(&mut feat_buf);
            pool.apply_evals(&logits, &wdl);
            iters += 1;
        }
        assert!(pool.stats().games_completed >= 2, "games did not finish");
        let batch = pool.drain_samples();
        assert!(batch.count > 0, "expected emitted full-search samples");
        assert_eq!(batch.states.len(), batch.count * FEATURE_PLANES * CELL_COUNT);
        assert_eq!(batch.policy.len(), batch.count * CELL_COUNT);
        assert_eq!(batch.wdl.len(), batch.count);
        assert_eq!(batch.opp_policy.len(), batch.count * CELL_COUNT);
        assert_eq!(batch.has_opp.len(), batch.count);
        assert_eq!(batch.winline.len(), batch.count * CELL_COUNT);
        assert_eq!(batch.survival.len(), batch.count * CELL_COUNT);
        assert_eq!(batch.log_plies.len(), batch.count);

        for i in 0..batch.count {
            let p_sum: f32 = batch.policy[i * CELL_COUNT..(i + 1) * CELL_COUNT]
                .iter()
                .sum();
            assert!((p_sum - 1.0).abs() < 1e-3, "policy sum={p_sum}");
            assert!(batch.wdl[i] <= 2);
            assert!(batch.log_plies[i] > 0.0);
        }
        for &s in &batch.survival {
            assert!(s <= 2);
        }
    }

    #[test]
    fn random_opening_places_legal_initial_plies() {
        let cfg = SelfPlayConfig {
            num_games: 16,
            fast_sims: 2,
            full_sims: 4,
            full_search_prob: 0.5,
            max_plies: 30,
            random_opening_prob: 1.0,
            random_opening_max_plies: 6,
            seed: 7,
            ..SelfPlayConfig::default()
        };
        let pool = SelfPlayPool::new(cfg);
        let non_empty = pool.slots.iter().filter(|s| s.board.ply >= 1 && s.board.ply <= 6).count();
        assert_eq!(non_empty, 16, "expected all slots to have 1..=6 random opening plies");
    }
}
