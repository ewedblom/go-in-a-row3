//! Gumbel AlphaZero (Sequential Halving) + lightweight PUCT Graph-MCTS.
//!
//! Designed to decouple tree search from the neural network evaluator so the exact
//! same search code drives:
//! - Batched GPU PyTorch inference (via PyO3) during training
//! - ONNX Runtime Web / `onnxruntime-node` inference during deployment

use crate::board::{Board, GameStatus, CELL_COUNT};

#[derive(Clone, Debug)]
pub struct GumbelConfig {
    pub num_simulations: usize,
    pub max_considered_actions: usize,
    pub c_visit: f32,
    pub c_scale: f32,
    pub c_puct: f32,
    pub draw_utility: f32,
}

impl Default for GumbelConfig {
    fn default() -> Self {
        Self {
            num_simulations: 80,
            max_considered_actions: 16,
            c_visit: 50.0,
            c_scale: 1.0,
            c_puct: 1.5,
            draw_utility: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub chosen_move: usize,
    pub improved_policy: [f32; CELL_COUNT],
    pub root_value: f32,
}

#[derive(Clone, Debug)]
struct Node {
    board: Board,
    expanded: bool,
    prior_logits: [f32; CELL_COUNT],
    prior_probs: [f32; CELL_COUNT],
    legal: [bool; CELL_COUNT],
    visits: [u32; CELL_COUNT],
    value_sum: [f32; CELL_COUNT],
    children: [u32; CELL_COUNT], // u32::MAX means unallocated
    nn_value: f32,
}

impl Node {
    fn new(board: Board) -> Self {
        let legal = board.legal_mask();
        Self {
            board,
            expanded: false,
            prior_logits: [f32::NEG_INFINITY; CELL_COUNT],
            prior_probs: [0.0; CELL_COUNT],
            legal,
            visits: [0; CELL_COUNT],
            value_sum: [0.0; CELL_COUNT],
            children: [u32::MAX; CELL_COUNT],
            nn_value: 0.0,
        }
    }

    fn expand(&mut self, logits: &[f32; CELL_COUNT], wdl: &[f32; 3], draw_utility: f32) {
        self.expanded = true;
        self.nn_value = (wdl[0] - wdl[2]) + draw_utility * wdl[1];

        let mut max_l = f32::NEG_INFINITY;
        for i in 0..CELL_COUNT {
            if self.legal[i] {
                let l = logits[i];
                self.prior_logits[i] = l;
                if l > max_l {
                    max_l = l;
                }
            } else {
                self.prior_logits[i] = f32::NEG_INFINITY;
            }
        }
        let mut sum = 0.0f32;
        if max_l.is_finite() {
            for i in 0..CELL_COUNT {
                if self.legal[i] {
                    let e = (self.prior_logits[i] - max_l).exp();
                    self.prior_probs[i] = e;
                    sum += e;
                }
            }
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for i in 0..CELL_COUNT {
                self.prior_probs[i] *= inv;
            }
        }
    }

    fn q_value(&self, a: usize) -> f32 {
        let n = self.visits[a];
        if n == 0 {
            self.nn_value
        } else {
            self.value_sum[a] / (n as f32)
        }
    }
}

/// Simple Box-Muller-free Gumbel(0,1) sampler using XorShift64.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    pub fn next_f32(&mut self) -> f32 {
        // Uniform in (1e-7, 1 - 1e-7)
        let u = ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }
    pub fn gumbel(&mut self) -> f32 {
        -(-self.next_f32().ln()).ln()
    }
}

pub struct GumbelMcts {
    pub config: GumbelConfig,
    nodes: Vec<Node>,
}

impl GumbelMcts {
    pub fn new(config: GumbelConfig) -> Self {
        Self {
            config,
            nodes: Vec::with_capacity(256),
        }
    }

    /// Run Gumbel AlphaZero search on `root_board`, using `eval_fn` for leaf evaluations.
    /// `eval_fn(&Board) -> (policy_logits[169], wdl_probs[3])`.
    pub fn search<F>(&mut self, root_board: &Board, seed: u64, add_gumbel: bool, mut eval_fn: F) -> SearchResult
    where
        F: FnMut(&Board) -> ([f32; CELL_COUNT], [f32; 3]),
    {
        self.nodes.clear();
        self.nodes.push(Node::new(root_board.clone()));

        let (root_logits, root_wdl) = eval_fn(root_board);
        self.nodes[0].expand(&root_logits, &root_wdl, self.config.draw_utility);

        let mut rng = Rng::new(seed);
        let mut gumbels = [0.0f32; CELL_COUNT];
        let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(CELL_COUNT);
        for a in 0..CELL_COUNT {
            if self.nodes[0].legal[a] {
                let g = if add_gumbel { rng.gumbel() } else { 0.0 };
                gumbels[a] = g;
                candidates.push((a, g + self.nodes[0].prior_logits[a]));
            }
        }
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let k = self
            .config
            .max_considered_actions
            .min(candidates.len())
            .max(1);
        let mut remaining: Vec<usize> = candidates.into_iter().take(k).map(|(a, _)| a).collect();

        // Sequential halving budget allocation
        let total_sims = self.config.num_simulations.max(1);
        let num_phases = ((remaining.len() as f32).log2().ceil() as usize).max(1);
        let mut sims_used = 0usize;

        for phase in 0..num_phases {
            if remaining.len() == 1 || sims_used >= total_sims {
                break;
            }
            let phases_left = num_phases - phase;
            let sims_left = total_sims - sims_used;
            let visits_per_action = (sims_left / (remaining.len() * phases_left)).max(1);

            for &a in &remaining {
                for _ in 0..visits_per_action {
                    if sims_used >= total_sims {
                        break;
                    }
                    let val = self.simulate_from(0, a, &mut eval_fn);
                    self.nodes[0].visits[a] += 1;
                    self.nodes[0].value_sum[a] += val;
                    sims_used += 1;
                }
            }

            let max_n = self.nodes[0]
                .visits
                .iter()
                .copied()
                .max()
                .unwrap_or(0) as f32;
            let scale = (self.config.c_visit + max_n) * self.config.c_scale;
            remaining.sort_by(|&a, &b| {
                let sa = gumbels[a] + self.nodes[0].prior_logits[a] + scale * self.nodes[0].q_value(a);
                let sb = gumbels[b] + self.nodes[0].prior_logits[b] + scale * self.nodes[0].q_value(b);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            });
            let next_len = (remaining.len() + 1) / 2;
            remaining.truncate(next_len);
        }

        // Spend any remaining sims on top candidate
        let best_a = remaining[0];
        while sims_used < total_sims {
            let val = self.simulate_from(0, best_a, &mut eval_fn);
            self.nodes[0].visits[best_a] += 1;
            self.nodes[0].value_sum[best_a] += val;
            sims_used += 1;
        }

        // Compute completed-Q improved policy target: softmax(logits + sigma(completed_Q))
        let max_n = self.nodes[0].visits.iter().copied().max().unwrap_or(0) as f32;
        let scale = (self.config.c_visit + max_n) * self.config.c_scale;
        let v_mix = self.nodes[0].nn_value;
        let mut improved_logits = [f32::NEG_INFINITY; CELL_COUNT];
        let mut max_imp = f32::NEG_INFINITY;
        for a in 0..CELL_COUNT {
            if self.nodes[0].legal[a] {
                let q = if self.nodes[0].visits[a] > 0 {
                    self.nodes[0].q_value(a)
                } else {
                    v_mix
                };
                let l = self.nodes[0].prior_logits[a] + scale * q;
                improved_logits[a] = l;
                if l > max_imp {
                    max_imp = l;
                }
            }
        }
        let mut improved_policy = [0.0f32; CELL_COUNT];
        let mut sum_imp = 0.0f32;
        if max_imp.is_finite() {
            for a in 0..CELL_COUNT {
                if self.nodes[0].legal[a] {
                    let e = (improved_logits[a] - max_imp).exp();
                    improved_policy[a] = e;
                    sum_imp += e;
                }
            }
        }
        if sum_imp > 0.0 {
            let inv = 1.0 / sum_imp;
            for a in 0..CELL_COUNT {
                improved_policy[a] *= inv;
            }
        }

        SearchResult {
            chosen_move: best_a,
            improved_policy,
            root_value: v_mix,
        }
    }

    /// Execute one simulation taking action `action` from `node_idx`.
    /// Returns value from `node_idx`'s current player perspective.
    fn simulate_from<F>(&mut self, node_idx: usize, action: usize, eval_fn: &mut F) -> f32
    where
        F: FnMut(&Board) -> ([f32; CELL_COUNT], [f32; 3]),
    {
        let child_idx = self.nodes[node_idx].children[action];
        if child_idx == u32::MAX {
            let Some((next_board, res)) = self.nodes[node_idx].board.try_play(action) else {
                return -1.0;
            };
            match res.status {
                GameStatus::Win(_) => return 1.0, // Current player just won
                GameStatus::Draw => return self.config.draw_utility,
                GameStatus::Playing => {
                    let new_idx = self.nodes.len() as u32;
                    let mut child = Node::new(next_board);
                    let (logits, wdl) = eval_fn(&child.board);
                    child.expand(&logits, &wdl, self.config.draw_utility);
                    let child_val = child.nn_value;
                    self.nodes.push(child);
                    self.nodes[node_idx].children[action] = new_idx;
                    return -child_val; // Negate to parent POV
                }
            }
        }

        let cidx = child_idx as usize;
        match self.nodes[cidx].board.status {
            GameStatus::Win(_) => return -1.0,
            GameStatus::Draw => return self.config.draw_utility,
            GameStatus::Playing => {}
        }

        // Select child action via PUCT
        let parent_n: f32 = self.nodes[cidx].visits.iter().sum::<u32>() as f32;
        let sqrt_n = (parent_n + 1.0).sqrt();
        let mut best_a = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        for a in 0..CELL_COUNT {
            if !self.nodes[cidx].legal[a] {
                continue;
            }
            let n = self.nodes[cidx].visits[a] as f32;
            let q = if n > 0.0 {
                self.nodes[cidx].value_sum[a] / n
            } else {
                self.nodes[cidx].nn_value
            };
            let u = self.config.c_puct * self.nodes[cidx].prior_probs[a] * sqrt_n / (1.0 + n);
            let s = q + u;
            if s > best_score {
                best_score = s;
                best_a = a;
            }
        }
        if best_a == usize::MAX {
            return -self.nodes[cidx].nn_value;
        }
        let val = self.simulate_from(cidx, best_a, eval_fn);
        self.nodes[cidx].visits[best_a] += 1;
        self.nodes[cidx].value_sum[best_a] += val;
        -val
    }
}

#[derive(Clone, Debug)]
enum SearchState {
    Idle,
    AwaitRootEval,
    AwaitLeafEval {
        leaf_board: Board,
        path: Vec<(usize, usize)>,
    },
    Done(SearchResult),
}

enum DescentOutcome {
    Terminal(f32),
    NeedsEval(Board),
}

/// Resumable single-game Gumbel AlphaZero search state machine designed for
/// batched GPU inference across many concurrent games.
pub struct GumbelSearch {
    pub config: GumbelConfig,
    nodes: Vec<Node>,
    rng: Rng,
    add_gumbel: bool,
    gumbels: [f32; CELL_COUNT],
    remaining: Vec<usize>,
    num_phases: usize,
    phase: usize,
    phase_action_idx: usize,
    phase_visit_idx: usize,
    visits_per_action: usize,
    sims_used: usize,
    state: SearchState,
}

impl GumbelSearch {
    pub fn new(config: GumbelConfig) -> Self {
        Self {
            config,
            nodes: Vec::with_capacity(256),
            rng: Rng::new(1),
            add_gumbel: true,
            gumbels: [0.0; CELL_COUNT],
            remaining: Vec::with_capacity(16),
            num_phases: 1,
            phase: 0,
            phase_action_idx: 0,
            phase_visit_idx: 0,
            visits_per_action: 1,
            sims_used: 0,
            state: SearchState::Idle,
        }
    }

    /// Reset and start a new search from `root_board`. Immediately enters `AwaitRootEval`.
    pub fn start(&mut self, root_board: Board, config: GumbelConfig, seed: u64, add_gumbel: bool) {
        self.config = config;
        self.nodes.clear();
        self.nodes.push(Node::new(root_board));
        self.rng = Rng::new(seed);
        self.add_gumbel = add_gumbel;
        self.gumbels = [0.0; CELL_COUNT];
        self.remaining.clear();
        self.num_phases = 1;
        self.phase = 0;
        self.phase_action_idx = 0;
        self.phase_visit_idx = 0;
        self.visits_per_action = 1;
        self.sims_used = 0;
        self.state = SearchState::AwaitRootEval;
    }

    /// Return the board currently awaiting neural network evaluation, if any.
    pub fn pending_board(&self) -> Option<&Board> {
        match &self.state {
            SearchState::AwaitRootEval => self.nodes.first().map(|n| &n.board),
            SearchState::AwaitLeafEval { leaf_board, .. } => Some(leaf_board),
            SearchState::Idle | SearchState::Done(_) => None,
        }
    }

    /// Feed the neural network evaluation `(policy_logits, wdl_probs)` for `pending_board()`.
    /// Advances the search until the next NN evaluation is required (returns `None`)
    /// or the search completes (returns `Some(SearchResult)`).
    pub fn apply_eval(
        &mut self,
        logits: &[f32; CELL_COUNT],
        wdl: &[f32; 3],
    ) -> Option<SearchResult> {
        let prev = std::mem::replace(&mut self.state, SearchState::Idle);
        match prev {
            SearchState::AwaitRootEval => {
                self.nodes[0].expand(logits, wdl, self.config.draw_utility);

                let mut candidates: Vec<(usize, f32)> = Vec::with_capacity(CELL_COUNT);
                for a in 0..CELL_COUNT {
                    if self.nodes[0].legal[a] {
                        let g = if self.add_gumbel { self.rng.gumbel() } else { 0.0 };
                        self.gumbels[a] = g;
                        candidates.push((a, g + self.nodes[0].prior_logits[a]));
                    }
                }
                candidates.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });

                if candidates.is_empty() {
                    let res = SearchResult {
                        chosen_move: 0,
                        improved_policy: [0.0; CELL_COUNT],
                        root_value: self.nodes[0].nn_value,
                    };
                    self.state = SearchState::Done(res.clone());
                    return Some(res);
                }

                if candidates.len() == 1 {
                    let best_a = candidates[0].0;
                    let mut improved_policy = [0.0f32; CELL_COUNT];
                    improved_policy[best_a] = 1.0;
                    let res = SearchResult {
                        chosen_move: best_a,
                        improved_policy,
                        root_value: self.nodes[0].nn_value,
                    };
                    self.state = SearchState::Done(res.clone());
                    return Some(res);
                }

                let k = self
                    .config
                    .max_considered_actions
                    .min(candidates.len())
                    .max(1);
                self.remaining = candidates.into_iter().take(k).map(|(a, _)| a).collect();
                self.num_phases = ((self.remaining.len() as f32).log2().ceil() as usize).max(1);
                self.phase = 0;
                self.phase_action_idx = 0;
                self.phase_visit_idx = 0;
                self.sims_used = 0;
                self.visits_per_action = self.compute_visits_per_action();

                self.step_until_eval_or_done()
            }
            SearchState::AwaitLeafEval { leaf_board, path } => {
                let new_idx = self.nodes.len() as u32;
                let mut child = Node::new(leaf_board);
                child.expand(logits, wdl, self.config.draw_utility);
                let child_val = child.nn_value;
                self.nodes.push(child);

                if let Some(&(parent_idx, parent_action)) = path.last() {
                    self.nodes[parent_idx].children[parent_action] = new_idx;
                }
                self.backprop(&path, -child_val);
                self.sims_used += 1;
                self.advance_after_sim();

                self.step_until_eval_or_done()
            }
            SearchState::Done(res) => {
                self.state = SearchState::Done(res.clone());
                Some(res)
            }
            SearchState::Idle => None,
        }
    }

    fn compute_visits_per_action(&self) -> usize {
        let total_sims = self.config.num_simulations.max(1);
        let phases_left = self.num_phases.saturating_sub(self.phase).max(1);
        let sims_left = total_sims.saturating_sub(self.sims_used);
        let denom = (self.remaining.len() * phases_left).max(1);
        (sims_left / denom).max(1)
    }

    fn sort_remaining(&mut self) {
        let max_n = self.nodes[0]
            .visits
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as f32;
        let scale = (self.config.c_visit + max_n) * self.config.c_scale;
        let root = &self.nodes[0];
        let gumbels = &self.gumbels;
        self.remaining.sort_by(|&a, &b| {
            let sa = gumbels[a] + root.prior_logits[a] + scale * root.q_value(a);
            let sb = gumbels[b] + root.prior_logits[b] + scale * root.q_value(b);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    fn advance_after_sim(&mut self) {
        if self.remaining.len() > 1 && self.phase < self.num_phases {
            self.phase_visit_idx += 1;
            if self.phase_visit_idx >= self.visits_per_action {
                self.phase_visit_idx = 0;
                self.phase_action_idx += 1;
                if self.phase_action_idx >= self.remaining.len() {
                    self.sort_remaining();
                    let next_len = (self.remaining.len() + 1) / 2;
                    self.remaining.truncate(next_len);
                    self.phase += 1;
                    self.phase_action_idx = 0;
                    self.visits_per_action = self.compute_visits_per_action();
                }
            }
        }
    }

    fn backprop(&mut self, path: &[(usize, usize)], leaf_parent_val: f32) {
        let mut val = leaf_parent_val;
        for &(nidx, act) in path.iter().rev() {
            self.nodes[nidx].visits[act] += 1;
            self.nodes[nidx].value_sum[act] += val;
            val = -val;
        }
    }

    fn descend(&self, root_action: usize) -> (Vec<(usize, usize)>, DescentOutcome) {
        let mut path = Vec::with_capacity(8);
        let mut curr_node = 0usize;
        let mut curr_action = root_action;
        path.push((curr_node, curr_action));

        loop {
            let child_idx = self.nodes[curr_node].children[curr_action];
            if child_idx == u32::MAX {
                let Some((next_board, res)) = self.nodes[curr_node].board.try_play(curr_action)
                else {
                    return (path, DescentOutcome::Terminal(-1.0));
                };
                return match res.status {
                    GameStatus::Win(_) => (path, DescentOutcome::Terminal(1.0)),
                    GameStatus::Draw => (path, DescentOutcome::Terminal(self.config.draw_utility)),
                    GameStatus::Playing => (path, DescentOutcome::NeedsEval(next_board)),
                };
            }

            let cidx = child_idx as usize;
            match self.nodes[cidx].board.status {
                GameStatus::Win(_) => return (path, DescentOutcome::Terminal(-1.0)),
                GameStatus::Draw => {
                    return (path, DescentOutcome::Terminal(self.config.draw_utility));
                }
                GameStatus::Playing => {}
            }

            let parent_n: f32 = self.nodes[cidx].visits.iter().sum::<u32>() as f32;
            let sqrt_n = (parent_n + 1.0).sqrt();
            let mut best_a = usize::MAX;
            let mut best_score = f32::NEG_INFINITY;
            for a in 0..CELL_COUNT {
                if !self.nodes[cidx].legal[a] {
                    continue;
                }
                let n = self.nodes[cidx].visits[a] as f32;
                let q = if n > 0.0 {
                    self.nodes[cidx].value_sum[a] / n
                } else {
                    self.nodes[cidx].nn_value
                };
                let u =
                    self.config.c_puct * self.nodes[cidx].prior_probs[a] * sqrt_n / (1.0 + n);
                let s = q + u;
                if s > best_score {
                    best_score = s;
                    best_a = a;
                }
            }
            if best_a == usize::MAX {
                return (path, DescentOutcome::Terminal(-self.nodes[cidx].nn_value));
            }
            curr_node = cidx;
            curr_action = best_a;
            path.push((curr_node, curr_action));
        }
    }

    fn finish_search(&mut self) -> SearchResult {
        if self.remaining.len() > 1 {
            self.sort_remaining();
        }
        let best_a = self.remaining[0];
        let max_n = self.nodes[0]
            .visits
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as f32;
        let scale = (self.config.c_visit + max_n) * self.config.c_scale;
        let v_mix = self.nodes[0].nn_value;
        let mut improved_logits = [f32::NEG_INFINITY; CELL_COUNT];
        let mut max_imp = f32::NEG_INFINITY;
        for a in 0..CELL_COUNT {
            if self.nodes[0].legal[a] {
                let q = if self.nodes[0].visits[a] > 0 {
                    self.nodes[0].q_value(a)
                } else {
                    v_mix
                };
                let l = self.nodes[0].prior_logits[a] + scale * q;
                improved_logits[a] = l;
                if l > max_imp {
                    max_imp = l;
                }
            }
        }
        let mut improved_policy = [0.0f32; CELL_COUNT];
        let mut sum_imp = 0.0f32;
        if max_imp.is_finite() {
            for a in 0..CELL_COUNT {
                if self.nodes[0].legal[a] {
                    let e = (improved_logits[a] - max_imp).exp();
                    improved_policy[a] = e;
                    sum_imp += e;
                }
            }
        }
        if sum_imp > 0.0 {
            let inv = 1.0 / sum_imp;
            for a in 0..CELL_COUNT {
                improved_policy[a] *= inv;
            }
        }

        let res = SearchResult {
            chosen_move: best_a,
            improved_policy,
            root_value: v_mix,
        };
        self.state = SearchState::Done(res.clone());
        res
    }

    fn step_until_eval_or_done(&mut self) -> Option<SearchResult> {
        let total_sims = self.config.num_simulations.max(1);
        while self.sims_used < total_sims {
            let root_action = if self.remaining.len() == 1 || self.phase >= self.num_phases {
                self.remaining[0]
            } else {
                self.remaining[self.phase_action_idx]
            };

            let (path, outcome) = self.descend(root_action);
            match outcome {
                DescentOutcome::NeedsEval(leaf_board) => {
                    self.state = SearchState::AwaitLeafEval { leaf_board, path };
                    return None;
                }
                DescentOutcome::Terminal(term_val) => {
                    self.backprop(&path, term_val);
                    self.sims_used += 1;
                    self.advance_after_sim();
                }
            }
        }
        Some(self.finish_search())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_eval(board: &Board) -> ([f32; CELL_COUNT], [f32; 3]) {
        let mut logits = [0.0f32; CELL_COUNT];
        for i in 0..CELL_COUNT {
            logits[i] = ((i as u64 ^ board.hash) % 37) as f32 * 0.05;
        }
        (logits, [0.4, 0.2, 0.4])
    }

    #[test]
    fn resumable_gumbel_search_matches_sync_mcts() {
        let board = Board::new();
        let cfg = GumbelConfig {
            num_simulations: 32,
            max_considered_actions: 8,
            ..GumbelConfig::default()
        };

        let mut sync = GumbelMcts::new(cfg.clone());
        let res_sync = sync.search(&board, 12345, true, dummy_eval);

        let mut async_s = GumbelSearch::new(cfg.clone());
        async_s.start(board.clone(), cfg, 12345, true);
        let res_async = loop {
            let b = async_s.pending_board().expect("expected pending board").clone();
            let (logits, wdl) = dummy_eval(&b);
            if let Some(res) = async_s.apply_eval(&logits, &wdl) {
                break res;
            }
        };

        assert_eq!(res_sync.chosen_move, res_async.chosen_move);
        let sum: f32 = res_async.improved_policy.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "policy sum={sum}");
        for i in 0..CELL_COUNT {
            assert!(
                (res_sync.improved_policy[i] - res_async.improved_policy[i]).abs() < 1e-5,
                "policy diff at {i}"
            );
        }
    }
}
