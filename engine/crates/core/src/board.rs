//! Exact 13x13 Go-in-Row **v2** rules engine (matching `@gir/shared` `shared/src/engine.ts`).
//!
//! Key rules (in exact check order):
//! - Board: 13x13 (169 intersections), index = `y * 13 + x` (0 = top-left),
//!   0 = empty, 1 = Black (P1), 2 = White (P2).
//! - Ko rule (simple ko): the ko point is forbidden for the side to move, EVEN IF playing
//!   there would make five. After a move, `ko_idx` is set iff a SINGLE stone (group size 1)
//!   captures EXACTLY ONE stone and is left with EXACTLY ONE liberty (the captured point).
//! - Captures: orthogonal opponent groups with 0 liberties are removed.
//! - Win condition: >= 5 consecutive stones horizontally, vertically, or diagonally.
//!   Checked BEFORE suicide, so a suicide move that makes five is legal and wins.
//! - Suicide: otherwise illegal.
//! - Draw: if the side to move has no legal move, the game is a draw.

pub const BOARD_SIZE: usize = 13;
pub const CELL_COUNT: usize = BOARD_SIZE * BOARD_SIZE; // 169
pub const WIN_LEN: usize = 5;

pub const EMPTY: u8 = 0;
pub const P1: u8 = 1;
pub const P2: u8 = 2;
pub const KO_NONE: u8 = 255;

pub const ORTHO_DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
pub const LINE_DIRS: [(isize, isize); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameStatus {
    Playing,
    Win(u8),
    Draw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveResult {
    pub captured_count: u8,
    pub status: GameStatus,
}

/// SplitMix64 PRNG for deterministic Zobrist table initialization.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

pub struct Zobrist {
    pub stone: [[u64; CELL_COUNT]; 3],
    pub side_to_move: u64,
    pub ko: [u64; CELL_COUNT + 1],
}

impl Zobrist {
    pub fn global() -> &'static Zobrist {
        use std::sync::OnceLock;
        static TABLE: OnceLock<Zobrist> = OnceLock::new();
        TABLE.get_or_init(|| {
            let mut rng = SplitMix64(0x6F72_6F77_2031_3378);
            let mut stone = [[0u64; CELL_COUNT]; 3];
            for p in 1..=2 {
                for i in 0..CELL_COUNT {
                    stone[p][i] = rng.next_u64();
                }
            }
            let side_to_move = rng.next_u64();
            let mut ko = [0u64; CELL_COUNT + 1];
            for k in 0..=CELL_COUNT {
                ko[k] = rng.next_u64();
            }
            Zobrist {
                stone,
                side_to_move,
                ko,
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Board {
    pub cells: [u8; CELL_COUNT],
    pub current_player: u8,
    pub ko_idx: u8,
    pub last_move: u8,
    pub second_last_move: u8,
    pub captured: [u16; 3], // indexed by player number (1 or 2)
    pub ply: u16,
    pub status: GameStatus,
    pub hash: u64,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    pub fn new() -> Self {
        let z = Zobrist::global();
        Self {
            cells: [EMPTY; CELL_COUNT],
            current_player: P1,
            ko_idx: KO_NONE,
            last_move: KO_NONE,
            second_last_move: KO_NONE,
            captured: [0; 3],
            ply: 0,
            status: GameStatus::Playing,
            hash: z.ko[CELL_COUNT],
        }
    }

    #[inline(always)]
    pub fn idx(r: usize, c: usize) -> usize {
        r * BOARD_SIZE + c
    }

    #[inline(always)]
    pub fn rc(idx: usize) -> (usize, usize) {
        (idx / BOARD_SIZE, idx % BOARD_SIZE)
    }

    #[inline(always)]
    pub fn opp(player: u8) -> u8 {
        3 - player
    }

    /// Recompute the Zobrist hash from scratch after manual state loading.
    pub fn recompute_hash(&mut self) {
        let z = Zobrist::global();
        let mut h = 0u64;
        for i in 0..CELL_COUNT {
            let v = self.cells[i] as usize;
            if v == 1 || v == 2 {
                h ^= z.stone[v][i];
            }
        }
        if self.current_player == P2 {
            h ^= z.side_to_move;
        }
        let k = if self.ko_idx == KO_NONE {
            CELL_COUNT
        } else {
            self.ko_idx as usize
        };
        h ^= z.ko[k];
        self.hash = h;
    }

    /// Check if placing `player` at `(r, c)` forms >= WIN_LEN consecutive stones.
    /// Assumes `cells[idx(r, c)]` is currently `player` (or caller checks with `assume_placed`).
    pub fn forms_win_at(&self, r: usize, c: usize, player: u8) -> bool {
        let ri = r as isize;
        let ci = c as isize;
        for &(dr, dc) in &LINE_DIRS {
            let mut count = 1usize;
            // positive direction
            let mut nr = ri + dr;
            let mut nc = ci + dc;
            while nr >= 0
                && nr < BOARD_SIZE as isize
                && nc >= 0
                && nc < BOARD_SIZE as isize
                && self.cells[Self::idx(nr as usize, nc as usize)] == player
            {
                count += 1;
                nr += dr;
                nc += dc;
            }
            // negative direction
            nr = ri - dr;
            nc = ci - dc;
            while nr >= 0
                && nr < BOARD_SIZE as isize
                && nc >= 0
                && nc < BOARD_SIZE as isize
                && self.cells[Self::idx(nr as usize, nc as usize)] == player
            {
                count += 1;
                nr -= dr;
                nc -= dc;
            }
            if count >= WIN_LEN {
                return true;
            }
        }
        false
    }

    /// Return a mask of the winning line (>= 5 stones) through `last_move`, if any.
    pub fn winning_line_mask(&self) -> [u8; CELL_COUNT] {
        let mut mask = [0u8; CELL_COUNT];
        if self.last_move == KO_NONE {
            return mask;
        }
        let (r, c) = Self::rc(self.last_move as usize);
        let player = self.cells[self.last_move as usize];
        if player == EMPTY {
            return mask;
        }
        let ri = r as isize;
        let ci = c as isize;
        for &(dr, dc) in &LINE_DIRS {
            let mut coords = Vec::with_capacity(9);
            coords.push(Self::idx(r, c));
            let mut nr = ri + dr;
            let mut nc = ci + dc;
            while nr >= 0
                && nr < BOARD_SIZE as isize
                && nc >= 0
                && nc < BOARD_SIZE as isize
                && self.cells[Self::idx(nr as usize, nc as usize)] == player
            {
                coords.push(Self::idx(nr as usize, nc as usize));
                nr += dr;
                nc += dc;
            }
            nr = ri - dr;
            nc = ci - dc;
            while nr >= 0
                && nr < BOARD_SIZE as isize
                && nc >= 0
                && nc < BOARD_SIZE as isize
                && self.cells[Self::idx(nr as usize, nc as usize)] == player
            {
                coords.push(Self::idx(nr as usize, nc as usize));
                nr -= dr;
                nc -= dc;
            }
            if coords.len() >= WIN_LEN {
                for idx in coords {
                    mask[idx] = 1;
                }
                break;
            }
        }
        mask
    }

    /// Collect all cells in the orthogonal connected group containing `start`
    /// and report whether it has at least one liberty (fast early-exit).
    #[inline]
    pub fn group_has_liberty(&self, start: usize, player: u8, visited: &mut [bool; CELL_COUNT]) -> bool {
        let mut stack = [0usize; CELL_COUNT];
        let mut sp = 0usize;
        stack[sp] = start;
        sp += 1;
        visited[start] = true;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            let (r, c) = Self::rc(cur);
            for &(dr, dc) in &ORTHO_DIRS {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                    continue;
                }
                let nidx = Self::idx(nr as usize, nc as usize);
                let v = self.cells[nidx];
                if v == EMPTY {
                    return true;
                }
                if v == player && !visited[nidx] {
                    visited[nidx] = true;
                    stack[sp] = nidx;
                    sp += 1;
                }
            }
        }
        false
    }

    /// Collect all cells in a group whose liberty count is 0.
    fn collect_group(&self, start: usize, player: u8, out: &mut Vec<usize>, seen: &mut [bool; CELL_COUNT]) {
        let mut stack = [0usize; CELL_COUNT];
        let mut sp = 0usize;
        stack[sp] = start;
        sp += 1;
        seen[start] = true;
        while sp > 0 {
            sp -= 1;
            let cur = stack[sp];
            out.push(cur);
            let (r, c) = Self::rc(cur);
            for &(dr, dc) in &ORTHO_DIRS {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                    continue;
                }
                let nidx = Self::idx(nr as usize, nc as usize);
                if self.cells[nidx] == player && !seen[nidx] {
                    seen[nidx] = true;
                    stack[sp] = nidx;
                    sp += 1;
                }
            }
        }
    }

    /// Check whether `player` playing at `idx` is strictly legal under deployed rules:
    /// in-bounds, empty, not ko_idx, and not suicide (unless it wins or captures).
    pub fn is_legal_for(&self, idx: usize, player: u8) -> bool {
        if idx >= CELL_COUNT || self.cells[idx] != EMPTY {
            return false;
        }
        if self.ko_idx != KO_NONE && self.ko_idx as usize == idx {
            return false;
        }
        let (r, c) = Self::rc(idx);
        // Fast path: any empty orthogonal neighbor guarantees a liberty -> never suicide.
        for &(dr, dc) in &ORTHO_DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr >= 0 && nr < BOARD_SIZE as isize && nc >= 0 && nc < BOARD_SIZE as isize {
                if self.cells[Self::idx(nr as usize, nc as usize)] == EMPTY {
                    return true;
                }
            }
        }
        // Suicide-win exception: win is checked BEFORE suicide in GoInRowEngine.js
        if self.forms_win_at(r, c, player) {
            return true;
        }
        // Simulate placement on a lightweight clone (rare path: only surrounded cells)
        let mut tmp = self.cells;
        tmp[idx] = player;
        let opp = Self::opp(player);
        // Does it capture any adjacent opponent group?
        for &(dr, dc) in &ORTHO_DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                continue;
            }
            let nidx = Self::idx(nr as usize, nc as usize);
            if tmp[nidx] == opp && !slice_group_has_liberty(&tmp, nidx, opp) {
                return true;
            }
        }
        // Does own connected group still have at least one liberty?
        slice_group_has_liberty(&tmp, idx, player)
    }

    #[inline]
    pub fn is_legal(&self, idx: usize) -> bool {
        self.status == GameStatus::Playing && self.is_legal_for(idx, self.current_player)
    }

    /// Return a boolean mask of all legal moves for the current player.
    pub fn legal_mask(&self) -> [bool; CELL_COUNT] {
        let mut mask = [false; CELL_COUNT];
        if self.status != GameStatus::Playing {
            return mask;
        }
        for i in 0..CELL_COUNT {
            mask[i] = self.is_legal_for(i, self.current_player);
        }
        mask
    }

    pub fn has_any_legal_move(&self, player: u8) -> bool {
        for i in 0..CELL_COUNT {
            if self.is_legal_for(i, player) {
                return true;
            }
        }
        false
    }

    /// Apply a legal move for `self.current_player`, returning `Err` if illegal.
    pub fn play(&mut self, idx: usize) -> Result<MoveResult, &'static str> {
        if self.status != GameStatus::Playing {
            return Err("Game is not active");
        }
        if idx >= CELL_COUNT || self.cells[idx] != EMPTY {
            return Err("Intersection is occupied or out of bounds");
        }
        if self.ko_idx != KO_NONE && self.ko_idx as usize == idx {
            return Err("Move violates Ko rule");
        }

        let player = self.current_player;
        let opp = Self::opp(player);
        let (r, c) = Self::rc(idx);
        let z = Zobrist::global();

        // Place tentatively
        self.cells[idx] = player;

        // Check captures among adjacent opponent groups
        let mut captured_cells: Vec<usize> = Vec::with_capacity(8);
        let mut seen = [false; CELL_COUNT];
        for &(dr, dc) in &ORTHO_DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                continue;
            }
            let nidx = Self::idx(nr as usize, nc as usize);
            if self.cells[nidx] == opp && !seen[nidx] {
                let mut vis = [false; CELL_COUNT];
                if !self.group_has_liberty(nidx, opp, &mut vis) {
                    self.collect_group(nidx, opp, &mut captured_cells, &mut seen);
                }
            }
        }

        // Remove captured stones
        for &cidx in &captured_cells {
            self.cells[cidx] = EMPTY;
        }

        // Win check BEFORE suicide check (matches GoInRowEngine.js lines 103-114)
        let is_win = self.forms_win_at(r, c, player);

        if !is_win && captured_cells.is_empty() {
            let mut vis = [false; CELL_COUNT];
            if !self.group_has_liberty(idx, player, &mut vis) {
                // Rollback tentative placement
                self.cells[idx] = EMPTY;
                return Err("Suicide move not allowed");
            }
        }

        // Commit Zobrist updates
        let old_ko = if self.ko_idx == KO_NONE {
            CELL_COUNT
        } else {
            self.ko_idx as usize
        };
        self.hash ^= z.ko[old_ko];
        self.hash ^= z.stone[player as usize][idx];
        for &cidx in &captured_cells {
            self.hash ^= z.stone[opp as usize][cidx];
        }

        // Update captured count
        self.captured[player as usize] += captured_cells.len() as u16;

        // Update ko_idx (v2 simple ko — matches shared/src/engine.ts lines 217-223):
        // Set iff !is_win, a SINGLE stone (no orthogonal friendly neighbors) captures
        // EXACTLY ONE stone, and is left with EXACTLY ONE liberty (the captured point).
        self.ko_idx = if !is_win
            && captured_cells.len() == 1
            && self.is_single_stone_with_one_liberty(idx, player, captured_cells[0])
        {
            captured_cells[0] as u8
        } else {
            KO_NONE
        };
        let new_ko = if self.ko_idx == KO_NONE {
            CELL_COUNT
        } else {
            self.ko_idx as usize
        };
        self.hash ^= z.ko[new_ko];

        // History & ply
        self.second_last_move = self.last_move;
        self.last_move = idx as u8;
        self.ply += 1;

        if is_win {
            self.status = GameStatus::Win(player);
        } else if self.has_any_legal_move(opp) {
            self.current_player = opp;
            self.hash ^= z.side_to_move;
        } else {
            self.status = GameStatus::Draw;
        }

        Ok(MoveResult {
            captured_count: captured_cells.len() as u8,
            status: self.status,
        })
    }

    /// Return true iff `idx` is an isolated single stone of `player` whose sole
    /// liberty is `expected_lib` (used for the v2 simple ko rule).
    #[inline]
    fn is_single_stone_with_one_liberty(&self, idx: usize, player: u8, expected_lib: usize) -> bool {
        let (r, c) = Self::rc(idx);
        let mut empty_count = 0usize;
        let mut sole_empty = KO_NONE as usize;
        for &(dr, dc) in &ORTHO_DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                continue;
            }
            let nidx = Self::idx(nr as usize, nc as usize);
            let v = self.cells[nidx];
            if v == player {
                return false; // connected to a friendly stone -> group size >= 2
            }
            if v == EMPTY {
                empty_count += 1;
                sole_empty = nidx;
                if empty_count > 1 {
                    return false;
                }
            }
        }
        empty_count == 1 && sole_empty == expected_lib
    }

    /// Return a cloned board with `idx` played if legal.
    pub fn try_play(&self, idx: usize) -> Option<(Board, MoveResult)> {
        let mut next = self.clone();
        next.play(idx).ok().map(|res| (next, res))
    }

    /// Compute per-cell liberty counts (capped at 3: 1, 2, 3+) for all occupied cells.
    pub fn compute_group_liberties(&self) -> [u8; CELL_COUNT] {
        let mut out = [0u8; CELL_COUNT];
        let mut visited = [false; CELL_COUNT];
        let mut group = Vec::with_capacity(32);
        let mut lib_mark = [0u32; CELL_COUNT];
        let mut stamp: u32 = 0;

        for start in 0..CELL_COUNT {
            let p = self.cells[start];
            if p == EMPTY || visited[start] {
                continue;
            }
            group.clear();
            let mut stack = [0usize; CELL_COUNT];
            let mut sp = 0usize;
            stack[sp] = start;
            sp += 1;
            visited[start] = true;
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                lib_mark.fill(0);
                stamp = 1;
            }
            let mut libs: u8 = 0;

            while sp > 0 {
                sp -= 1;
                let cur = stack[sp];
                group.push(cur);
                let (r, c) = Self::rc(cur);
                for &(dr, dc) in &ORTHO_DIRS {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                        continue;
                    }
                    let nidx = Self::idx(nr as usize, nc as usize);
                    let v = self.cells[nidx];
                    if v == EMPTY {
                        if libs < 3 && lib_mark[nidx] != stamp {
                            lib_mark[nidx] = stamp;
                            libs += 1;
                        }
                    } else if v == p && !visited[nidx] {
                        visited[nidx] = true;
                        stack[sp] = nidx;
                        sp += 1;
                    }
                }
            }

            for &gidx in &group {
                out[gidx] = libs;
            }
        }
        out
    }
}

fn slice_group_has_liberty(cells: &[u8; CELL_COUNT], start: usize, player: u8) -> bool {
    let mut visited = [false; CELL_COUNT];
    let mut stack = [0usize; CELL_COUNT];
    let mut sp = 0usize;
    stack[sp] = start;
    sp += 1;
    visited[start] = true;
    while sp > 0 {
        sp -= 1;
        let cur = stack[sp];
        let (r, c) = Board::rc(cur);
        for &(dr, dc) in &ORTHO_DIRS {
            let nr = r as isize + dr;
            let nc = c as isize + dc;
            if nr < 0 || nr >= BOARD_SIZE as isize || nc < 0 || nc >= BOARD_SIZE as isize {
                continue;
            }
            let nidx = Board::idx(nr as usize, nc as usize);
            let v = cells[nidx];
            if v == EMPTY {
                return true;
            }
            if v == player && !visited[nidx] {
                visited[nidx] = true;
                stack[sp] = nidx;
                sp += 1;
            }
        }
    }
    false
}
