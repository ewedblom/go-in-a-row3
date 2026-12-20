//! 22 equivariant binary input planes `[22, 13, 13]` in side-to-move POV.
//!
//! Planes:
//!  0: my_stones
//!  1: opp_stones
//!  2: empty
//!  3: ko_point
//!  4: last_move
//!  5: second_last_move
//!  6: my_group_1_lib (atari)
//!  7: my_group_2_lib
//!  8: my_group_3+_lib
//!  9: opp_group_1_lib (capturable now)
//! 10: opp_group_2_lib
//! 11: opp_group_3+_lib
//! 12: is_legal (incl. Ko & suicide-win)
//! 13: my_win_in_1
//! 14: opp_win_in_1
//! 15: is_capture_move (for me)
//! 16: is_self_atari (for me)
//! 17: my_open_or_closed_4 (placing here creates a 4-in-a-row threat)
//! 18: opp_open_or_closed_4
//! 19: my_open_3 (placing here creates an open 3: .OOO.)
//! 20: opp_open_3
//! 21: ones_plane (board boundary indicator with zero-padded convs)

use crate::board::{Board, BOARD_SIZE, CELL_COUNT, EMPTY, KO_NONE, LINE_DIRS, ORTHO_DIRS};

pub const FEATURE_PLANES: usize = 22;

#[inline(always)]
fn set_plane(buf: &mut [u8], plane: usize, idx: usize) {
    buf[plane * CELL_COUNT + idx] = 1;
}

/// Check if placing `player` at `(r, c)` produces a 4-in-a-row with at least one open end
/// (i.e. a live threat to win on the next move if unblocked).
fn creates_threat_4(cells: &[u8; CELL_COUNT], r: usize, c: usize, player: u8) -> bool {
    let ri = r as isize;
    let ci = c as isize;
    for &(dr, dc) in &LINE_DIRS {
        let mut count = 1usize;
        let mut nr = ri + dr;
        let mut nc = ci + dc;
        while nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == player
        {
            count += 1;
            nr += dr;
            nc += dc;
        }
        let open_pos = nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == EMPTY;

        nr = ri - dr;
        nc = ci - dc;
        while nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == player
        {
            count += 1;
            nr -= dr;
            nc -= dc;
        }
        let open_neg = nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == EMPTY;

        if count == 4 && (open_pos || open_neg) {
            return true;
        }
    }
    false
}

/// Check if placing `player` at `(r, c)` creates a straight open 3 (`.OOO.`).
fn creates_open_3(cells: &[u8; CELL_COUNT], r: usize, c: usize, player: u8) -> bool {
    let ri = r as isize;
    let ci = c as isize;
    for &(dr, dc) in &LINE_DIRS {
        let mut count = 1usize;
        let mut nr = ri + dr;
        let mut nc = ci + dc;
        while nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == player
        {
            count += 1;
            nr += dr;
            nc += dc;
        }
        let open_pos = nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == EMPTY;

        nr = ri - dr;
        nc = ci - dc;
        while nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == player
        {
            count += 1;
            nr -= dr;
            nc -= dc;
        }
        let open_neg = nr >= 0
            && nr < BOARD_SIZE as isize
            && nc >= 0
            && nc < BOARD_SIZE as isize
            && cells[Board::idx(nr as usize, nc as usize)] == EMPTY;

        if count == 3 && open_pos && open_neg {
            return true;
        }
    }
    false
}

/// Fast exact self-atari check when placing `me` at empty `idx` captures no opponent stones.
/// Returns true iff the resulting connected group of `me` containing `idx` has exactly 1 liberty.
fn is_self_atari_no_capture(cells: &[u8; CELL_COUNT], idx: usize, me: u8) -> bool {
    let (r0, c0) = Board::rc(idx);
    let mut direct_empty = 0usize;
    let mut has_friendly_neighbor = false;
    for &(dr, dc) in &ORTHO_DIRS {
        let nr = r0 as isize + dr;
        let nc = c0 as isize + dc;
        if nr >= 0 && nr < BOARD_SIZE as isize && nc >= 0 && nc < BOARD_SIZE as isize {
            let v = cells[Board::idx(nr as usize, nc as usize)];
            if v == EMPTY {
                direct_empty += 1;
                if direct_empty >= 2 {
                    return false;
                }
            } else if v == me {
                has_friendly_neighbor = true;
            }
        }
    }
    if !has_friendly_neighbor {
        return direct_empty == 1;
    }

    let mut visited = [false; CELL_COUNT];
    let mut stack = [0usize; CELL_COUNT];
    let mut sp = 0usize;
    visited[idx] = true;
    stack[sp] = idx;
    sp += 1;

    let mut lib_count = 0usize;
    let mut first_lib = usize::MAX;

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
            if nidx == idx {
                continue;
            }
            let v = cells[nidx];
            if v == EMPTY {
                if lib_count == 0 {
                    first_lib = nidx;
                    lib_count = 1;
                } else if nidx != first_lib {
                    return false;
                }
            } else if v == me && !visited[nidx] {
                visited[nidx] = true;
                stack[sp] = nidx;
                sp += 1;
            }
        }
    }

    lib_count == 1
}

/// Extract `[22 * 169]` uint8 feature planes into `out`.
pub fn extract_features(board: &Board, out: &mut [u8; FEATURE_PLANES * CELL_COUNT]) {
    out.fill(0);
    let me = board.current_player;
    let opp = Board::opp(me);
    let libs = board.compute_group_liberties();

    // Planes 0-2, 6-11, 21
    for i in 0..CELL_COUNT {
        let v = board.cells[i];
        if v == me {
            set_plane(out, 0, i);
            let lb = libs[i];
            if lb == 1 {
                set_plane(out, 6, i);
            } else if lb == 2 {
                set_plane(out, 7, i);
            } else if lb >= 3 {
                set_plane(out, 8, i);
            }
        } else if v == opp {
            set_plane(out, 1, i);
            let lb = libs[i];
            if lb == 1 {
                set_plane(out, 9, i);
            } else if lb == 2 {
                set_plane(out, 10, i);
            } else if lb >= 3 {
                set_plane(out, 11, i);
            }
        } else {
            set_plane(out, 2, i);
        }
        set_plane(out, 21, i);
    }

    // Planes 3-5
    if board.ko_idx != KO_NONE {
        set_plane(out, 3, board.ko_idx as usize);
    }
    if board.last_move != KO_NONE {
        set_plane(out, 4, board.last_move as usize);
    }
    if board.second_last_move != KO_NONE {
        set_plane(out, 5, board.second_last_move as usize);
    }

    // Planes 12-20 on empty cells
    for i in 0..CELL_COUNT {
        if board.cells[i] != EMPTY {
            continue;
        }
        let (r, c) = Board::rc(i);
        let legal_me = board.is_legal_for(i, me);
        if legal_me {
            set_plane(out, 12, i);
            if board.forms_win_at(r, c, me) {
                set_plane(out, 13, i);
            }
            // Check if move captures an adjacent opp group in atari
            let mut captures = false;
            for &(dr, dc) in &ORTHO_DIRS {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nr < BOARD_SIZE as isize && nc >= 0 && nc < BOARD_SIZE as isize {
                    let nidx = Board::idx(nr as usize, nc as usize);
                    if board.cells[nidx] == opp && libs[nidx] == 1 {
                        captures = true;
                        break;
                    }
                }
            }
            if captures {
                set_plane(out, 15, i);
            } else if is_self_atari_no_capture(&board.cells, i, me) {
                set_plane(out, 16, i);
            }
        }
        if board.is_legal_for(i, opp) && board.forms_win_at(r, c, opp) {
            set_plane(out, 14, i);
        }
        if creates_threat_4(&board.cells, r, c, me) {
            set_plane(out, 17, i);
        }
        if creates_threat_4(&board.cells, r, c, opp) {
            set_plane(out, 18, i);
        }
        if creates_open_3(&board.cells, r, c, me) {
            set_plane(out, 19, i);
        }
        if creates_open_3(&board.cells, r, c, opp) {
            set_plane(out, 20, i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{P1, P2};

    #[test]
    fn fast_self_atari_matches_try_play_reference() {
        // Build a tactical board with corner/edge/connected self-atari cases
        let mut b = Board::new();
        // Surround (0, 1) with P2 except (0, 0), so P1 at (0, 0) has 1 liberty at (0, 1)
        b.cells[Board::idx(1, 0)] = P2;
        // Connect two P1 stones near edge with 2 liberties, filling one makes self-atari
        b.cells[Board::idx(5, 5)] = P1;
        b.cells[Board::idx(4, 5)] = P2;
        b.cells[Board::idx(6, 5)] = P2;
        b.cells[Board::idx(5, 4)] = P2;
        b.cells[Board::idx(4, 6)] = P2;
        b.cells[Board::idx(6, 6)] = P2;
        b.current_player = P1;
        b.recompute_hash();

        let libs = b.compute_group_liberties();
        let opp = Board::opp(b.current_player);
        for i in 0..CELL_COUNT {
            if b.cells[i] != EMPTY || !b.is_legal(i) {
                continue;
            }
            let (r, c) = Board::rc(i);
            let mut captures = false;
            for &(dr, dc) in &ORTHO_DIRS {
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nr < BOARD_SIZE as isize && nc >= 0 && nc < BOARD_SIZE as isize {
                    let nidx = Board::idx(nr as usize, nc as usize);
                    if b.cells[nidx] == opp && libs[nidx] == 1 {
                        captures = true;
                        break;
                    }
                }
            }
            if !captures {
                let fast = is_self_atari_no_capture(&b.cells, i, b.current_player);
                let ref_val = b
                    .try_play(i)
                    .map(|(next, _)| next.compute_group_liberties()[i] == 1)
                    .unwrap_or(false);
                assert_eq!(fast, ref_val, "mismatch at cell {}", i);
            }
        }
    }
}
