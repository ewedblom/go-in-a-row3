//! Exact capture-aware tactical guard & Victory-by-Continuous-Fours (VCF) solver.
//!
//! Unlike pure Gomoku, a 4-in-a-row in Go-in-Row can be defended not only by filling
//! the empty winning square, but also by *capturing* a stone inside the threatening line
//! (or by making an immediate counter-win).

use crate::board::{Board, GameStatus, CELL_COUNT, EMPTY};

/// Return all legal immediate winning moves for `player`.
pub fn immediate_wins(board: &Board, player: u8) -> Vec<usize> {
    let mut wins = Vec::new();
    for i in 0..CELL_COUNT {
        if board.cells[i] == EMPTY && board.is_legal_for(i, player) {
            let (r, c) = Board::rc(i);
            if board.forms_win_at(r, c, player) {
                wins.push(i);
            }
        }
    }
    wins
}

/// If the opponent currently has >= 1 immediate win-in-1 move, return ONLY the legal
/// moves for `board.current_player` that leave the opponent with 0 immediate wins
/// (automatically covering blocking squares AND captures that break the opponent's 4).
/// Returns `None` if the opponent has no immediate win-in-1 threat.
pub fn must_block_moves(board: &Board) -> Option<Vec<usize>> {
    if board.status != GameStatus::Playing {
        return None;
    }
    let me = board.current_player;
    let opp = Board::opp(me);
    let opp_wins = immediate_wins(board, opp);
    if opp_wins.is_empty() {
        return None;
    }
    let mut defenses = Vec::new();
    for i in 0..CELL_COUNT {
        if !board.is_legal_for(i, me) {
            continue;
        }
        if let Some((next, res)) = board.try_play(i) {
            if matches!(res.status, GameStatus::Win(p) if p == me) {
                defenses.push(i);
                continue;
            }
            if next.status == GameStatus::Playing && immediate_wins(&next, opp).is_empty() {
                defenses.push(i);
            }
        }
    }
    Some(defenses)
}

/// Return true if playing `mv` leaves `board.current_player` with >= 1 immediate winning reply
/// on the very next turn (a forcing four / capture-assisted four).
fn creates_immediate_win_threat(next: &Board, attacker: u8) -> bool {
    !immediate_wins(next, attacker).is_empty()
}

/// Bounded capture-aware VCF search for `board.current_player`.
/// Returns `Some(winning_move)` if a forced win is proven within `max_depth` plies
/// (attacker moves count as 1, defender replies count as 1) and `node_budget` nodes.
pub fn find_forcing_win(board: &Board, max_depth: u8, node_budget: usize) -> Option<usize> {
    if board.status != GameStatus::Playing {
        return None;
    }
    let me = board.current_player;
    // 1-ply immediate win
    let wins = immediate_wins(board, me);
    if let Some(&w) = wins.first() {
        return Some(w);
    }
    if max_depth < 3 {
        return None;
    }
    let mut nodes = 0usize;
    let mut candidates = Vec::with_capacity(24);
    for i in 0..CELL_COUNT {
        if !board.is_legal_for(i, me) {
            continue;
        }
        if let Some((next, res)) = board.try_play(i) {
            if matches!(res.status, GameStatus::Win(p) if p == me) {
                return Some(i);
            }
            if next.status == GameStatus::Playing && creates_immediate_win_threat(&next, me) {
                // Only consider forcing moves where opponent doesn't already have an unblocked win
                let opp = Board::opp(me);
                if immediate_wins(&next, opp).is_empty() {
                    candidates.push((i, next));
                }
            }
        }
    }

    for (mv, next) in candidates {
        if defender_loses_vcf(&next, me, max_depth - 1, &mut nodes, node_budget) {
            return Some(mv);
        }
        if nodes >= node_budget {
            break;
        }
    }
    None
}

fn defender_loses_vcf(
    board: &Board,
    attacker: u8,
    depth_left: u8,
    nodes: &mut usize,
    node_budget: usize,
) -> bool {
    *nodes += 1;
    if *nodes >= node_budget || depth_left == 0 {
        return false;
    }
    let defender = Board::opp(attacker);
    if board.current_player != defender || board.status != GameStatus::Playing {
        return false;
    }
    // Defender wins immediately -> attacker's VCF fails
    if !immediate_wins(board, defender).is_empty() {
        return false;
    }
    // Enumerate all legal moves that stop attacker's immediate win (blocks + captures)
    let defenses = match must_block_moves(board) {
        Some(d) => d,
        None => return false, // Not actually in check
    };
    if defenses.is_empty() {
        return true; // Every legal move loses next turn
    }
    // If too many ways to break the threat, prune early
    if defenses.len() > 6 {
        return false;
    }
    for d in defenses {
        let Some((next, res)) = board.try_play(d) else {
            continue;
        };
        if !matches!(res.status, GameStatus::Playing) {
            return false; // Defender won or drew
        }
        if !attacker_wins_vcf(&next, attacker, depth_left - 1, nodes, node_budget) {
            return false;
        }
    }
    true
}

fn attacker_wins_vcf(
    board: &Board,
    attacker: u8,
    depth_left: u8,
    nodes: &mut usize,
    node_budget: usize,
) -> bool {
    *nodes += 1;
    if *nodes >= node_budget {
        return false;
    }
    if !immediate_wins(board, attacker).is_empty() {
        return true;
    }
    if depth_left < 2 || board.status != GameStatus::Playing || board.current_player != attacker {
        return false;
    }
    let opp = Board::opp(attacker);
    for i in 0..CELL_COUNT {
        if !board.is_legal_for(i, attacker) {
            continue;
        }
        let Some((next, res)) = board.try_play(i) else {
            continue;
        };
        if matches!(res.status, GameStatus::Win(p) if p == attacker) {
            return true;
        }
        if next.status == GameStatus::Playing
            && immediate_wins(&next, opp).is_empty()
            && creates_immediate_win_threat(&next, attacker)
        {
            if defender_loses_vcf(&next, attacker, depth_left - 1, nodes, node_budget) {
                return true;
            }
            if *nodes >= node_budget {
                return false;
            }
        }
    }
    false
}
