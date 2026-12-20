use gorow_core::{board::GameStatus, Board, BOARD_SIZE, CELL_COUNT, KO_NONE};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};

#[derive(Deserialize)]
struct Request {
    cmd: String,
    #[serde(default)]
    board: Vec<u8>,
    #[serde(default = "default_player")]
    player: u8,
    #[serde(default)]
    ko_index: Option<u8>,
    #[serde(default)]
    row: Option<usize>,
    #[serde(default)]
    col: Option<usize>,
}

fn default_player() -> u8 {
    1
}

#[derive(Serialize)]
struct Response {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    board: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ko_index: Option<Option<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    captured_count: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    winner: Option<Option<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    legal: Option<bool>,
}

fn load_board(req: &Request) -> Result<Board, &'static str> {
    if req.board.len() != CELL_COUNT {
        return Err("Expected board length 169");
    }
    let mut b = Board::new();
    b.cells.copy_from_slice(&req.board);
    b.current_player = req.player;
    b.ko_idx = req.ko_index.unwrap_or(KO_NONE);
    b.recompute_hash();
    Ok(b)
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let resp = match serde_json::from_str::<Request>(&line) {
            Err(e) => Response {
                ok: false,
                error: Some(format!("bad json: {e}")),
                board: None,
                ko_index: None,
                captured_count: None,
                status: None,
                winner: None,
                legal: None,
            },
            Ok(req) => handle(req),
        };
        if serde_json::to_writer(&mut out, &resp).is_err() {
            break;
        }
        if out.write_all(b"\n").is_err() || out.flush().is_err() {
            break;
        }
    }
}

fn handle(req: Request) -> Response {
    let err_resp = |msg: &str| Response {
        ok: false,
        error: Some(msg.to_string()),
        board: None,
        ko_index: None,
        captured_count: None,
        status: None,
        winner: None,
        legal: None,
    };

    let mut b = match load_board(&req) {
        Ok(b) => b,
        Err(e) => return err_resp(e),
    };
    let (Some(r), Some(c)) = (req.row, req.col) else {
        return err_resp("Missing row or col");
    };
    if r >= BOARD_SIZE || c >= BOARD_SIZE {
        return Response {
            ok: true,
            error: None,
            board: None,
            ko_index: None,
            captured_count: None,
            status: None,
            winner: None,
            legal: Some(false),
        };
    }
    let idx = Board::idx(r, c);

    match req.cmd.as_str() {
        "is_legal" => Response {
            ok: true,
            error: None,
            board: None,
            ko_index: None,
            captured_count: None,
            status: None,
            winner: None,
            legal: Some(b.is_legal(idx)),
        },
        "play" => match b.play(idx) {
            Ok(res) => {
                let (status, winner) = match res.status {
                    GameStatus::Playing => ("playing".to_string(), None),
                    GameStatus::Win(p) => ("finished".to_string(), Some(p)),
                    GameStatus::Draw => ("finished".to_string(), None),
                };
                let ko_out = if b.ko_idx == KO_NONE {
                    None
                } else {
                    Some(b.ko_idx)
                };
                Response {
                    ok: true,
                    error: None,
                    board: Some(b.cells.to_vec()),
                    ko_index: Some(ko_out),
                    captured_count: Some(res.captured_count),
                    status: Some(status),
                    winner: Some(winner),
                    legal: Some(true),
                }
            }
            Err(e) => err_resp(e),
        },
        _ => err_resp("Unknown cmd"),
    }
}
