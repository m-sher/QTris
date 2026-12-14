use fusion_engine::board::{Board, BOARD_HEIGHT, FULL_ROW};
use fusion_engine::eval::EvalWeights;
use fusion_engine::header::{Move, Piece, SpinType};
use fusion_engine::search::find_best_move_with_scores;
use fusion_engine::search_config::{EngineMode, NnScoringMode, SearchConfig};
use fusion_engine::state::{GameState, PhaseState, SurgeState};
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn piece(name: &Value) -> Result<Piece, &'static str> {
    match name.as_str() {
        Some("I") => Ok(Piece::I),
        Some("J") => Ok(Piece::J),
        Some("L") => Ok(Piece::L),
        Some("O") => Ok(Piece::O),
        Some("S") => Ok(Piece::S),
        Some("T") => Ok(Piece::T),
        Some("Z") => Ok(Piece::Z),
        _ => Err("Invalid public piece"),
    }
}

fn name(piece: Piece) -> &'static str {
    match piece {
        Piece::I => "I",
        Piece::J => "J",
        Piece::L => "L",
        Piece::O => "O",
        Piece::S => "S",
        Piece::T => "T",
        Piece::Z => "Z",
    }
}

fn counter(request: &Value, key: &str) -> Result<u32, &'static str> {
    let value = request[key].as_i64().ok_or("Missing counter")?;
    u32::try_from(value.saturating_add(1)).map_err(|_| "Invalid counter")
}

fn game_state(request: Value) -> Result<GameState, &'static str> {
    let rows = request["board"].as_array().ok_or("Missing board")?;
    if rows.len() != BOARD_HEIGHT {
        return Err("Expected 40 board rows");
    }
    let mut board = Board::new();
    for (row, bits) in board.rows.iter_mut().zip(rows) {
        *row = bits
            .as_u64()
            .filter(|bits| *bits <= u64::from(FULL_ROW))
            .ok_or("Invalid board row")? as u16;
    }
    board.cols = std::array::from_fn(|column| board.col(column));
    let visible = request["preview"].as_array().ok_or("Missing previews")?;
    if visible.len() != 5 {
        return Err("Expected exactly five public previews");
    }
    let preview = visible.iter().map(piece).collect::<Result<Vec<_>, _>>()?;
    let mut state = GameState::new(board, piece(&request["active"])?, preview);
    if !request["hold"].is_null() {
        state.hold = Some(piece(&request["hold"])?);
    }
    state.b2b = counter(&request, "bank")?.min(255) as u8;
    state.combo = counter(&request, "combo")?;
    state.coaching.surge = match state.b2b {
        0 => SurgeState::Dormant,
        1..=2 => SurgeState::Building,
        _ => SurgeState::Active,
    };
    state.coaching.ply = request["lock"].as_u64().unwrap_or(0).min(u32::MAX as u64) as u32;
    state.coaching.phase = match state.coaching.ply {
        0..=7 => PhaseState::Opener,
        8..=27 => PhaseState::Midgame,
        _ => PhaseState::Endgame,
    };
    Ok(state)
}

fn root_move(mv: Move, hold: bool, score: f32) -> Value {
    let (x, y) = (mv.x(), mv.y());
    let offsets = mv.cells();
    let mut cells = [[x, y]; 4];
    for (cell, offset) in cells[1..].iter_mut().zip(offsets.coords) {
        *cell = [x + i32::from(offset.x), y + i32::from(offset.y)];
    }
    let spin = match mv.spin() {
        SpinType::NoSpin => "none",
        SpinType::Mini => "mini",
        SpinType::Full => "full",
    };
    json!({
        "location": {"type": name(mv.piece()), "cells": cells},
        "spin": spin,
        "hold": hold,
        "score": score,
    })
}

fn suggest(state: &GameState, config: &SearchConfig, weights: &EvalWeights) -> Value {
    let start = Instant::now();
    let found = find_best_move_with_scores(state, config, weights);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let Some(found) = found else {
        return json!({"status": "root-no-move", "reason": "empty-beam", "ms": ms, "moves": []});
    };
    let best = found.best.best_move;
    let chosen_rank = found.root_scores.iter().position(|&(mv, _)| mv == best);
    let mut roots = Vec::with_capacity(found.root_scores.len());
    roots.push(json!([
        chosen_rank.unwrap_or(0),
        root_move(best, found.best.hold_used, found.best.score)
    ]));
    for (rank, (mv, score)) in found.root_scores.iter().copied().enumerate() {
        if mv != best {
            roots.push(json!([
                rank,
                root_move(mv, mv.piece() != state.current, score)
            ]));
        }
    }
    json!({"status": "move", "reason": "beam", "ms": ms, "moves": roots})
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let width = args.next().expect("beam width").parse().expect("width");
    let depth = args.next().expect("beam depth").parse().expect("depth");
    let ms = args
        .next()
        .expect("milliseconds")
        .parse()
        .expect("milliseconds");
    let flat = args.next().expect("attack profile") == "flat-b2b";
    let mut config = SearchConfig {
        beam_width: width,
        depth,
        time_budget_ms: (ms != 0).then_some(ms),
        engine: EngineMode::Heuristic,
        nn_scoring: NnScoringMode::PolicyProxy,
        policy_proxy_weight: 0.0,
        extend_queue_7bag: false,
        quiescence_max_extensions: 0,
        ..SearchConfig::default()
    };
    if flat {
        config.attack_config.b2b_chaining = false;
        config.attack_config.pc_b2b = 1;
    }
    let weights = EvalWeights::default();
    let mut stdout = io::stdout().lock();
    let profile = json!({
        "beam_width": width, "depth": depth, "ms": config.time_budget_ms,
        "attack": if flat { "flat-b2b" } else { "tetra-league" },
        "engine": "heuristic", "queue_extension": false, "quiescence": false,
    });
    writeln!(stdout, "{}", json!({"ready": true, "profile": profile}))?;
    stdout.flush()?;
    for line in io::stdin().lock().lines() {
        let reply = match serde_json::from_str(&line?) {
            Ok(request) => match game_state(request) {
                Ok(state) => suggest(&state, &config, &weights),
                Err(error) => json!({"error": error}),
            },
            Err(error) => json!({"error": error.to_string()}),
        };
        writeln!(stdout, "{reply}")?;
        stdout.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_rows_fill_fusion_column_cache() {
        let mut rows = [0u16; BOARD_HEIGHT];
        rows[0] = 0x3fe;
        rows[12] = 1 | (1 << 9);
        let state = game_state(json!({
            "board": rows.as_slice(), "active": "T", "hold": null,
            "preview": ["I", "O", "S", "L", "Z"],
            "bank": 4, "combo": -1, "lock": 14
        }))
        .expect("public root");
        assert_eq!(state.board.height(), 13);
        assert_eq!(state.board.compute_cols()[0], 1 << 12);
        assert_eq!(state.board.compute_cols()[1], 1);
        assert_eq!(state.board.compute_cols()[9], 1 | (1 << 12));
    }
}
