use gorow_core::board::GameStatus;
use gorow_core::{
    extract_features, find_forcing_win, Board, SelfPlayConfig, SelfPlayPool, CELL_COUNT,
    FEATURE_PLANES, KO_NONE,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn f32_slice_to_ne_bytes(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for &v in data {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn ne_bytes_into_f32(raw: &[u8], out: &mut Vec<f32>, expected_floats: usize) -> PyResult<()> {
    let expected_bytes = expected_floats * 4;
    if raw.len() != expected_bytes {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Expected {} bytes ({} float32 values), got {} bytes",
            expected_bytes,
            expected_floats,
            raw.len()
        )));
    }
    out.clear();
    out.reserve(expected_floats);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(())
}

#[pyclass]
#[derive(Clone)]
pub struct PyBoard {
    inner: Board,
}

#[pymethods]
impl PyBoard {
    #[new]
    fn new() -> Self {
        Self {
            inner: Board::new(),
        }
    }

    fn clone_board(&self) -> Self {
        self.clone()
    }

    #[getter]
    fn current_player(&self) -> u8 {
        self.inner.current_player
    }

    #[getter]
    fn ply(&self) -> u16 {
        self.inner.ply
    }

    #[getter]
    fn ko_idx(&self) -> u8 {
        self.inner.ko_idx
    }

    #[getter]
    fn is_terminal(&self) -> bool {
        self.inner.status != GameStatus::Playing
    }

    #[getter]
    fn winner(&self) -> Option<u8> {
        match self.inner.status {
            GameStatus::Win(p) => Some(p),
            _ => None,
        }
    }

    #[getter]
    fn is_draw(&self) -> bool {
        self.inner.status == GameStatus::Draw
    }

    #[getter]
    fn hash(&self) -> u64 {
        self.inner.hash
    }

    fn cells(&self) -> Vec<u8> {
        self.inner.cells.to_vec()
    }

    fn legal_moves(&self) -> Vec<usize> {
        let mask = self.inner.legal_mask();
        (0..CELL_COUNT).filter(|&i| mask[i]).collect()
    }

    fn legal_mask(&self) -> Vec<bool> {
        self.inner.legal_mask().to_vec()
    }

    fn is_legal(&self, idx: usize) -> bool {
        self.inner.is_legal(idx)
    }

    fn play(&mut self, idx: usize) -> PyResult<u8> {
        self.inner
            .play(idx)
            .map(|r| r.captured_count)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e))
    }

    fn features(&self) -> Vec<u8> {
        let mut buf = [0u8; FEATURE_PLANES * CELL_COUNT];
        extract_features(&self.inner, &mut buf);
        buf.to_vec()
    }

    fn winning_line_mask(&self) -> Vec<u8> {
        self.inner.winning_line_mask().to_vec()
    }

    fn find_vcf(&self, max_depth: u8, node_budget: usize) -> Option<usize> {
        find_forcing_win(&self.inner, max_depth, node_budget)
    }

    #[staticmethod]
    #[pyo3(signature = (cells, current_player, ko_idx=None))]
    fn from_state(cells: Vec<u8>, current_player: u8, ko_idx: Option<u8>) -> PyResult<Self> {
        if cells.len() != CELL_COUNT {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Expected 169 cells",
            ));
        }
        let mut inner = Board::new();
        inner.cells.copy_from_slice(&cells);
        inner.current_player = current_player;
        inner.ko_idx = ko_idx.unwrap_or(KO_NONE);
        inner.recompute_hash();
        Ok(Self { inner })
    }
}

#[pyclass]
pub struct PySelfPlayPool {
    inner: SelfPlayPool,
    feat_buf: Vec<u8>,
    logits_buf: Vec<f32>,
    wdl_buf: Vec<f32>,
}

#[pymethods]
impl PySelfPlayPool {
    #[new]
    #[pyo3(signature = (
        num_games=256,
        fast_sims=16,
        full_sims=80,
        full_search_prob=0.25,
        fast_max_considered_actions=8,
        full_max_considered_actions=16,
        c_visit=50.0,
        c_scale=1.0,
        c_puct=1.5,
        draw_utility=0.0,
        max_plies=220,
        random_opening_prob=0.0,
        random_opening_max_plies=0,
        seed=42
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_games: usize,
        fast_sims: usize,
        full_sims: usize,
        full_search_prob: f32,
        fast_max_considered_actions: usize,
        full_max_considered_actions: usize,
        c_visit: f32,
        c_scale: f32,
        c_puct: f32,
        draw_utility: f32,
        max_plies: u16,
        random_opening_prob: f32,
        random_opening_max_plies: u16,
        seed: u64,
    ) -> Self {
        let cfg = SelfPlayConfig {
            num_games: num_games.max(1),
            fast_sims,
            full_sims,
            full_search_prob,
            fast_max_considered_actions,
            full_max_considered_actions,
            c_visit,
            c_scale,
            c_puct,
            draw_utility,
            max_plies,
            random_opening_prob,
            random_opening_max_plies,
            seed,
        };
        let n = cfg.num_games;
        Self {
            inner: SelfPlayPool::new(cfg),
            feat_buf: vec![0u8; n * FEATURE_PLANES * CELL_COUNT],
            logits_buf: Vec::with_capacity(n * CELL_COUNT),
            wdl_buf: Vec::with_capacity(n * 3),
        }
    }

    #[getter]
    fn num_games(&self) -> usize {
        self.inner.num_games()
    }

    fn pending_samples(&self) -> usize {
        self.inner.pending_samples()
    }

    /// Return a contiguous `bytes` object of shape `(num_games, 22, 13, 13)` uint8.
    fn collect_eval_batch<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.inner.fill_eval_features(&mut self.feat_buf);
        PyBytes::new_bound(py, &self.feat_buf)
    }

    /// Apply native-endian float32 `bytes` for `policy_logits` `(num_games, 169)`
    /// and `wdl_probs` `(num_games, 3)`. Returns `pending_samples()`.
    fn apply_eval_batch(&mut self, logits_bytes: &[u8], wdl_bytes: &[u8]) -> PyResult<usize> {
        let n = self.inner.num_games();
        ne_bytes_into_f32(logits_bytes, &mut self.logits_buf, n * CELL_COUNT)?;
        ne_bytes_into_f32(wdl_bytes, &mut self.wdl_buf, n * 3)?;
        Ok(self.inner.apply_evals(&self.logits_buf, &self.wdl_buf))
    }

    /// Drain all completed training samples as a dict of raw byte buffers.
    fn drain_samples<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let batch = self.inner.drain_samples();
        let dict = PyDict::new_bound(py);
        dict.set_item("count", batch.count)?;
        dict.set_item("states", PyBytes::new_bound(py, &batch.states))?;
        dict.set_item(
            "policy",
            PyBytes::new_bound(py, &f32_slice_to_ne_bytes(&batch.policy)),
        )?;
        dict.set_item("wdl", PyBytes::new_bound(py, &batch.wdl))?;
        dict.set_item(
            "opp_policy",
            PyBytes::new_bound(py, &f32_slice_to_ne_bytes(&batch.opp_policy)),
        )?;
        dict.set_item(
            "has_opp",
            PyBytes::new_bound(py, &f32_slice_to_ne_bytes(&batch.has_opp)),
        )?;
        dict.set_item("winline", PyBytes::new_bound(py, &batch.winline))?;
        dict.set_item("survival", PyBytes::new_bound(py, &batch.survival))?;
        dict.set_item(
            "log_plies",
            PyBytes::new_bound(py, &f32_slice_to_ne_bytes(&batch.log_plies)),
        )?;
        Ok(dict)
    }

    /// Return cumulative self-play statistics as a dict.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.inner.stats();
        let dict = PyDict::new_bound(py);
        dict.set_item("games_completed", s.games_completed)?;
        dict.set_item("p1_wins", s.p1_wins)?;
        dict.set_item("p2_wins", s.p2_wins)?;
        dict.set_item("draws", s.draws)?;
        dict.set_item("total_samples_emitted", s.total_samples_emitted)?;
        dict.set_item("total_evals", s.total_evals)?;
        let avg_plies = if s.games_completed > 0 {
            (s.total_plies_completed as f64) / (s.games_completed as f64)
        } else {
            0.0
        };
        dict.set_item("avg_game_plies", avg_plies)?;
        Ok(dict)
    }
}

#[pymodule]
fn gorow_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBoard>()?;
    m.add_class::<PySelfPlayPool>()?;
    m.add("CELL_COUNT", CELL_COUNT)?;
    m.add("FEATURE_PLANES", FEATURE_PLANES)?;
    Ok(())
}
