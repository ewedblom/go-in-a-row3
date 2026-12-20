"""Unit & integration tests for GoRowNet, ReplayBuffer, SelfPlayRunner, D4 symmetry,
checkpoint save/resume, and ONNX export.

Run locally without Rust/CUDA:
  python tests/test_training_pipeline.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRAINING_DIR = os.path.join(ROOT, "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from model import BOARD_SIZE, CELL_COUNT, IN_PLANES, GoRowNet, GoRowNetExportWrapper, count_inference_params
from symmetry import apply_d4, augment_batch, invert_d4
from train_gumbel import (
    ReplayBuffer,
    SelfPlayRunner,
    compute_loss,
    cosine_lr,
    decode_sample_dict,
    save_checkpoint,
    update_ema,
)


class MockSelfPlayPool:
    """Exact byte-level mirror of `gorow_py.PySelfPlayPool` for local testing."""

    def __init__(self, num_games: int = 8) -> None:
        self.num_games = num_games
        self._step = 0
        self._pending = 0
        self._games_completed = 0
        self._total_evals = 0
        self._total_samples = 0

    def pending_samples(self) -> int:
        return self._pending

    def collect_eval_batch(self) -> bytes:
        arr = np.random.randint(
            0, 2, size=(self.num_games, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8
        )
        return arr.tobytes()

    def apply_eval_batch(self, logits_bytes: bytes, wdl_bytes: bytes) -> int:
        logits = np.frombuffer(logits_bytes, dtype=np.float32)
        wdl = np.frombuffer(wdl_bytes, dtype=np.float32)
        assert logits.shape == (self.num_games * CELL_COUNT,)
        assert wdl.shape == (self.num_games * 3,)
        assert np.all(np.isfinite(logits))
        assert np.all(np.isfinite(wdl))
        wdl_2d = wdl.reshape(self.num_games, 3)
        np.testing.assert_allclose(wdl_2d.sum(axis=-1), 1.0, atol=1e-4)

        self._step += 1
        self._total_evals += self.num_games
        if self._step % 2 == 0:
            self._games_completed += 1
            self._pending += 6
            self._total_samples += 6
        return self._pending

    def drain_samples(self) -> dict[str, object]:
        n = self._pending
        self._pending = 0
        states = np.random.randint(0, 2, size=(n, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        raw_p = np.random.rand(n, CELL_COUNT).astype(np.float32)
        policy = raw_p / raw_p.sum(axis=1, keepdims=True)
        wdl = np.random.randint(0, 3, size=(n,), dtype=np.uint8)
        raw_op = np.random.rand(n, CELL_COUNT).astype(np.float32)
        opp_policy = raw_op / raw_op.sum(axis=1, keepdims=True)
        has_opp = np.ones((n,), dtype=np.float32)
        winline = np.zeros((n, CELL_COUNT), dtype=np.uint8)
        if n > 0:
            winline[:, :5] = 1
        survival = np.random.randint(0, 3, size=(n, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        log_plies = np.log1p(np.random.uniform(1, 40, size=(n,)).astype(np.float32))
        return {
            "count": n,
            "states": states.tobytes(),
            "policy": policy.tobytes(),
            "wdl": wdl.tobytes(),
            "opp_policy": opp_policy.tobytes(),
            "has_opp": has_opp.tobytes(),
            "winline": winline.tobytes(),
            "survival": survival.tobytes(),
            "log_plies": log_plies.tobytes(),
        }

    def stats(self) -> dict[str, object]:
        return {
            "games_completed": self._games_completed,
            "p1_wins": self._games_completed,
            "p2_wins": 0,
            "draws": 0,
            "total_samples_emitted": self._total_samples,
            "total_evals": self._total_evals,
            "avg_game_plies": 24.0,
        }


class TrainingPipelineTests(unittest.TestCase):
    def test_d4_symmetry_invertibility(self) -> None:
        x = torch.arange(BOARD_SIZE * BOARD_SIZE, dtype=torch.float32).view(1, 1, BOARD_SIZE, BOARD_SIZE)
        for sid in range(8):
            y = apply_d4(x, sid)
            z = invert_d4(y, sid)
            self.assertTrue(torch.equal(x, z), f"D4 inverse failed for sym_id={sid}")

    def test_replay_buffer_wraparound_and_dtypes(self) -> None:
        buf = ReplayBuffer(capacity=10)
        pool = MockSelfPlayPool(num_games=4)
        for _ in range(4):
            pool._pending = 4
            decoded = decode_sample_dict(pool.drain_samples())
            assert decoded is not None
            buf.push_batch(*decoded)
        self.assertEqual(buf.size, 10)
        self.assertEqual(buf.ptr, 6)

        batch = buf.sample(8, torch.device("cpu"))
        self.assertEqual(batch["states"].dtype, torch.float32)
        self.assertEqual(batch["wdl"].dtype, torch.long)
        self.assertEqual(batch["winline"].dtype, torch.float32)
        self.assertEqual(batch["survival"].dtype, torch.long)
        self.assertEqual(tuple(batch["states"].shape), (8, IN_PLANES, BOARD_SIZE, BOARD_SIZE))

    def test_selfplay_runner_to_sgd_and_resume(self) -> None:
        device = torch.device("cpu")
        model = GoRowNet().to(device)
        ema = GoRowNet().to(device)
        ema.load_state_dict(model.state_dict())
        opt = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9, nesterov=True)

        buf = ReplayBuffer(capacity=64)
        pool = MockSelfPlayPool(num_games=8)
        runner = SelfPlayRunner(pool=pool, device=device, use_amp=False, amp_dtype=torch.float32)

        added = runner.generate_into(ema, buf, target_new_samples=18)
        self.assertGreaterEqual(added, 18)
        self.assertEqual(buf.size, added)

        batch = buf.sample(8, device)
        s_aug, p_aug, op_aug, w_aug, sv_aug = augment_batch(
            batch["states"],
            batch["policy"],
            batch["opp_policy"],
            batch["winline"],
            batch["survival"],
        )
        out = model(s_aug, return_aux=True)
        loss, metrics = compute_loss(
            out,
            p_aug,
            batch["wdl"],
            op_aug,
            batch["has_opp"],
            w_aug,
            sv_aug,
            batch["log_plies"],
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(metrics["loss_total"], 0.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        update_ema(ema, model, beta=0.998)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "latest.pt")
            save_checkpoint(ckpt_path, model, ema, opt, step=5, meta=runner.stats())
            loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.assertEqual(loaded["step"], 5)
            self.assertIn("ema_model", loaded)
            self.assertEqual(loaded["meta"]["games_completed"], runner.stats()["games_completed"])

            # Verify inference export wrapper produces exact inference shapes & param count
            wrapper = GoRowNetExportWrapper(ema).eval()
            dummy = torch.zeros(2, IN_PLANES, BOARD_SIZE, BOARD_SIZE)
            pol, wdl = wrapper(dummy)
            self.assertEqual(tuple(pol.shape), (2, CELL_COUNT))
            self.assertEqual(tuple(wdl.shape), (2, 3))
            self.assertGreater(count_inference_params(ema), 500_000)

    def test_cosine_lr_schedule(self) -> None:
        self.assertAlmostEqual(cosine_lr(0, 1000, 1e-2, 3e-4, warmup=100), 1e-4)
        self.assertAlmostEqual(cosine_lr(99, 1000, 1e-2, 3e-4, warmup=100), 1e-2)
        self.assertAlmostEqual(cosine_lr(1000, 1000, 1e-2, 3e-4, warmup=100), 3e-4)


if __name__ == "__main__":
    unittest.main()
