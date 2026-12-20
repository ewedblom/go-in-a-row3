"""Gumbel AlphaZero + KataGo Playout Cap Randomization training loop for GoRowNet.

Supports:
- Multi-task loss: policy CE + 1.5*WDL CE + 0.15*opp_policy CE + 0.30*winline BCE
  + 0.25*survival CE + 0.10*Huber(log remaining plies) + weight decay
- Batched Rust self-play via `gorow_py.PySelfPlayPool` (Gumbel AlphaZero + PCR)
- Single-GPU and multi-GPU DDP (`torchrun --standalone --nproc_per_node=N`)
- Exact D4 dihedral symmetry augmentation (8x free data)
- Compact vectorized sliding-window replay buffer
- AMP (BF16/FP16 on CUDA, FP32 on CPU)
- Polyak EMA weights (beta=0.998) for stable self-play & checkpointing
- Atomic periodic & milestone checkpoint archiving (+ graceful SIGTERM/SIGINT save)
- Fast smoke-test mode (`--smoke-test`) runnable in seconds on CPU without CUDA/Rust
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import signal
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from model import BOARD_SIZE, CELL_COUNT, IN_PLANES, GoRowNet
from symmetry import augment_batch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None  # type: ignore[assignment]


@dataclass
class TrainConfig:
    batch_size: int = 512
    lr_max: float = 1e-2
    lr_min: float = 3e-4
    weight_decay: float = 1e-4
    ema_beta: float = 0.998
    buffer_capacity: int = 2_000_000
    min_buffer: int = 4096
    samples_per_step: int = 64
    num_games: int = 256
    fast_sims: int = 16
    full_sims: int = 80
    full_search_prob: float = 0.25
    fast_max_considered_actions: int = 8
    full_max_considered_actions: int = 16
    max_plies: int = 220
    checkpoint_dir: str = "checkpoints"
    checkpoint_every_minutes: float = 30.0
    total_steps: int = 200_000
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ReplayBuffer:
    """Memory-compact ring replay buffer using vectorized slice writes."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self.size = 0
        self.ptr = 0
        self.states = np.zeros((self.capacity, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        self.policy = np.zeros((self.capacity, CELL_COUNT), dtype=np.float32)
        self.wdl = np.zeros((self.capacity,), dtype=np.uint8)  # 0=W, 1=D, 2=L
        self.opp_policy = np.zeros((self.capacity, CELL_COUNT), dtype=np.float32)
        self.has_opp = np.zeros((self.capacity,), dtype=np.float32)
        self.winline = np.zeros((self.capacity, CELL_COUNT), dtype=np.uint8)
        self.survival = np.zeros((self.capacity, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        self.log_plies = np.zeros((self.capacity,), dtype=np.float32)

    def push_batch(
        self,
        states: np.ndarray,
        policy: np.ndarray,
        wdl: np.ndarray,
        opp_policy: np.ndarray,
        has_opp: np.ndarray,
        winline: np.ndarray,
        survival: np.ndarray,
        log_plies: np.ndarray,
    ) -> None:
        n = int(states.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            offset = n - self.capacity
            self.states[:] = states[offset:]
            self.policy[:] = policy[offset:]
            self.wdl[:] = wdl[offset:]
            self.opp_policy[:] = opp_policy[offset:]
            self.has_opp[:] = has_opp[offset:]
            self.winline[:] = winline[offset:]
            self.survival[:] = survival[offset:]
            self.log_plies[:] = log_plies[offset:]
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.states[sl] = states
            self.policy[sl] = policy
            self.wdl[sl] = wdl
            self.opp_policy[sl] = opp_policy
            self.has_opp[sl] = has_opp
            self.winline[sl] = winline
            self.survival[sl] = survival
            self.log_plies[sl] = log_plies
        else:
            first = self.capacity - self.ptr
            second = n - first
            self.states[self.ptr :] = states[:first]
            self.policy[self.ptr :] = policy[:first]
            self.wdl[self.ptr :] = wdl[:first]
            self.opp_policy[self.ptr :] = opp_policy[:first]
            self.has_opp[self.ptr :] = has_opp[:first]
            self.winline[self.ptr :] = winline[:first]
            self.survival[self.ptr :] = survival[:first]
            self.log_plies[self.ptr :] = log_plies[:first]

            self.states[:second] = states[first:]
            self.policy[:second] = policy[first:]
            self.wdl[:second] = wdl[first:]
            self.opp_policy[:second] = opp_policy[first:]
            self.has_opp[:second] = has_opp[first:]
            self.winline[:second] = winline[first:]
            self.survival[:second] = survival[first:]
            self.log_plies[:second] = log_plies[first:]

        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        nb = device.type == "cuda"
        return {
            "states": torch.from_numpy(self.states[idxs]).to(device, dtype=torch.float32, non_blocking=nb),
            "policy": torch.from_numpy(self.policy[idxs]).to(device, non_blocking=nb),
            "wdl": torch.from_numpy(self.wdl[idxs]).to(device, dtype=torch.long, non_blocking=nb),
            "opp_policy": torch.from_numpy(self.opp_policy[idxs]).to(device, non_blocking=nb),
            "has_opp": torch.from_numpy(self.has_opp[idxs]).to(device, non_blocking=nb),
            "winline": torch.from_numpy(self.winline[idxs]).to(device, dtype=torch.float32, non_blocking=nb),
            "survival": torch.from_numpy(self.survival[idxs]).to(device, dtype=torch.long, non_blocking=nb),
            "log_plies": torch.from_numpy(self.log_plies[idxs]).to(device, non_blocking=nb),
        }


def decode_sample_dict(raw: dict[str, Any]) -> tuple[np.ndarray, ...] | None:
    """Decode a byte-buffer sample dict returned by `PySelfPlayPool.drain_samples()`."""
    n = int(raw["count"])
    if n == 0:
        return None
    states = np.frombuffer(raw["states"], dtype=np.uint8).reshape(n, IN_PLANES, BOARD_SIZE, BOARD_SIZE)
    policy = np.frombuffer(raw["policy"], dtype=np.float32).reshape(n, CELL_COUNT)
    wdl = np.frombuffer(raw["wdl"], dtype=np.uint8).reshape(n)
    opp_policy = np.frombuffer(raw["opp_policy"], dtype=np.float32).reshape(n, CELL_COUNT)
    has_opp = np.frombuffer(raw["has_opp"], dtype=np.float32).reshape(n)
    winline = np.frombuffer(raw["winline"], dtype=np.uint8).reshape(n, CELL_COUNT)
    survival = np.frombuffer(raw["survival"], dtype=np.uint8).reshape(n, BOARD_SIZE, BOARD_SIZE)
    log_plies = np.frombuffer(raw["log_plies"], dtype=np.float32).reshape(n)
    return states, policy, wdl, opp_policy, has_opp, winline, survival, log_plies


class SelfPlayRunner:
    """Drives a batched Rust `PySelfPlayPool` with GPU inference using the EMA network."""

    def __init__(
        self,
        pool: Any,
        device: torch.device,
        use_amp: bool,
        amp_dtype: torch.dtype,
    ) -> None:
        self.pool = pool
        self.num_games = int(pool.num_games)
        self.device = device
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self.nb = device.type == "cuda"

    @torch.inference_mode()
    def step_once(self, eval_model: GoRowNet) -> int:
        feat_bytes = self.pool.collect_eval_batch()
        states_np = np.frombuffer(feat_bytes, dtype=np.uint8).reshape(
            self.num_games, IN_PLANES, BOARD_SIZE, BOARD_SIZE
        )
        # Copy into a writable tensor to avoid non-writable buffer warning
        states_t = torch.from_numpy(states_np.copy()).to(
            self.device, dtype=torch.float32, non_blocking=self.nb
        )
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            policy_logits, value_wdl_logits = eval_model(states_t)
            wdl_probs = F.softmax(value_wdl_logits.float(), dim=-1)

        logits_np = np.ascontiguousarray(policy_logits.float().cpu().numpy(), dtype=np.float32)
        wdl_np = np.ascontiguousarray(wdl_probs.cpu().numpy(), dtype=np.float32)
        return int(self.pool.apply_eval_batch(logits_np.tobytes(), wdl_np.tobytes()))

    def generate_into(
        self,
        eval_model: GoRowNet,
        buf: ReplayBuffer,
        target_new_samples: int,
    ) -> int:
        eval_model.eval()
        generated = 0
        while generated < target_new_samples:
            pending = self.step_once(eval_model)
            if pending > 0:
                raw = self.pool.drain_samples()
                decoded = decode_sample_dict(raw)
                if decoded is not None:
                    buf.push_batch(*decoded)
                    generated += int(raw["count"])
        return generated

    def stats(self) -> dict[str, Any]:
        return dict(self.pool.stats())


def compute_loss(
    outputs: dict[str, torch.Tensor],
    policy_target: torch.Tensor,
    wdl_target: torch.Tensor,
    opp_target: torch.Tensor,
    has_opp: torch.Tensor,
    winline_target: torch.Tensor,
    survival_target: torch.Tensor,
    log_plies_target: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Soft cross-entropy helper
    log_p = F.log_softmax(outputs["policy_logits"], dim=-1)
    loss_policy = -(policy_target * log_p).sum(dim=-1).mean()

    loss_wdl = F.cross_entropy(outputs["value_wdl_logits"], wdl_target)

    # Aux 1: opponent next-move policy (masked to non-terminal states)
    log_p_opp = F.log_softmax(outputs["aux_opp_logits"], dim=-1)
    per_sample_opp = -(opp_target * log_p_opp).sum(dim=-1)
    denom = has_opp.sum().clamp_min(1.0)
    loss_opp = (per_sample_opp * has_opp).sum() / denom

    # Aux 2: winning-line localization
    loss_winline = F.binary_cross_entropy_with_logits(
        outputs["aux_winline_logits"], winline_target
    )

    # Aux 3a: 10-ply stone survival (my=0, opp=1, empty-or-captured=2)
    loss_survival = F.cross_entropy(outputs["aux_survival_logits"], survival_target)

    # Aux 3b: log(1 + remaining plies)
    loss_plies = F.huber_loss(outputs["aux_log_plies"], log_plies_target, delta=1.0)

    total = (
        loss_policy
        + 1.5 * loss_wdl
        + 0.15 * loss_opp
        + 0.30 * loss_winline
        + 0.25 * loss_survival
        + 0.10 * loss_plies
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_pol": float(loss_policy.detach().item()),
        "loss_wdl": float(loss_wdl.detach().item()),
        "loss_opp": float(loss_opp.detach().item()),
        "loss_win": float(loss_winline.detach().item()),
        "loss_surv": float(loss_survival.detach().item()),
        "loss_plies": float(loss_plies.detach().item()),
    }
    return total, metrics


@torch.no_grad()
def update_ema(ema_model: GoRowNet, model: GoRowNet, beta: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(beta).add_(p.data, alpha=1.0 - beta)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup: int = 500) -> float:
    if step < warmup:
        return lr_max * (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: str,
    model: GoRowNet,
    ema_model: GoRowNet,
    optimizer: torch.optim.Optimizer,
    step: int,
    meta: dict[str, Any] | None = None,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload: dict[str, Any] = {
        "step": step,
        "model": model.state_dict(),
        "ema_model": ema_model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if meta:
        payload["meta"] = meta
    tmp_path = f"{path}.tmp"
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except OSError:
        # Fallback for filesystems without atomic rename (e.g., object-backed global volumes)
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        torch.save(payload, path)


def populate_synthetic_smoke_data(buf: ReplayBuffer, n: int = 64) -> None:
    """Used strictly for `--smoke-test` to verify forward/backward/augment/export."""
    states = np.random.randint(0, 2, size=(n, IN_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    raw_p = np.random.rand(n, CELL_COUNT).astype(np.float32)
    policy = raw_p / raw_p.sum(axis=1, keepdims=True)
    wdl = np.random.randint(0, 3, size=(n,), dtype=np.uint8)
    raw_op = np.random.rand(n, CELL_COUNT).astype(np.float32)
    opp_policy = raw_op / raw_op.sum(axis=1, keepdims=True)
    has_opp = np.ones((n,), dtype=np.float32)
    winline = np.zeros((n, CELL_COUNT), dtype=np.uint8)
    survival = np.random.randint(0, 3, size=(n, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    log_plies = np.log1p(np.random.uniform(1, 50, size=(n,)).astype(np.float32))
    buf.push_batch(states, policy, wdl, opp_policy, has_opp, winline, survival, log_plies)


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if world_size > 1:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cuda")
    else:
        if world_size > 1:
            dist.init_process_group(backend="gloo")
        device = torch.device("cpu")

    return rank, local_rank, world_size, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def parse_milestones(raw: str) -> set[int]:
    out: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if token:
            out.add(int(token))
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train GoRowNet with Gumbel AlphaZero + PCR")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick CPU/GPU smoke test")
    parser.add_argument("--steps", type=int, default=200_000, help="Target total optimizer steps")
    parser.add_argument("--batch-size", type=int, default=512, help="Global training batch size")
    parser.add_argument("--lr-max", type=float, default=1e-2)
    parser.add_argument("--lr-min", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-beta", type=float, default=0.998)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--buffer-capacity", type=int, default=2_000_000, help="Global replay buffer capacity")
    parser.add_argument("--min-buffer", type=int, default=4096, help="Per-rank warmup samples before SGD starts")
    parser.add_argument("--samples-per-step", type=int, default=64, help="Global fresh self-play samples per SGD step")
    parser.add_argument("--num-games", type=int, default=256, help="Concurrent self-play games per GPU rank")
    parser.add_argument("--fast-sims", type=int, default=16, help="PCR fast-search Gumbel simulations")
    parser.add_argument("--full-sims", type=int, default=80, help="PCR full-search Gumbel simulations")
    parser.add_argument("--full-search-prob", type=float, default=0.25, help="PCR probability of full search")
    parser.add_argument("--fast-actions", type=int, default=8, help="Max considered actions during fast search")
    parser.add_argument("--full-actions", type=int, default=16, help="Max considered actions during full search")
    parser.add_argument("--max-plies", type=int, default=220, help="Max plies per self-play game before draw")
    parser.add_argument(
        "--random-opening-prob",
        type=float,
        default=0.0,
        help="Probability of starting a self-play game with 1..random_opening_max_plies random moves",
    )
    parser.add_argument(
        "--random-opening-max-plies",
        type=int,
        default=0,
        help="Max random opening plies when opening randomization triggers (0 disables)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--checkpoint-every-minutes", type=float, default=30.0)
    parser.add_argument(
        "--milestone-steps",
        type=str,
        default="5000,10000,20000,50000,100000,150000,200000",
        help="Comma-separated step numbers to archive checkpoints for Maia-style difficulty tiers",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--resume", type=str, default=None, help="Path to .pt checkpoint to resume from")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        if is_main:
            print(f"[train] received signal {signum}; will checkpoint and exit cleanly after current step.")

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        np.random.seed(args.seed + rank * 1009)
        torch.manual_seed(args.seed + rank * 1009)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + rank * 1009)

        if is_main:
            print(
                f"[train] device={device} world_size={world_size} "
                f"smoke_test={args.smoke_test} steps={args.steps} batch_size={args.batch_size}"
            )

        raw_model = GoRowNet().to(device)
        ema_model = copy.deepcopy(raw_model).to(device)
        ema_model.eval()

        optimizer = torch.optim.SGD(
            raw_model.parameters(),
            lr=args.lr_max,
            momentum=0.9,
            weight_decay=args.weight_decay,
            nesterov=True,
        )

        start_step = 0
        if args.resume and os.path.exists(args.resume):
            ckpt = torch.load(args.resume, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt["model"])
            ema_model.load_state_dict(ckpt["ema_model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt["step"])
            if is_main:
                print(f"[train] resumed from {args.resume} at step={start_step}")

        train_model: torch.nn.Module = raw_model
        if world_size > 1:
            ddp_kwargs: dict[str, Any] = {"device_ids": [local_rank]} if device.type == "cuda" else {}
            train_model = DDP(raw_model, **ddp_kwargs)

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        runner: SelfPlayRunner | None = None
        if args.smoke_test:
            buf = ReplayBuffer(capacity=128)
            populate_synthetic_smoke_data(buf, n=64)
            target_steps = start_step + 3
            local_batch_size = 16
            local_samples_per_step = 0
            log_every = 1
        else:
            try:
                import gorow_py
            except ImportError as exc:
                raise RuntimeError(
                    "gorow_py Rust extension not installed yet. Build it with:\n"
                    "  cd engine/crates/py && maturin develop --release\n"
                    "Or run with --smoke-test to verify the PyTorch model & optimizer loop."
                ) from exc

            local_batch_size = max(1, args.batch_size // world_size)
            per_rank_capacity = max(args.min_buffer * 2, args.buffer_capacity // world_size)
            local_samples_per_step = max(1, args.samples_per_step // world_size)
            target_steps = args.steps
            log_every = max(1, args.log_every)

            buf = ReplayBuffer(capacity=per_rank_capacity)
            pool = gorow_py.PySelfPlayPool(
                num_games=args.num_games,
                fast_sims=args.fast_sims,
                full_sims=args.full_sims,
                full_search_prob=args.full_search_prob,
                fast_max_considered_actions=args.fast_actions,
                full_max_considered_actions=args.full_actions,
                max_plies=args.max_plies,
                random_opening_prob=args.random_opening_prob,
                random_opening_max_plies=args.random_opening_max_plies,
                seed=args.seed + rank * 100_003,
            )
            runner = SelfPlayRunner(pool=pool, device=device, use_amp=use_amp, amp_dtype=amp_dtype)

            warmup_target = max(args.min_buffer, local_batch_size)
            if is_main:
                print(
                    f"[selfplay] warming up replay buffer to {warmup_target} samples/rank "
                    f"(num_games={args.num_games}/rank, fast_sims={args.fast_sims}, "
                    f"full_sims={args.full_sims}, p_full={args.full_search_prob}, "
                    f"rand_open={args.random_opening_prob}x{args.random_opening_max_plies})..."
                )
            t_warm = time.time()
            runner.generate_into(ema_model, buf, target_new_samples=warmup_target)
            if world_size > 1:
                dist.barrier()
            if is_main:
                st = runner.stats()
                elapsed = max(1e-6, time.time() - t_warm)
                print(
                    f"[selfplay] warmup done in {elapsed:.1f}s | buf={buf.size} "
                    f"| games={st['games_completed']} | evals/s={st['total_evals'] / elapsed:.0f}"
                )

        if start_step >= target_steps:
            if is_main:
                print(f"[train] already at step {start_step} >= target {target_steps}; nothing to do.")
            return

        writer = None
        if is_main and not args.smoke_test and SummaryWriter is not None:
            writer = SummaryWriter(log_dir=os.path.join(args.checkpoint_dir, "tb"))

        milestones = parse_milestones(args.milestone_steps)
        ckpt_interval_sec = max(60.0, args.checkpoint_every_minutes * 60.0)
        last_ckpt_time = time.time()
        run_start_time = time.time()
        sample_credit = 0
        last_step_done = start_step

        for step in range(start_step, target_steps):
            if stop_requested:
                break

            if runner is not None:
                if sample_credit < local_samples_per_step:
                    added = runner.generate_into(
                        ema_model, buf, target_new_samples=local_samples_per_step - sample_credit
                    )
                    sample_credit += added
                sample_credit -= local_samples_per_step

            train_model.train()
            lr = cosine_lr(
                step,
                target_steps,
                lr_max=args.lr_max,
                lr_min=args.lr_min,
                warmup=min(args.warmup_steps, target_steps),
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            batch = buf.sample(local_batch_size, device)
            s_aug, p_aug, op_aug, w_aug, sv_aug = augment_batch(
                batch["states"],
                batch["policy"],
                batch["opp_policy"],
                batch["winline"],
                batch["survival"],
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = train_model(s_aug, return_aux=True)
                loss, metrics = compute_loss(
                    outputs,
                    p_aug,
                    batch["wdl"],
                    op_aug,
                    batch["has_opp"],
                    w_aug,
                    sv_aug,
                    batch["log_plies"],
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            update_ema(ema_model, raw_model, beta=args.ema_beta)

            next_step = step + 1
            last_step_done = next_step

            if is_main and (next_step % log_every == 0 or next_step == target_steps or step == start_step):
                elapsed = max(1e-6, time.time() - run_start_time)
                steps_per_s = (next_step - start_step) / elapsed
                extra = ""
                if runner is not None:
                    st = runner.stats()
                    evals_per_s = st["total_evals"] * world_size / elapsed
                    extra = (
                        f" | buf={buf.size * world_size:,} games={st['games_completed'] * world_size:,} "
                        f"P1/P2/D={st['p1_wins']}/{st['p2_wins']}/{st['draws']} "
                        f"plies={st['avg_game_plies']:.1f} evals/s={evals_per_s:.0f}"
                    )
                print(
                    f"[step {next_step}/{target_steps}] "
                    f"lr={lr:.5f} total={metrics['loss_total']:.4f} "
                    f"pol={metrics['loss_pol']:.4f} wdl={metrics['loss_wdl']:.4f} "
                    f"opp={metrics['loss_opp']:.4f} win={metrics['loss_win']:.4f} "
                    f"surv={metrics['loss_surv']:.4f} plies_l={metrics['loss_plies']:.4f} "
                    f"({steps_per_s:.2f} step/s){extra}",
                    flush=True,
                )
                if writer is not None:
                    writer.add_scalar("train/lr", lr, next_step)
                    for k, v in metrics.items():
                        writer.add_scalar(f"loss/{k}", v, next_step)
                    if runner is not None:
                        st = runner.stats()
                        writer.add_scalar("selfplay/games_rank0", st["games_completed"], next_step)
                        writer.add_scalar("selfplay/avg_game_plies", st["avg_game_plies"], next_step)
                        writer.add_scalar("selfplay/buffer_size_rank0", buf.size, next_step)

            if is_main:
                meta = runner.stats() if runner is not None else None
                if args.smoke_test and next_step == target_steps:
                    ckpt_path = os.path.join(args.checkpoint_dir, "smoke_test.pt")
                    save_checkpoint(ckpt_path, raw_model, ema_model, optimizer, next_step, meta)
                    print(f"[smoke-test] saved checkpoint to {ckpt_path}")
                elif not args.smoke_test:
                    now = time.time()
                    if next_step in milestones:
                        ms_path = os.path.join(args.checkpoint_dir, f"ckpt_step_{next_step}.pt")
                        save_checkpoint(ms_path, raw_model, ema_model, optimizer, next_step, meta)
                        save_checkpoint(
                            os.path.join(args.checkpoint_dir, "latest.pt"),
                            raw_model,
                            ema_model,
                            optimizer,
                            next_step,
                            meta,
                        )
                        print(f"[ckpt] saved milestone {ms_path}", flush=True)
                        last_ckpt_time = now
                    elif now - last_ckpt_time >= ckpt_interval_sec:
                        ckpt_path = os.path.join(args.checkpoint_dir, f"ckpt_step_{next_step}.pt")
                        save_checkpoint(ckpt_path, raw_model, ema_model, optimizer, next_step, meta)
                        save_checkpoint(
                            os.path.join(args.checkpoint_dir, "latest.pt"),
                            raw_model,
                            ema_model,
                            optimizer,
                            next_step,
                            meta,
                        )
                        print(f"[ckpt] saved periodic {ckpt_path}", flush=True)
                        last_ckpt_time = now

        # Final / interrupt checkpoint
        if is_main and not args.smoke_test and last_step_done > start_step:
            meta = runner.stats() if runner is not None else None
            tag = "interrupt" if stop_requested else "final"
            final_path = os.path.join(args.checkpoint_dir, f"ckpt_{tag}_step_{last_step_done}.pt")
            latest_path = os.path.join(args.checkpoint_dir, "latest.pt")
            save_checkpoint(final_path, raw_model, ema_model, optimizer, last_step_done, meta)
            save_checkpoint(latest_path, raw_model, ema_model, optimizer, last_step_done, meta)
            print(f"[ckpt] saved {tag} checkpoint to {final_path} (and {latest_path})", flush=True)

        if writer is not None:
            writer.close()
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
