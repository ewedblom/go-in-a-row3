# go-in-a-row3 — Go-in-Row AI Training Workspace

Training and verification repository for **GoRowNet (`b6c128-nbt64-GP`)**, migrated from [`hjulaxel/go-in-row`](https://github.com/hjulaxel/go-in-row) with exact rules parity, $D_4$ dihedral symmetry augmentation, KataGo auxiliary supervision, and Gumbel AlphaZero + Playout Cap Randomization.

## Decisions Locked In
- **Rules Engine (v2):** Matches `@gir/shared` (`shared/src/engine.ts` on upcoming branch `claude/eager-ramanujan-5uzka1`):
  1. **Simple Ko:** forbidden even if playing there makes five; `ko_idx` is set iff a **single stone** (group size 1) captures **exactly 1 stone** and is left with **exactly 1 liberty** (the captured point).
  2. Opponent groups with 0 liberties are captured.
  3. **Suicide-Win:** 5+ in a row wins (checked *before* suicide).
  4. Otherwise, suicide is illegal.
  5. No legal moves for the side to move → draw.
  - Note: `reference/GoInRowEngine.js` is the **v1** engine (kept temporarily with the suicide-win draw fix applied). Re-run `tests/parity.test.js` against `@gir/shared` (`play`, `isLegal`, `legalMoves`, `winningPoints`) once `claude/eager-ramanujan-5uzka1` is pushed.
- **Integration Contract (`BotBrain`):**
  - Implement `chooseMove(req: MoveRequest, signal: AbortSignal): Promise<number | null>` in `server/src/bots/brain.ts` (returns board index `y * 13 + x`, `0` = top-left, or `null` to resign).
  - Register via `registerBrain()` and point a house bot (labeled with a `BOT` tag) at its id.
- **Cloud GPU Provider:** Vast.ai (verified datacenter, RTX 4090 @ `~$0.40/hr`), RunPod-compatible via `training/run_cloud.sh`.
- **Production Deployment:** Server-side bot inference on Railway (`worker_threads` + `gorow_engine.wasm` + `onnxruntime-node`) so **spectators** can watch live bot games via Socket.IO.

## Directory Layout
```
go-in-a-row3/
├── reference/
│   ├── GoInRowEngine.js    # Authoritative 13x13 rules (with suicide-win draw fix)
│   ├── GameEngine.js       # Abstract base class
│   ├── BOT_PLAN.md         # Original upstream bot notes
│   └── UPSTREAM_README.md  # Original upstream README
├── engine/                 # Rust workspace (gorow-engine)
│   ├── Cargo.toml
│   └── crates/
│       ├── core/           # FastBoard, 22-plane extractor, Capture-VCF, Gumbel MCTS
│       ├── py/             # PyO3 module (gorow_py) for fast GPU self-play
│       └── cli/            # JSON line-protocol binary for parity fuzzing & arena
├── training/
│   ├── model.py            # GoRowNet (b6c128-nbt64-GP + 3 aux heads)
│   ├── symmetry.py         # Exact D4 dihedral augmentation (8x data)
│   ├── train_gumbel.py     # Gumbel-AZ + PCR training loop + EMA + checkpoints
│   ├── export_onnx.py      # Strips aux heads and exports inference ONNX
│   ├── run_cloud.sh        # 1-command Vast.ai / RunPod runner
│   └── requirements.txt
└── tests/
    └── parity.test.js      # Automated Rust <-> JS rules parity fuzz suite
```

## Quickstart

### 1. Local PyTorch Smoke Test (\$0, no Rust/CUDA required)
```bash
cd training
python model.py
python train_gumbel.py --smoke-test --checkpoint-dir checkpoints
python export_onnx.py --checkpoint checkpoints/smoke_test.pt --out exports/gorownet_smoke.onnx
```

### 2. Build Rust Engine & Run Rules Parity Fuzz Gate (Gate 1)
```bash
cd engine
cargo build --release --bin gorow-cli
cd ..
node tests/parity.test.js
```

### 3. Build PyO3 Extension for GPU Training
```bash
cd engine/crates/py
maturin develop --release
```

### 4. Launch Cloud Training (\$20 Budget)
```bash
bash training/run_cloud.sh pilot   # Stage 1: ~3.5h on 1x RTX 4090 ($1.50)
bash training/run_cloud.sh main    # Stage 2: ~9-10h on 4x RTX 4090 ($15.00)
```
