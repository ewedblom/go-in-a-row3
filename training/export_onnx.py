"""Export GoRowNet EMA weights to stripped inference-only ONNX (FP32, FP16, or static QDQ INT8)."""

from __future__ import annotations

import argparse
import os

import torch

from model import BOARD_SIZE, IN_PLANES, GoRowNet, GoRowNetExportWrapper, count_inference_params


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GoRowNet checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--out", type=str, default="exports/gorownet_fp32.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--use-ema", action="store_true", default=True)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = GoRowNet()
    key = "ema_model" if args.use_ema and "ema_model" in ckpt else "model"
    model.load_state_dict(ckpt[key])
    model.eval()

    wrapper = GoRowNetExportWrapper(model).eval()
    dummy = torch.zeros(1, IN_PLANES, BOARD_SIZE, BOARD_SIZE, dtype=torch.float32)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["board_planes"],
        output_names=["policy_logits", "value_wdl_logits"],
        dynamic_axes={
            "board_planes": {0: "batch"},
            "policy_logits": {0: "batch"},
            "value_wdl_logits": {0: "batch"},
        },
    )
    try:
        torch.onnx.export(wrapper, dummy, args.out, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, args.out, **export_kwargs)
    size_kb = os.path.getsize(args.out) / 1024.0
    print(
        f"[export] Wrote {args.out} ({size_kb:.1f} KB, "
        f"{count_inference_params(model):,} inference params, aux heads stripped)"
    )


if __name__ == "__main__":
    main()
