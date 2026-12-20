"""GoRowNet (b6c128-nbt64-GP) with KataGo Nested-Bottleneck blocks, Global Pooling,
and 3 training-only auxiliary heads (stripped cleanly at ONNX export).

Input:  [B, 22, 13, 13] float tensor (side-to-move POV, D4-equivariant planes).
Inference outputs:
  - policy_logits: [B, 169] (raw logits; mask illegal moves to -inf before softmax)
  - value_wdl_logits: [B, 3] (Win, Draw, Loss logits for current player)
Training-only auxiliary outputs (return_aux=True):
  - aux_opp_policy_logits: [B, 169]
  - aux_winline_logits: [B, 169]
  - aux_survival_logits: [B, 3, 13, 13] (10-ply state: my / opp / empty-or-captured)
  - aux_log_plies: [B] (log(1 + remaining_plies))
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BOARD_SIZE = 13
CELL_COUNT = BOARD_SIZE * BOARD_SIZE
IN_PLANES = 22


class GlobalPoolBias(nn.Module):
    """KataGo-style spatial global pooling [mean, max] projected into an additive channel bias."""

    def __init__(self, c_pool: int, c_out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(c_pool * 2, c_out, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, c_pool, H, W]
        mean = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        pooled = torch.cat([mean, mx], dim=1)
        bias = self.proj(pooled)
        return bias.unsqueeze(-1).unsqueeze(-1)


class NestedBottleneckBlock(nn.Module):
    """KataGo Nested-Bottleneck residual block:
    1x1 (c_trunk -> c_mid) -> 3x3 (c_mid -> c_mid) -> 3x3 (c_mid -> c_mid) -> 1x1 (c_mid -> c_trunk).
    Optionally injects KataGo global pooling bias before the expansion conv.
    """

    def __init__(self, c_trunk: int = 128, c_mid: int = 64, use_global_pool: bool = False) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(c_trunk)
        self.down = nn.Conv2d(c_trunk, c_mid, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_mid)
        self.conv1 = nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_mid)
        self.conv2 = nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c_mid)
        self.gp = GlobalPoolBias(c_mid, c_mid) if use_global_pool else None
        self.up = nn.Conv2d(c_mid, c_trunk, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.bn0(x))
        out = F.silu(self.bn1(self.down(out)))
        out = F.silu(self.bn2(self.conv1(out)))
        out = F.silu(self.bn3(self.conv2(out)))
        if self.gp is not None:
            out = out + self.gp(out)
        out = self.up(out)
        return x + out


class GoRowNet(nn.Module):
    def __init__(
        self,
        in_planes: int = IN_PLANES,
        num_blocks: int = 6,
        c_trunk: int = 128,
        c_mid: int = 64,
        gp_blocks: tuple[int, ...] = (1, 3, 5),  # 0-indexed blocks 2, 4, 6
    ) -> None:
        super().__init__()
        self.in_planes = in_planes
        self.num_blocks = num_blocks
        self.c_trunk = c_trunk
        self.c_mid = c_mid

        # Directional 5x5 stem captures full 5-in-a-row span in Layer 1
        self.stem_conv = nn.Conv2d(in_planes, c_trunk, kernel_size=5, padding=2, bias=False)
        self.stem_bn = nn.BatchNorm2d(c_trunk)

        self.blocks = nn.ModuleList(
            [
                NestedBottleneckBlock(c_trunk=c_trunk, c_mid=c_mid, use_global_pool=(i in gp_blocks))
                for i in range(num_blocks)
            ]
        )
        self.trunk_bn = nn.BatchNorm2d(c_trunk)

        # Inference Policy Head (global-pool gated)
        self.policy_conv1 = nn.Conv2d(c_trunk, 32, kernel_size=1, bias=False)
        self.policy_bn1 = nn.BatchNorm2d(32)
        self.policy_gp = GlobalPoolBias(32, 32)
        self.policy_conv2 = nn.Conv2d(32, 1, kernel_size=1, bias=True)

        # Inference 3-Way WDL Value Head
        self.value_fc1 = nn.Linear(c_trunk * 3, 128)
        self.value_fc2 = nn.Linear(128, 3)

        # Training-Only Auxiliary Heads (stripped at ONNX export)
        self.aux_opp_policy = nn.Conv2d(c_trunk, 1, kernel_size=1, bias=True)
        self.aux_winline = nn.Conv2d(c_trunk, 1, kernel_size=1, bias=True)
        self.aux_survival = nn.Conv2d(c_trunk, 3, kernel_size=1, bias=True)
        self.aux_log_plies = nn.Linear(c_trunk * 2, 1)

    def forward_trunk(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem_bn(self.stem_conv(x)))
        for block in self.blocks:
            h = block(h)
        return F.silu(self.trunk_bn(h))

    def forward_inference(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_trunk(x)

        # Policy head
        p = F.silu(self.policy_bn1(self.policy_conv1(h)))
        p = p + self.policy_gp(p)
        policy_logits = self.policy_conv2(p).flatten(1)  # [B, 169]

        # Value WDL head: [mean, max, std] pool
        v_mean = h.mean(dim=(2, 3))
        v_max = h.amax(dim=(2, 3))
        v_std = h.std(dim=(2, 3), unbiased=False)
        v = torch.cat([v_mean, v_max, v_std], dim=1)
        v = F.silu(self.value_fc1(v))
        value_wdl_logits = self.value_fc2(v)  # [B, 3]

        return policy_logits, value_wdl_logits

    def forward(
        self, x: torch.Tensor, return_aux: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]:
        if not return_aux:
            return self.forward_inference(x)

        h = self.forward_trunk(x)

        p = F.silu(self.policy_bn1(self.policy_conv1(h)))
        p = p + self.policy_gp(p)
        policy_logits = self.policy_conv2(p).flatten(1)

        v_mean = h.mean(dim=(2, 3))
        v_max = h.amax(dim=(2, 3))
        v_std = h.std(dim=(2, 3), unbiased=False)
        v = torch.cat([v_mean, v_max, v_std], dim=1)
        v = F.silu(self.value_fc1(v))
        value_wdl_logits = self.value_fc2(v)

        aux_opp_logits = self.aux_opp_policy(h).flatten(1)
        aux_winline_logits = self.aux_winline(h).flatten(1)
        aux_survival_logits = self.aux_survival(h)  # [B, 3, 13, 13]
        aux_plies = self.aux_log_plies(torch.cat([v_mean, v_max], dim=1)).squeeze(-1)

        return {
            "policy_logits": policy_logits,
            "value_wdl_logits": value_wdl_logits,
            "aux_opp_logits": aux_opp_logits,
            "aux_winline_logits": aux_winline_logits,
            "aux_survival_logits": aux_survival_logits,
            "aux_log_plies": aux_plies,
        }


class GoRowNetExportWrapper(nn.Module):
    """Thin inference-only wrapper (zero aux heads) for clean ONNX export."""

    def __init__(self, model: GoRowNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.forward_inference(x)


def count_inference_params(model: GoRowNet) -> int:
    aux_prefixes = ("aux_opp_policy", "aux_winline", "aux_survival", "aux_log_plies")
    return sum(
        p.numel()
        for name, p in model.named_parameters()
        if not name.startswith(aux_prefixes)
    )


if __name__ == "__main__":
    net = GoRowNet()
    x = torch.randn(4, IN_PLANES, BOARD_SIZE, BOARD_SIZE)
    out = net(x, return_aux=True)
    inf_params = count_inference_params(net)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"Inference params: {inf_params:,} | Total (w/ aux): {total_params:,}")
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape)}")
