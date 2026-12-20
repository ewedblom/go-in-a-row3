"""Exact D4 dihedral symmetry transforms (order 8) for 13x13 Go-in-Row tensors."""

from __future__ import annotations

import torch

BOARD_SIZE = 13


def apply_d4(x: torch.Tensor, sym_id: int) -> torch.Tensor:
    """Apply symmetry `sym_id` in [0..7] to spatial dims (-2, -1) of `x`."""
    k = sym_id & 3
    flip = (sym_id & 4) != 0
    if flip:
        x = torch.flip(x, dims=(-1,))
    if k:
        x = torch.rot90(x, k=k, dims=(-2, -1))
    return x


def invert_d4(x: torch.Tensor, sym_id: int) -> torch.Tensor:
    """Invert symmetry `sym_id` in [0..7] on spatial dims (-2, -1) of `x`."""
    k = sym_id & 3
    flip = (sym_id & 4) != 0
    if k:
        x = torch.rot90(x, k=(4 - k) & 3, dims=(-2, -1))
    if flip:
        x = torch.flip(x, dims=(-1,))
    return x


def augment_batch(
    states: torch.Tensor,
    policy: torch.Tensor,
    opp_policy: torch.Tensor | None = None,
    winline: torch.Tensor | None = None,
    survival: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Randomly apply one D4 symmetry per sample in a batch."""
    b = states.shape[0]
    sym_ids = torch.randint(0, 8, (b,), device=states.device)

    s_out = states.clone()
    p_2d = policy.view(b, BOARD_SIZE, BOARD_SIZE).clone()
    op_2d = opp_policy.view(b, BOARD_SIZE, BOARD_SIZE).clone() if opp_policy is not None else None
    w_2d = winline.view(b, BOARD_SIZE, BOARD_SIZE).clone() if winline is not None else None
    sv_out = survival.clone() if survival is not None else None

    for sid in range(1, 8):
        mask = sym_ids == sid
        if not mask.any():
            continue
        s_out[mask] = apply_d4(s_out[mask], sid)
        p_2d[mask] = apply_d4(p_2d[mask], sid)
        if op_2d is not None:
            op_2d[mask] = apply_d4(op_2d[mask], sid)
        if w_2d is not None:
            w_2d[mask] = apply_d4(w_2d[mask], sid)
        if sv_out is not None:
            sv_out[mask] = apply_d4(sv_out[mask], sid)

    return (
        s_out,
        p_2d.view(b, -1),
        op_2d.view(b, -1) if op_2d is not None else None,
        w_2d.view(b, -1) if w_2d is not None else None,
        sv_out,
    )
