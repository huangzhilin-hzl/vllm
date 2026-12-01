# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Blackwell (SM100/SM103) fused separate-input QKV projection (`M <= 128`)."""

import torch

import vllm.envs as envs
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import is_flashinfer_autotuning
from vllm.utils.platform_utils import num_compute_units

from . import use_sm100_kernels

_LOW_M_MAX_TOKENS = 32
# Above 128 tokens, separate-input QKV becomes compute-bound and cuBLAS wins.
QKV_MAX_TOKENS = 128


def _segment_tiles(k_start: int, v_start: int, n: int, bn: int) -> tuple[int, int, int]:
    return (
        triton.cdiv(k_start, bn),
        triton.cdiv(v_start - k_start, bn),
        triton.cdiv(n - v_start, bn),
    )


@triton.jit(do_not_specialize=["M", "N", "S1", "S2", "TILES_Q", "TILES_K"])
def _qkv_tma_w_kernel(
    XQ,
    XK,
    XV,
    WDesc,
    Y,
    M,
    N,
    K: tl.constexpr,
    S1,
    S2,
    SXQ,
    SXK,
    SXV,
    TILES_Q,
    TILES_K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Low-M (`1 <= M <= 32`) separate-input QKV with TMA weight loads."""
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if pid_n < TILES_Q:
        local_n, seg_off, seg_n, x_ptr, sx = pid_n * BN, 0, S1, XQ, SXQ
    elif pid_n < TILES_Q + TILES_K:
        local_n, seg_off, seg_n, x_ptr, sx = (
            (pid_n - TILES_Q) * BN,
            S1,
            S2 - S1,
            XK,
            SXK,
        )
    else:
        local_n, seg_off, seg_n, x_ptr, sx = (
            (pid_n - TILES_Q - TILES_K) * BN,
            S2,
            N - S2,
            XV,
            SXV,
        )

    m0 = pid_m * BM
    w_n0 = seg_off + local_n
    rows = m0 + tl.arange(0, BM)
    cols = local_n + tl.arange(0, BN)
    r_mask = rows[:, None] < M
    c_mask = cols[None, :] < seg_n
    acc = tl.zeros((BM, BN), tl.float32)

    for k0 in range(0, K, BK):
        ks = k0 + tl.arange(0, BK)
        w = WDesc.load([w_n0, k0])
        x = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * sx + ks[None, :],
            r_mask & (ks[None, :] < K),
            other=0.0,
        )
        acc = tl.dot(x, w.T, acc)

    tl.store(
        Y + rows[:, None].to(tl.int64) * N + (seg_off + cols)[None, :],
        acc.to(Y.dtype.element_ty),
        r_mask & c_mask,
    )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["M", "N", "S1", "S2", "TILES_Q", "TILES_K"])
def _qkv_tma_kernel(
    XQDesc,
    XKDesc,
    XVDesc,
    WDesc,
    Y,
    M,
    N,
    K: tl.constexpr,
    S1,
    S2,
    TILES_Q,
    TILES_K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """Mid-M (`33 <= M <= 128`) separate-input QKV with 4 TMA descriptors."""
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    m0 = pid_m * BM
    acc = tl.zeros((BM, BN), tl.float32)
    tiles_k_dim: tl.constexpr = (K + BK - 1) // BK
    # Triton requires each TMA descriptor to be loaded in its own static branch
    # rather than selected into a single variable across dynamic control flow.
    if pid_n < TILES_Q:
        local_n, seg_off, seg_n = pid_n * BN, 0, S1
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XQDesc.load([m0, k0]), WDesc.load([local_n, k0]).T, acc)
    elif pid_n < TILES_Q + TILES_K:
        local_n, seg_off, seg_n = (pid_n - TILES_Q) * BN, S1, S2 - S1
        w_n0 = S1 + local_n
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XKDesc.load([m0, k0]), WDesc.load([w_n0, k0]).T, acc)
    else:
        local_n, seg_off, seg_n = (pid_n - TILES_Q - TILES_K) * BN, S2, N - S2
        w_n0 = S2 + local_n
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XVDesc.load([m0, k0]), WDesc.load([w_n0, k0]).T, acc)

    rows = m0 + tl.arange(0, BM)[:, None]
    cols = local_n + tl.arange(0, BN)[None, :]
    tl.store(
        Y + rows.to(tl.int64) * N + (seg_off + cols),
        acc.to(Y.dtype.element_ty),
        (rows < M) & (cols < seg_n),
    )
    tl.extra.cuda.gdc_launch_dependents()


def use_qkv_linear(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    weight: torch.Tensor,
    k_start: int,
    v_start: int,
) -> bool:
    """Whether Blackwell fused separate-input QKV serves these operands."""
    if envs.VLLM_BATCH_INVARIANT or is_flashinfer_autotuning():
        return False
    if not (
        x_q.is_cuda
        and x_q.ndim == 2
        and weight.ndim == 2
        and x_q.shape == x_k.shape == x_v.shape
        and weight.shape[1] == x_q.shape[1]
        and x_q.device == x_k.device == x_v.device == weight.device
        and x_q.dtype == x_k.dtype == x_v.dtype == weight.dtype == torch.bfloat16
    ):
        return False
    device_id = x_q.get_device()
    if not use_sm100_kernels(device_id):
        return False
    m, k = x_q.shape
    n = weight.shape[0]
    if not (0 < m <= QKV_MAX_TOKENS and k >= 16 and k % 8 == 0):
        return False
    if not (0 < k_start < v_start < n):
        return False
    # For tiny batches on narrow TP shards, FlashInfer's CuTe-DSL GEMV splits
    # K across SMs and stays faster than a split-free fused launch.
    if m <= 2:
        n_tiles_64 = sum(_segment_tiles(k_start, v_start, n, 64))
        num_sms = num_compute_units(device_id)
        if (m == 1 and n_tiles_64 < num_sms // 2) or (
            m == 2 and n_tiles_64 < num_sms // 4
        ):
            return False
    # TMA requires 16-byte aligned base addresses and inner-dimension strides.
    return all(
        t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0
        for t in (x_q, x_k, x_v, weight)
    )


def qkv_linear(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    weight: torch.Tensor,
    k_start: int,
    v_start: int,
) -> torch.Tensor:
    """Fused Blackwell separate-input QKV projection for `1 <= M <= 128`.

    Computes three consecutive column segments of `[M, N]` in one launch:
    `[0, k_start)` from `x_q`, `[k_start, v_start)` from `x_k`, and
    `[v_start, N)` from `x_v`, each `[M, K]` in bf16 with fp32 accumulation.
    """
    from triton.tools.tensor_descriptor import TensorDescriptor

    m, k = x_q.shape
    n = weight.shape[0]
    assert 0 < m <= QKV_MAX_TOKENS and 0 < k_start < v_start < n
    out = torch.empty((m, n), dtype=x_q.dtype, device=x_q.device)
    num_sms = num_compute_units(x_q.get_device())
    n_tiles_64 = sum(_segment_tiles(k_start, v_start, n, 64))

    if m <= _LOW_M_MAX_TOKENS:
        bm = 16 if m <= 16 else 32
        # Size BN to fill ~1 SM wave without split-K (tuned on SM103): use
        # BK=128 on multi-wave shapes to preserve occupancy, and BK=256 on
        # single-wave/narrow shapes to halve K-loop iterations.
        if n_tiles_64 > num_sms:
            bn, target_bk, max_stages = 64, 128, 5
        elif n_tiles_64 >= num_sms // 2:
            bn, target_bk, max_stages = 64, 256, 4
        elif n_tiles_64 >= num_sms // 4:
            bn, target_bk, max_stages = 32, 256, 4
        else:
            bn, target_bk, max_stages = 16, 256, 4
        bk = (
            target_bk
            if k >= target_bk
            else (128 if k >= 128 else max(16, triton.next_power_of_2(k)))
        )
        tq, tk, tv = _segment_tiles(k_start, v_start, n, bn)
        num_stages = min(max_stages, max(2, triton.cdiv(k, bk)))
        _qkv_tma_w_kernel[(tq + tk + tv, triton.cdiv(m, bm))](
            x_q,
            x_k,
            x_v,
            TensorDescriptor.from_tensor(weight, [bn, bk]),
            out,
            m,
            n,
            k,
            k_start,
            v_start,
            x_q.stride(0),
            x_k.stride(0),
            x_v.stride(0),
            tq,
            tk,
            BM=bm,
            BN=bn,
            BK=bk,
            num_warps=4,
            num_stages=num_stages,
            launch_pdl=True,
        )
        return out

    bm = 64 if m <= 64 else 128
    bn = 128 if n_tiles_64 > num_sms else 64
    bk = 128 if k >= 128 else max(16, triton.next_power_of_2(k))
    tq, tk, tv = _segment_tiles(k_start, v_start, n, bn)
    num_warps = 8 if bn == 128 else 4
    max_stages = (4 if bm == 64 else 3) if bn == 128 else (5 if bm == 64 else 4)
    num_stages = min(max_stages, max(2, triton.cdiv(k, bk)))
    _qkv_tma_kernel[(tq + tk + tv, triton.cdiv(m, bm))](
        TensorDescriptor.from_tensor(x_q, [bm, bk]),
        TensorDescriptor.from_tensor(x_k, [bm, bk]),
        TensorDescriptor.from_tensor(x_v, [bm, bk]),
        TensorDescriptor.from_tensor(weight, [bn, bk]),
        out,
        m,
        n,
        k,
        k_start,
        v_start,
        tq,
        tk,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=num_warps,
        num_stages=num_stages,
        launch_pdl=True,
    )
    return out
