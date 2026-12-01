# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""bf16 linears: small batches on FlashInfer's CuTe DSL low-M kernels, and the
reference `linear` with fp32 accumulation in ordered 1024-wide K groups."""

import functools

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import is_flashinfer_autotuning
from vllm.utils.mem_utils import get_max_shared_memory_bytes
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import current_stream

from . import use_sm100_kernels
from .ll_gemm_sm120 import sm12x_bf16_ll_gemm, use_sm12x_bf16_ll_gemm

# Up to this many rows, FlashInfer's CuTe DSL low-M kernels run near HBM
# bandwidth (cuBLAS is up to 2x slower); larger batches use cuBLAS.
LOW_M_MAX_TOKENS = 32
# Above 128 tokens, separate-input QKV becomes compute-bound and cuBLAS wins.
QKV_MAX_TOKENS = 128
_QKV_MAX_SPLIT_TILES = 4096


def linear(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """bf16 `x @ weight.T` with fp32 accumulation (into `out` if given,
    batches over LOW_M_MAX_TOKENS only)."""
    if out is not None:
        assert x.shape[0] > LOW_M_MAX_TOKENS
        return torch.mm(x, weight.t(), out=out)
    if use_sm12x_bf16_ll_gemm(x, weight):
        return sm12x_bf16_ll_gemm(x, weight)
    # Autotuning would profile the CuTe DSL kernels past their 32-row limit.
    if (
        x.shape[0] > LOW_M_MAX_TOKENS
        or is_flashinfer_autotuning()
        or not use_sm100_kernels()
    ):
        return torch.nn.functional.linear(x, weight)
    from flashinfer import mm_bf16

    return mm_bf16(x, weight.t(), pdl=True, backend="cute-dsl")


@triton.jit
def _k_group_tile(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    pid_n,
    pid_m,
    pid_k,
):
    # Row tiles of at most 64 keep tl.dot on the same mma.sync instruction
    # sequence as the reference's 16x32x32 tiling. With SPLIT, each program computes one
    # K group's partial; otherwise it sums the groups in order.
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    ks = tl.arange(0, 128)
    first = pid_k if SPLIT else 0
    NUM_GROUPS: tl.constexpr = 1 if SPLIT else (K + 1023) // 1024
    total = tl.zeros((BM, BN), tl.float32)
    for g in tl.static_range(NUM_GROUPS):
        group = first + g
        partial = tl.zeros((BM, BN), tl.float32)
        for tile in range(tl.minimum(8, tl.cdiv(K - group * 1024, 128))):
            k = group * 1024 + tile * 128 + ks
            x = tl.load(
                X + rows[:, None] * K + k[None, :],
                (rows[:, None] < M) & (k[None, :] < K),
                other=0,
            )
            w = tl.load(
                W + cols[None, :] * K + k[:, None],
                (cols[None, :] < N) & (k[:, None] < K),
                other=0,
            )
            partial = tl.dot(x, w, partial)
        if g > 0:
            # Keep a short tail's dot separate from the preceding 1024-wide
            # groups; folding total into its MMA changes the rounding order.
            partial = tl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=f,f",
                [partial],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        total = partial if g == 0 else total + partial
    tl.store(
        Y + (first * M + rows[:, None]) * N + cols[None, :],
        total.to(Y.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _prefetch_k_group_tile(
    W, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, pid_n, pid_k
):
    # Pulls one K group's weight tile into L2, one 128-byte line per element.
    cols = pid_n * BN + tl.arange(0, BN)
    k = pid_k * 1024 + tl.arange(0, 16) * 64
    mask = (cols[:, None] < N) & (k[None, :] < K)
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; "
        "@p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
        "=r,l,r",
        [W + cols[:, None] * K + k[None, :], mask.to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _k_group_kernel(
    X,
    W,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SPLIT: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if SPLIT and tl.program_id(1) == 0:
        _prefetch_k_group_tile(W, N, K, BN, tl.program_id(0), tl.program_id(2))
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    _k_group_tile(
        X,
        W,
        Y,
        M,
        N,
        K,
        BM,
        BN,
        SPLIT,
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )


@triton.jit
def _k_group_sum_kernel(
    Partials, Y, MN, GROUPS: tl.constexpr, BLOCK: tl.constexpr, launch_pdl: tl.constexpr
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    total = tl.load(Partials + offs, mask)
    for group in range(1, GROUPS):
        total = total + tl.load(Partials + group * MN + offs, mask)
    tl.store(Y + offs, total, mask)


@triton.jit
def _k_group_tma_kernel(
    XDesc,
    WDesc,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    LAUNCH_DEPENDENTS: tl.constexpr,
):
    # One output tile over all of K: each group's partial accumulates on the
    # tensor cores and is added to the running sum in order.
    TILES: tl.constexpr = (K + BK - 1) // BK
    GROUP_TILES: tl.constexpr = 1024 // BK
    rows = tl.program_id(1) * BM
    cols = tl.program_id(0) * BN
    tl.extra.cuda.gdc_wait()
    if LAUNCH_DEPENDENTS:
        tl.extra.cuda.gdc_launch_dependents()
    total = tl.zeros((BM, BN), tl.float32)
    partial = tl.zeros((BM, BN), tl.float32)
    for tile in tl.range(TILES, warp_specialize=True):
        x = XDesc.load([rows, tile * BK])
        w = WDesc.load([cols, tile * BK])
        partial = tl.dot(x, w.T, partial)
        if tile % GROUP_TILES == GROUP_TILES - 1 or tile == TILES - 1:
            total = total + partial
            partial = tl.zeros((BM, BN), tl.float32)
    r = rows + tl.arange(0, BM)[:, None]
    c = cols + tl.arange(0, BN)[None, :]
    tl.store(Y + r * N + c, total.to(Y.dtype.element_ty), (r < M) & (c < N))


# From this many rows, 128-row TMA tiles over all of K fill the GPU.
TMA_MIN_TOKENS = 2048


def k_group_partials(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    launch_dependents: bool = False,
) -> torch.Tensor:
    """fp32 partials [G, T, N] of `x @ weight.T` whose in-order sum over G is
    the reference `linear`. G is 1 (already summed, in `out_dtype`) when
    there are enough rows to fill the GPU without splitting K. With
    `launch_dependents`, the next kernel may start (and must wait) while
    the TMA kernel runs."""
    assert x.is_contiguous() and weight.is_contiguous()
    tokens, hidden = x.shape
    n = weight.shape[0]
    # SM86/89 and SM12x allow ~99 KiB of shared memory per block; SM80 and
    # SM90+ allow 163-227 KiB.
    small_smem = get_max_shared_memory_bytes() < 128 * 1024
    if tokens >= TMA_MIN_TOKENS and current_platform.has_device_capability(90):
        from triton.tools.tensor_descriptor import TensorDescriptor

        out = torch.empty((1, tokens, n), dtype=out_dtype, device=x.device)
        # With ~99 KiB, two 48 KiB stages fit.
        block_n = 64 if tokens < 4096 or small_smem else 128
        _k_group_tma_kernel[(triton.cdiv(n, block_n), triton.cdiv(tokens, 128))](
            TensorDescriptor.from_tensor(x, [128, 128]),
            TensorDescriptor.from_tensor(weight, [block_n, 128]),
            out,
            tokens,
            n,
            hidden,
            128,
            block_n,
            128,
            launch_dependents,
            num_warps=4 if block_n == 64 else 8,
            num_stages=2 if small_smem else 4 if block_n == 64 else 3,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
        return out
    block_m = 16 if tokens <= 128 else 64
    block_n = 32 if tokens <= 16 else 64 if tokens <= 256 else 128
    groups = triton.cdiv(hidden, 1024)
    split = groups > 1 and tokens < 4096
    num_warps = 4 if block_n <= 64 else 8
    num_stages = 4 if not split else 3 if block_n <= 64 else 2
    if small_smem:
        num_stages = min(num_stages, 2)
    out = torch.empty(
        (groups if split else 1, tokens, n),
        dtype=torch.float32 if split else out_dtype,
        device=x.device,
    )
    grid = (
        triton.cdiv(n, block_n),
        triton.cdiv(tokens, block_m),
        groups if split else 1,
    )
    _k_group_kernel[grid](
        x,
        weight,
        out,
        tokens,
        n,
        hidden,
        block_m,
        block_n,
        split,
        num_warps=num_warps,
        num_stages=num_stages,
        enable_fp_fusion=False,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


def linear_k_groups(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """`x @ weight.T` for bf16 `x` [T, K] and `weight` [N, K].

    Each 1024-wide K group is accumulated in fp32 and the partials are summed in
    order, as in the reference `linear`.
    """
    partials = k_group_partials(x, weight, out_dtype)
    if partials.shape[0] == 1:
        return partials[0]
    out = torch.empty(partials.shape[1:], dtype=out_dtype, device=x.device)
    _k_group_sum_kernel[(triton.cdiv(out.numel(), 1024),)](
        partials,
        out,
        out.numel(),
        partials.shape[0],
        1024,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


@triton.jit(do_not_specialize=["M", "N", "S1", "S2", "SY", "TILES_Q", "TILES_K"])
def _qkv_tma_w_kernel(
    XQ,
    XK,
    XV,
    WDesc,
    Y,
    P,
    C,
    M,
    N,
    K: tl.constexpr,
    S1,
    S2,
    SXQ,
    SXK,
    SXV,
    SY,
    TILES_Q,
    TILES_K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """Low-M separate-input QKV with TMA weight loads and optional split-K.

    Output columns `[0, S1)` use `XQ`, `[S1, S2)` use `XK`, and `[S2, N)` use
    `XV`. With `SPLIT > 1`, each K split stores fp32 partials to `P` and the
    last CTA for the tile reduces them in split order for deterministic output.
    """
    tl.extra.cuda.gdc_wait()
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    if pid_n < TILES_Q:
        local_n = pid_n * BN
        seg_off = 0
        seg_n = S1
        x_ptr = XQ
        sx = SXQ
    elif pid_n < TILES_Q + TILES_K:
        local_n = (pid_n - TILES_Q) * BN
        seg_off = S1
        seg_n = S2 - S1
        x_ptr = XK
        sx = SXK
    else:
        local_n = (pid_n - TILES_Q - TILES_K) * BN
        seg_off = S2
        seg_n = N - S2
        x_ptr = XV
        sx = SXV

    m0 = pid_m * BM
    w_n0 = seg_off + local_n
    rows = m0 + tl.arange(0, BM)
    cols = local_n + tl.arange(0, BN)
    r_mask = rows[:, None] < M
    c_mask = cols[None, :] < seg_n
    acc = tl.zeros((BM, BN), tl.float32)

    k_start = pid_s * K_PER_SPLIT
    k_end = tl.minimum(k_start + K_PER_SPLIT, K)
    for k0 in range(k_start, k_end, BK):
        ks = k0 + tl.arange(0, BK)
        w = WDesc.load([w_n0, k0])
        x = tl.load(
            x_ptr + rows[:, None].to(tl.int64) * sx + ks[None, :],
            r_mask & (ks[None, :] < K),
            other=0.0,
        )
        acc = tl.dot(x, w.T, acc)

    is_last = True
    if SPLIT > 1:
        num_n = tl.num_programs(0)
        tile = pid_m * num_n + pid_n
        p_stride = num_n.to(tl.int64) * tl.num_programs(1) * BM * BN
        p_tile = (
            tile.to(tl.int64) * BM * BN
            + tl.arange(0, BM)[:, None] * BN
            + tl.arange(0, BN)[None, :]
        )
        tl.store(P + pid_s.to(tl.int64) * p_stride + p_tile, acc)
        tl.debug_barrier()
        is_last = tl.atomic_add(C + tile, 1, sem="acq_rel", scope="gpu") == SPLIT - 1
        if is_last:
            acc = tl.zeros((BM, BN), tl.float32)
            for i in tl.static_range(SPLIT):
                acc += tl.load(
                    P + i * p_stride + p_tile,
                    cache_modifier=".cg",
                )
            tl.atomic_xchg(C + tile, 0, sem="relaxed", scope="gpu")

    if is_last:
        tl.store(
            Y + rows[:, None].to(tl.int64) * SY + (seg_off + cols)[None, :],
            acc.to(Y.dtype.element_ty),
            r_mask & c_mask,
        )
    tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["M", "N", "S1", "S2", "SY", "TILES_Q", "TILES_K"])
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
    SY,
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
    if pid_n < TILES_Q:
        local_n = pid_n * BN
        seg_off = 0
        seg_n = S1
        w_n0 = local_n
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XQDesc.load([m0, k0]), WDesc.load([w_n0, k0]).T, acc)
    elif pid_n < TILES_Q + TILES_K:
        local_n = (pid_n - TILES_Q) * BN
        seg_off = S1
        seg_n = S2 - S1
        w_n0 = S1 + local_n
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XKDesc.load([m0, k0]), WDesc.load([w_n0, k0]).T, acc)
    else:
        local_n = (pid_n - TILES_Q - TILES_K) * BN
        seg_off = S2
        seg_n = N - S2
        w_n0 = S2 + local_n
        for kt in tl.range(tiles_k_dim, warp_specialize=True):
            k0 = kt * BK
            acc = tl.dot(XVDesc.load([m0, k0]), WDesc.load([w_n0, k0]).T, acc)

    rows = m0 + tl.arange(0, BM)[:, None]
    cols = local_n + tl.arange(0, BN)[None, :]
    tl.store(
        Y + rows.to(tl.int64) * SY + (seg_off + cols),
        acc.to(Y.dtype.element_ty),
        (rows < M) & (cols < seg_n),
    )
    tl.extra.cuda.gdc_launch_dependents()


@functools.cache
def _qkv_split_counter(device_idx: int, stream: int) -> torch.Tensor:
    """Per-device, per-stream split-K tile counters; each launch leaves them zeroed."""
    return torch.zeros(
        _QKV_MAX_SPLIT_TILES, dtype=torch.int32, device=torch.device("cuda", device_idx)
    )


def use_qkv_linear(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    weight: torch.Tensor,
    k_start: int,
    v_start: int,
) -> bool:
    """Whether Blackwell fused separate-input QKV serves these operands."""
    if (
        not use_sm100_kernels()
        or envs.VLLM_BATCH_INVARIANT
        or is_flashinfer_autotuning()
    ):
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
    m, k = x_q.shape
    n = weight.shape[0]
    if not (0 < m <= QKV_MAX_TOKENS and k >= 16 and k % 8 == 0):
        return False
    if not (0 < k_start < v_start < n):
        return False
    # TMA requires 16-byte aligned base addresses and inner-dimension strides.
    tensors = (x_q, x_k, x_v, weight)
    return all(
        t.stride(1) == 1 and t.stride(0) % 8 == 0 and t.data_ptr() % 16 == 0
        for t in tensors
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
    bk = 128 if k >= 128 else max(16, triton.next_power_of_2(k))
    k_tiles = triton.cdiv(k, bk)
    num_sms = num_compute_units()
    n_tiles_64 = (
        triton.cdiv(k_start, 64)
        + triton.cdiv(v_start - k_start, 64)
        + triton.cdiv(n - v_start, 64)
    )

    if m <= LOW_M_MAX_TOKENS:
        bm = 16 if m <= 16 else 32
        bn = 32 if n_tiles_64 < num_sms // 6 else 64
        tq = triton.cdiv(k_start, bn)
        tk = triton.cdiv(v_start - k_start, bn)
        tv = triton.cdiv(n - v_start, bn)
        n_tiles = tq + tk + tv
        m_tiles = triton.cdiv(m, bm)
        split = 1
        tiles_per_split = k_tiles
        if (
            n_tiles < (num_sms * 3) // 4
            and k_tiles >= 8
            and m_tiles * n_tiles <= _QKV_MAX_SPLIT_TILES
        ):
            max_split = min(4, k_tiles // 4)
            target_split = min(max_split, max(1, (num_sms * 2) // n_tiles))
            if target_split > 1:
                tiles_per_split = triton.cdiv(k_tiles, target_split)
                split = triton.cdiv(k_tiles, tiles_per_split)
        partials = counter = None
        if split > 1:
            partials = torch.empty(
                (split, m_tiles * n_tiles, bm, bn),
                dtype=torch.float32,
                device=x_q.device,
            )
            counter = _qkv_split_counter(x_q.get_device(), current_stream().cuda_stream)
        num_stages = min(4 if split > 1 else 5, max(2, tiles_per_split))
        _qkv_tma_w_kernel[(n_tiles, m_tiles, split)](
            x_q,
            x_k,
            x_v,
            TensorDescriptor.from_tensor(weight, [bn, bk]),
            out,
            partials,
            counter,
            m,
            n,
            k,
            k_start,
            v_start,
            x_q.stride(0),
            x_k.stride(0),
            x_v.stride(0),
            out.stride(0),
            tq,
            tk,
            BM=bm,
            BN=bn,
            BK=bk,
            K_PER_SPLIT=tiles_per_split * bk,
            SPLIT=split,
            num_warps=4,
            num_stages=num_stages,
            launch_pdl=True,
        )
        return out

    bm = 64 if m <= 64 else 128
    bn = 128 if n_tiles_64 > num_sms else 64
    tq = triton.cdiv(k_start, bn)
    tk = triton.cdiv(v_start - k_start, bn)
    tv = triton.cdiv(n - v_start, bn)
    num_warps = 8 if bn == 128 else 4
    max_stages = (4 if bm == 64 else 3) if bn == 128 else (5 if bm == 64 else 4)
    num_stages = min(max_stages, max(2, k_tiles))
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
        out.stride(0),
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
