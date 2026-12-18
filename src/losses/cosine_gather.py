"""Cosines at selected columns, bitwise equal to the dense product they replace.

The contrastive terms read a handful of columns (B, M, J ~ 1e3) of the anchor-vs-cloud cosine matrix
(B, M, N = 1e5): `torch.bmm(rows, cloud.transpose(1, 2)).gather(2, cols)`. cuBLAS's fp32 GEMM (TF32 off,
the PyTorch default) computes every entry of that product, and of both backward products, as one FMA
chain over the reduction index in increasing order, starting from zero (checked on A100, A40, L40S and
H100 for these shapes). The kernels below run the same chains on the selected entries only:

- forward: out[b, m, j] = fma chain over c of rows[b, m, c] * cloud[b, cols[b, m, j], c], scheduled by cloud row:
  one program per (b, n) runs the chains of every entry that reads that row (the entries sorted by row once per
  call, the sort reused by the cloud gradient), so each cloud row leaves DRAM once and the anchors (B x M x C
  floats, L2-resident) are gathered per entry; the entry-major schedule gathered a cloud row per entry (3.5 GB per
  call at the training shapes) and ran at a tenth of this one's speed. The chain per entry is the same;
- grad rows: the dense gradient's nonzero columns of row (b, m), in increasing column order;
- grad cloud: the dense gradient's nonzero rows of column (b, n), in increasing anchor order.

Duplicate columns within a row are first summed in their order of appearance, one of the outcomes of the
atomic adds of the `gather` backward they replace, and the outcome of its deterministic mode while a column
repeats fewer than 32 times in a row (beyond that cub sums the group warp-strided). Skipped zero terms leave
an FMA chain unchanged, and the cloud gradient keeps the dense backward's memory layout. So forward and
backward equal the dense reference bit for bit, without its (B, M, N) matrices, under the conditions of the
check: fp32 with TF32 off, cuBLAS of torch 2.4.0+cu124, strided-batched GEMMs at the training shapes (B = 2 and
4, M = 1024, N = 1e5, C = 416, J = 257 / 1024; A100), the dense side run under deterministic algorithms. Another
shape or cuBLAS may select a split-K kernel, whose summation order no sequential chain reproduces: B = 1 (an
unbatched GEMM) differed on the row gradient by 2e-6, so `cosine_at` runs the dense form there; C = 70 differs too.
The reference also sums the gradients of separate gathers of one row separately, so a column passed twice for
two roles (a positive that is also a negative) would merge in another order; the loader never does that.
"""

import torch

if torch.cuda.is_available():
    import triton
    import triton.language as tl


def cosine_at_dense(rows, cloud, cols):
    """The reference: rows (B, M, C), cloud (B, N, C), cols (B, M, J) -> (B, M, J), fp32 with autocast off."""
    with torch.autocast(device_type=rows.device.type, enabled=False):
        return torch.bmm(rows, cloud.transpose(1, 2)).gather(2, cols)


if torch.cuda.is_available():

    @triton.jit
    def _fwd(
        rows_ptr,
        cloud_ptr,
        bm_ptr,
        out_idx_ptr,
        offset_ptr,
        out_ptr,
        C,
        BLOCK_E: tl.constexpr,
    ):
        """One program per cloud row (b, n): the entries that read it (offset_ptr[seg]..[seg + 1] of the row-sorted
        entry list), BLOCK_E at a time; lane e runs the FMA chain over c of cloud[b, n, c] * rows[bm_ptr[e], c] and
        stores it at out_idx_ptr[e], the entry's (b, m, j) position."""
        seg = tl.program_id(0)
        start = tl.load(offset_ptr + seg)
        end = tl.load(offset_ptr + seg + 1)
        cloud_row = cloud_ptr + seg.to(tl.int64) * C
        for e0 in range(start, end, BLOCK_E):
            es = e0 + tl.arange(0, BLOCK_E)
            emask = es < end
            bm = tl.load(bm_ptr + es, mask=emask, other=0)
            row = (
                rows_ptr + bm.to(tl.int64) * C
            )  # (BLOCK_E,) pointers into the L2-resident anchors
            acc = tl.zeros([BLOCK_E], dtype=tl.float32)
            for c in range(C):
                x = tl.load(cloud_row + c)
                a = tl.load(row + c, mask=emask, other=0.0)
                acc = tl.fma(x, a, acc)
            oi = tl.load(out_idx_ptr + es, mask=emask, other=0)
            tl.store(out_ptr + oi, acc, mask=emask)

    @triton.jit
    def _segment_fma(
        src_ptr, g_ptr, offset_ptr, table_ptr, out_ptr, C, BLOCK_C: tl.constexpr
    ):
        """out[seg, c-block] = FMA chain over the segment's entries in order, consecutive entries with
        equal src merged first: acc = fma(sum of their g, table[src, c], acc)."""
        seg = tl.program_id(0)
        cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = cs < C
        start = tl.load(offset_ptr + seg)
        end = tl.load(offset_ptr + seg + 1)
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        pending = tl.zeros(
            [BLOCK_C], dtype=tl.float32
        )  # the merged g of the open source, broadcast
        prev = tl.full([BLOCK_C], -1, dtype=tl.int64)
        for e in range(start, end):
            s = tl.load(src_ptr + e) + tl.zeros([BLOCK_C], dtype=tl.int64)
            g = tl.load(g_ptr + e) + tl.zeros([BLOCK_C], dtype=tl.float32)
            close = (s != prev) & (prev >= 0)
            x = tl.load(
                table_ptr + tl.maximum(prev, 0) * C + cs, mask=cmask & close, other=0.0
            )
            acc = tl.where(close, tl.fma(x, pending, acc), acc)
            # 0 + g: the zero-initialized dense gradient the gather backward accumulates into
            pending = tl.where(s != prev, 0.0 + g, pending + g)
            prev = s
        x = tl.load(
            table_ptr + tl.maximum(prev, 0) * C + cs,
            mask=cmask & (prev >= 0),
            other=0.0,
        )
        acc = tl.where(prev >= 0, tl.fma(x, pending, acc), acc)
        tl.store(out_ptr + seg.to(tl.int64) * C + cs, acc, mask=cmask)


def _segment_sum(
    keys, srcs, grads, n_segments, table, C, presorted=False, offsets=None
):
    """Run _segment_fma over the entries grouped by key; the stable sort keeps their order within a key. With
    `offsets` given, the entries are already grouped and keys are not read."""
    if not presorted:
        keys, order = torch.sort(keys, stable=True)
        srcs, grads = srcs[order], grads[order]
    if offsets is None:
        offsets = torch.zeros(n_segments + 1, device=srcs.device, dtype=torch.int64)
        offsets[1:] = torch.bincount(keys, minlength=n_segments).cumsum(0)
    out = torch.empty(n_segments, C, device=srcs.device, dtype=torch.float32)
    _segment_fma[(n_segments, triton.cdiv(C, 128))](
        srcs.contiguous(), grads.contiguous(), offsets, table, out, C, BLOCK_C=128
    )
    return out


def _entries_by_row(cols, M, N):
    """The entries (b, m, j) of cols (B, M, J) grouped by the cloud row they read: (order (E,) int64 of the entries
    sorted by (b, n) then appearance, offsets (B * N + 1,) int64 of each row's group, bm (E,) int64 the flat (b, m) of
    each sorted entry)."""
    B, _, J = cols.shape
    bm = torch.arange(B * M, device=cols.device).repeat_interleave(
        J
    )  # entry -> (b, m) flat
    keys = (bm // M) * N + cols.reshape(-1)
    keys, order = torch.sort(keys, stable=True)
    offsets = torch.zeros(B * N + 1, device=cols.device, dtype=torch.int64)
    offsets[1:] = torch.bincount(keys, minlength=B * N).cumsum(0)
    return order, offsets, bm[order]


class _CosineAt(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, cloud, cols):
        B, M, C = rows.shape
        N, J = cloud.shape[1], cols.shape[2]
        rows, cloud, cols = (
            rows.float().contiguous(),
            cloud.float().contiguous(),
            cols.contiguous(),
        )
        order, offsets, bm_sorted = _entries_by_row(cols, M, N)
        out = torch.empty(B, M, J, device=rows.device, dtype=torch.float32)
        _fwd[(B * N,)](
            rows.view(B * M, C),
            cloud,
            bm_sorted,
            order,
            offsets,
            out,
            C,
            BLOCK_E=16,
            num_warps=1,
        )
        ctx.save_for_backward(rows, cloud, cols, order, offsets)
        return out

    @staticmethod
    def backward(ctx, gout):
        rows, cloud, cols, order, offsets = ctx.saved_tensors
        B, M, C = rows.shape
        N, J = cloud.shape[1], cols.shape[2]
        gout = gout.float()
        bm = torch.arange(B * M, device=rows.device).repeat_interleave(
            J
        )  # entry -> (b, m) flat
        b = bm // M
        # grad rows: per (b, m), its columns ascending (a stable sort keeps duplicates in appearance order)
        n_sorted, order_j = torch.sort(cols, dim=2, stable=True)
        g_sorted = gout.gather(2, order_j)
        grad_rows = _segment_sum(bm, (b * N + n_sorted.reshape(-1)), g_sorted.reshape(-1), B * M, cloud.view(B * N, C), C, presorted=True)  # fmt: skip
        # grad cloud: per (b, n), its anchors ascending (entries are (b, m, j)-ordered): the forward's row grouping
        grad_cloud = _segment_sum(
            None,
            bm[order],
            gout.reshape(-1)[order],
            B * N,
            rows.view(B * M, C),
            C,
            presorted=True,
            offsets=offsets,
        )
        # the dense backward yields d cloud^T (B, C, N) contiguous, then transposes it: keep that layout,
        # which the reductions downstream (the normalize backward) depend on
        grad_cloud = (
            grad_cloud.view(B, N, C).transpose(1, 2).contiguous().transpose(1, 2)
        )
        return grad_rows.view(B, M, C), grad_cloud, None


def cosine_at(rows, cloud, cols):
    """rows (B, M, C) and cloud (B, N, C) fp32 unit vectors, cols (B, M, J) int64 rows of cloud ->
    (B, M, J) fp32 = bmm(rows, cloud^T).gather(2, cols), bit for bit, forward and backward."""
    # B = 1 is an unbatched GEMM for cuBLAS, whose algorithm (split-K) no sequential chain reproduces: dense there
    if rows.is_cuda and rows.shape[0] > 1:
        return _CosineAt.apply(rows, cloud, cols)
    return cosine_at_dense(rows, cloud, cols)
