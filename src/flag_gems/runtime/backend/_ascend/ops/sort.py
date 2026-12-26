# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flag_gems.ops.topk import _get_finfo_val, _get_iinfo_val
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.sort_utils import validate_sort_extent
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .argsort import _MAX_BATCH_PROGRAMS, _argsort_impl

logger = logging.getLogger(__name__)


@triton.jit
def _sort_key(values, DESC: tl.constexpr):
    BITS: tl.constexpr = values.dtype.primitive_bitwidth
    if values.dtype.is_floating():
        if BITS == 16:
            raw = values.to(tl.uint16, bitcast=True).to(tl.uint32)
        else:
            raw = values.to(tl.uint32, bitcast=True)
        raw = tl.where(values == 0, 0, raw)
        mask: tl.constexpr = (1 << BITS) - 1
        sign: tl.constexpr = 1 << (BITS - 1)
        key = raw ^ tl.where((raw & sign) != 0, mask, sign).to(tl.uint32)
        key = tl.where(values != values, mask, key)
    else:
        mask: tl.constexpr = (1 << BITS) - 1
        key = values.to(tl.uint32) & mask
        if values.dtype.is_int_signed():
            key = key ^ (1 << (BITS - 1))
    if DESC:
        key = key ^ mask
    return key


@libentry()
@triton.jit
def _sort_rows_kernel(
    X,
    Y,
    indices_out,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    AXIS: tl.constexpr,
    OUT_AXIS: tl.constexpr,
    B: tl.constexpr,
    LOG_B: tl.constexpr,
    R: tl.constexpr,
    DESC: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    offset = tl.program_id(0) * N + cols
    in_ptr += offset
    out_ptr += offset
    out_index_ptr += offset

    if IS_FLOAT:
        mask_val = _get_finfo_val(in_ptr.dtype.element_ty, return_max=not DESCENDING)
        in_val = tl.load(in_ptr, mask=mask, other=mask_val)
        in_val = tl.where(in_val.dtype.is_fp64(), in_val, in_val.to(tl.float32))

        # Convert float bits to monotonically sortable uint32 key
        in_bits = in_val.to(tl.uint32, bitcast=True)
        sign_mask = tl.full(in_bits.shape, 0x80000000, dtype=tl.uint32)
        sortable_key = tl.where(
            (in_bits & sign_mask) != 0, ~in_bits, in_bits ^ sign_mask
        )
    else:
        mask_val = _get_iinfo_val(in_ptr.dtype.element_ty, return_max=not DESCENDING)
        in_val = tl.load(in_ptr, mask=mask, other=mask_val).to(tl.int32)

        # For signed int32, flip MSB to get monotonically sortable uint32 key
        in_bits = in_val.to(tl.uint32, bitcast=True)
        sign_mask = tl.full(in_bits.shape, 0x80000000, dtype=tl.uint32)
        sortable_key = in_bits ^ sign_mask

    # XOR MSB so that unsigned key ordering matches signed int32 ordering
    # (required because tl.sort on Ascend uses signed comparison for int64)
    adjusted_key = (sortable_key ^ sign_mask).to(tl.int32)

    # Pack (key, index) into a single int64 so tl.sort handles both.
    # For descending, negate the index so that ties break by smaller
    # original index (matching torch.sort convention).
    if DESCENDING:
        idx_val = (BLOCK_SIZE - 1 - cols).to(tl.int32)
    else:
        idx_val = cols.to(tl.int32)

    packed = (adjusted_key.to(tl.int64) << 32) | (idx_val.to(tl.int64) & 0xFFFFFFFF)

    sorted_packed = tl.sort(packed, dim=0, descending=DESCENDING)

    # Unpack
    sorted_key_i32 = (sorted_packed >> 32).to(tl.int32)
    sorted_index_raw = (sorted_packed & 0xFFFFFFFF).to(tl.int64)

    if DESCENDING:
        sorted_index = (BLOCK_SIZE - 1 - sorted_index_raw).to(tl.int64)
    else:
        sorted_index = sorted_index_raw

    # Recover original value from sortable key
    recovered_sortable = sorted_key_i32.to(tl.uint32) ^ sign_mask
    if IS_FLOAT:
        recovered_bits = tl.where(
            (recovered_sortable & sign_mask) != 0,
            recovered_sortable ^ sign_mask,
            ~recovered_sortable,
        )
        sorted_val = recovered_bits.to(tl.float32, bitcast=True)
    else:
        recovered_bits = recovered_sortable ^ sign_mask
        sorted_val = recovered_bits.to(tl.int32, bitcast=True)

    tl.store(out_ptr, sorted_val, mask=mask)
    tl.store(out_index_ptr, sorted_index, mask=mask)


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT_STABLE")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def _sort_impl(inp, dim, descending):
    rank = inp.ndim
    if dim < -max(rank, 1) or dim >= max(rank, 1):
        raise IndexError("Dimension out of range")
    dim %= max(rank, 1)
    n = inp.shape[dim] if rank else 1
    if inp.numel() > 0:
        validate_sort_extent(n, inp.numel() // n)
    if (
        inp.numel() > 0
        and 2048 < n <= 262144
        and dim == rank - 1
        and inp.is_contiguous()
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        with torch_device_fn.device(inp.device):
            if n > 4096:
                tle_sort = _tle_long_sort()
                if tle_sort is not None:
                    return tle_sort(inp, descending)
            return _sort_long_rows(inp, descending)
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if inp.numel() == 0:
        return out, torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
    if n == 1 and inp.numel() <= 32768 * 1024:
        indices = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
        # An aligned contiguous copy needs no coordinate reconstruction.
        block = 512 if inp.numel() <= 4096 else 1024
        flat = inp.is_contiguous() and inp.numel() % block == 0
        if not flat and inp.numel() <= 4096:
            block = 64
        with torch_device_fn.device(inp.device):
            _sort_singleton_kernel[(triton.cdiv(inp.numel(), block),)](
                inp,
                out,
                StridedBuffer(
                    indices,
                    shape=(2 * indices.numel(),),
                    strides=(1,),
                    dtype=torch.int32,
                ),
                inp.numel(),
                () if flat else tuple(inp.shape),
                tuple(inp.stride()),
                block,
                num_warps=4,
            )
        return out, indices
    if (
        2 <= n <= 2048
        and dim == rank - 1
        and inp.is_contiguous()
        and inp.dtype
        in (torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32)
    ):
        indices = torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
        rows = inp.numel() // n
        block = max(32, triton.next_power_of_2(n))
        batch = min(8, 2048 // block, max(1, rows // 16))
        batch = 1 << (batch.bit_length() - 1)
        with torch_device_fn.device(inp.device):
            _sort_rows_kernel[(min(triton.cdiv(rows, batch), 32768),)](
                inp,
                out,
                indices,
                n,
                rows,
                tuple(inp.shape[:-1]),
                tuple(inp.stride()[:-1]),
                tuple(out.stride()[:-1]),
                1,
                1,
                block,
                block.bit_length() - 1,
                batch,
                descending,
                num_warps=4,
                num_stages=1,
            )
        return out, indices
    # A stable ordering also satisfies the unstable interface. Keep both entry
    # points on the existing Ascend argsort paths, including their tie handling.
    indices = _argsort_impl(inp, dim, descending, allow_ascendc=False)
    with torch_device_fn.device(inp.device):
        sort_gather_kernel[(min(triton.cdiv(inp.numel(), 1024), 32768),)](
            inp,
            indices,
            out,
            inp.numel(),
            tuple(inp.shape),
            tuple(inp.stride()),
            tuple(indices.stride()),
            dim,
            1024,
            num_warps=4,
        )
    return out, indices


def _sort_long_rows(x, descending):
    n = x.shape[-1]
    rows = x.numel() // n
    block = 2048
    tiles = triton.cdiv(n, block)
    batch = min(
        rows, max(1, _MAX_BATCH_PROGRAMS // triton.cdiv(triton.next_power_of_2(n), 256))
    )
    y = torch.empty_like(x)
    indices = torch.empty_like(x, dtype=torch.int64)
    # Alternate the packed output storage and one batch of scratch. The last
    # pass must always read scratch so it can write final INT64 indices safely.
    workspace = torch.empty((2, batch * n), device=x.device, dtype=torch.float32)
    tmp = workspace[0], workspace[1].view(torch.int32)
    cuts = torch.empty((batch, tiles), dtype=torch.int32, device=x.device)
    for first in range(0, rows, batch):
        size = min(rows - first, batch)
        src = x.view(-1, n)[first : first + size]
        dst = y.view(-1, n)[first : first + size]
        out = indices.view(-1, n)[first : first + size]
        words = out.view(torch.float32).view(2, -1)
        packed = words[0], words[1].view(torch.int32)
        keys, spare = (tmp, packed) if (tiles - 1).bit_length() % 2 else (packed, tmp)
        grid = (size * tiles,)
        _sort_tiles_kernel[grid](
            src, *keys, n, block, descending, num_warps=4, num_stages=1
        )
        run = block
        while run < n:
            final = 2 * run >= n
            _sort_partition_kernel[grid](
                keys[0], cuts, n, run, block, descending, num_warps=4, num_stages=1
            )
            outputs = (
                (dst.view(torch.int16 if x.element_size() == 2 else torch.int32), out)
                if final
                else spare
            )
            _sort_merge_kernel[grid](
                *keys,
                cuts,
                *outputs,
                src,
                n,
                run,
                block,
                descending,
                final,
                num_warps=4,
                num_stages=1,
            )
            keys, spare = spare, keys
            run *= 2
    return y, indices
