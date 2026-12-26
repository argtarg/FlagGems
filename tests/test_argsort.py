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

import inspect
import itertools
import os

import pytest
import torch

import flag_gems

from src.flag_gems.utils.triton_lang_helper import device
from . import accuracy_utils as utils
from . import conftest as cfg

# The default mark is a representative matrix that fits one CI phase. Keep the
# original Cartesian coverage available in this same file for extended runs.
FULL_MATRIX = os.environ.get("FLAGGEMS_ARGSORT_FULL_TESTS") == "1"
ARGSORT_DTYPES = (
    utils.FLOAT_DTYPES + utils.INT_DTYPES + [torch.int8, torch.uint8, torch.int64]
)
if FULL_MATRIX or cfg.QUICK_MODE:
    batches = [4] if cfg.QUICK_MODE else [4, 8]
    lengths = (
        [256, 2048]
        if cfg.QUICK_MODE
        else [1, 256, 2048, 9333, 65536, 32768, 128 * 1024, 256 * 1024]
    )
    ACCURACY_CASES = list(
        itertools.product(batches, lengths, [True, False], ARGSORT_DTYPES, [0, -1])
    )
else:
    # Each dtype covers short, tile-boundary, odd and long axes, both orders,
    # and both batch sizes. Dim 0 and noncontiguous paths are covered below.
    ACCURACY_CASES = [
        (batch, length, descending, dtype, -1)
        for dtype in ARGSORT_DTYPES
        for batch, length, descending in (
            (4, 256, False),
            (4, 2048, True),
            (8, 9333, False),
            (4, 65536, True),
        )
    ] + [
        (4, 262144, False, torch.float32, -1),
        (8, 262144, True, torch.int64, -1),
        (4, 131072, False, torch.float16, -1),
        (8, 131072, True, torch.uint8, -1),
        (4, 32768, False, torch.bfloat16, -1),
        (8, 32768, True, torch.int16, -1),
        (4, 65536, True, torch.float32, 0),
        (8, 262144, False, torch.uint8, 0),
    ]

SHORT_ROWS_CASES = (
    list(
        itertools.product(
            [32767, 32768, 32769, 65534, 65535, 65536, 98307],
            [torch.float16, torch.float32, torch.int8, torch.int64],
        )
    )
    if FULL_MATRIX
    else [
        (32767, torch.float16),
        (32768, torch.float32),
        (32769, torch.int8),
        (65534, torch.float16),
        (65535, torch.int64),
        (65536, torch.float32),
        (98307, torch.int8),
    ]
)
BYTE_CASES = (
    list(itertools.product([17, 2049, 8193], [False, True], [0, -1], [False, True]))
    if FULL_MATRIX
    else [
        (17, False, 0, False),
        (17, True, -1, True),
        (2049, True, 0, False),
        (2049, False, -1, True),
        (8193, False, -1, False),
        (8193, True, 0, True),
    ]
)
EXTREMA_CASES = (
    list(itertools.product([17, 2048, 2049, 9333], [False, True], [0, -1]))
    if FULL_MATRIX
    else [(17, False, 0), (2048, True, -1), (2049, False, -1), (9333, True, 0)]
)


def _argsort_reference(inp, dim, descending):
    ref_inp = utils.to_reference(inp)
    reference_device = ref_inp.device
    if flag_gems.vendor_name == "ascend" and not inp.dtype.is_floating_point:
        if inp.dtype in (torch.int8, torch.uint8, torch.int16):
            # These integer ranges are exactly representable in FP32. Avoid
            # native integer argsort's AiCPU fallback without introducing ties.
            ref_inp = ref_inp.to(torch.float32)
        else:
            # Full-range int32/int64 and adjacent extrema cannot be represented
            # exactly by NPU floating types. Keep an exact CPU integer oracle.
            ref_inp = ref_inp.cpu()
    return torch.argsort(ref_inp, dim=dim, stable=True, descending=descending).to(
        reference_device
    )


def _make_nan_payload_input(n, dtype):
    if dtype == torch.float32:
        bit_dtype = torch.int32
        nan_bits = [0x7FC00001, -4194302, 0x7FC00003, -4194300]
    else:
        bit_dtype = torch.int16
        nan_bits = [0x7E01, -510, 0x7E03, -508]
    finite = torch.arange(1, n - 3, dtype=torch.float32, device=flag_gems.device)
    nans = torch.tensor(nan_bits, dtype=bit_dtype, device=flag_gems.device).view(dtype)
    return torch.cat([finite.to(dtype), nans])


@pytest.mark.argsort
@pytest.mark.parametrize("rows,dtype", SHORT_ROWS_CASES)
def test_argsort_many_short_rows(rows, dtype):
    # Sorting dim 0 produces `rows` independent rows; offset and striding must
    # survive host batching, including ties and exact large integer ordering.
    data = [3, 1, 3, 0]
    if dtype == torch.int64:
        data = [2**60 + 3, 2**60 + 1, 2**60 + 3, 2**60]
    storage = torch.tensor(data, dtype=dtype)[:, None].repeat(1, rows * 2 + 1)
    inp = storage.to(flag_gems.device)[:, 1::2]
    for descending in (False, True):
        expected = torch.argsort(inp.cpu(), dim=0, stable=True, descending=descending)
        actual = flag_gems.argsort(inp, dim=0, descending=descending)
        utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.argsort
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("dim", [0, -1])
def test_argsort_many_tiny_rows_extrema(dtype, dim):
    tiny = torch.finfo(dtype).tiny
    values = [
        float("nan"),
        -float("inf"),
        float("inf"),
        -0.0,
        0.0,
        tiny / 2,
        -tiny / 2,
        float("nan"),
    ]
    inp = torch.tensor(values, dtype=dtype).repeat(4097, 1)
    if dim == 0:
        inp = inp.t()
    expected_input = inp.clone()
    inp = inp.to(flag_gems.device)
    for descending in (False, True):
        expected = torch.argsort(
            expected_input, dim=dim, stable=True, descending=descending
        )
        actual = flag_gems.argsort(inp, dim=dim, descending=descending)
        utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.argsort
@pytest.mark.parametrize("batch_size,hiddensize,descending,dtype,dim", ACCURACY_CASES)
def test_accuracy_argsort(batch_size, hiddensize, descending, dtype, dim):
    if dtype in utils.BOOL_TYPES:
        y = torch.randint(
            0, 2, (batch_size, hiddensize), dtype=dtype, device=flag_gems.device
        )
    elif not dtype.is_floating_point:
        min_v, max_v = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        y = torch.randint(
            min_v, max_v, (batch_size, hiddensize), dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    else:
        y = torch.randn((batch_size, hiddensize), dtype=dtype, device=flag_gems.device)

    ref_index = _argsort_reference(y, dim, descending)

    res_index = flag_gems.argsort(y, dim=dim, descending=descending)

    utils.gems_assert_equal(res_index, ref_index)

@pytest.mark.argsort
@pytest.mark.parametrize(
    "N",
    [16, 17, 32, 33, 64, 65],
    ids=["N16", "N17", "N32", "N33", "N64", "N65"],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="testcase is designed for Ascend")
def test_argsort_bitonic_n(N, dtype):
    from flag_gems.runtime.backend._ascend.ops.sort import sort as ascend_sort
    torch.manual_seed(42)
    x = torch.randn(N, dtype=dtype, device=flag_gems.device)

    ref_value, ref_index = torch.sort(utils.to_reference(x), descending=False)
    res_value, res_index = ascend_sort(x, dim=-1, descending=False)
    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)
