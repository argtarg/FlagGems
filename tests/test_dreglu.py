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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_OP = getattr(tex, "dreglu", None)
except ImportError:
    TE_OP = None
except RuntimeError as te_import_error:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the whole
    # module uncollectable.  The TE reference op has no GCU implementation
    # (torch aten/TE not supported on this backend), so skip the module on
    # enflame with the real cause instead of failing collection for every
    # operator of the run.
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: transformer-engine metapackage has no framework "
            f"extension ({te_import_error}); the TE reference op is not "
            "supported on this backend (torch aten/TE not supported on GCU)",
            allow_module_level=True,
        )
    raise


def _reference_dreglu(
    grad_output: torch.Tensor, input_tensor: torch.Tensor
) -> torch.Tensor:
    """High-precision (fp64) reference for dReGLU backward.

    ``dReGLU(a, b)`` with ``a = input[..., :N]``, ``b = input[..., N:]`` has
    ``grad_a = grad_output * (a > 0) * b`` and ``grad_b = grad_output * relu(a)``.

    Used where the native TransformerEngine call is unavailable.
    """
    n = input_tensor.shape[-1] // 2
    a = input_tensor[..., :n].to(torch.float64)
    b = input_tensor[..., n:].to(torch.float64)
    g = grad_output.to(torch.float64)

    grad_a = g * (a > 0).to(torch.float64) * b
    grad_b = g * torch.clamp(a, min=0.0)
    return torch.cat([grad_a, grad_b], dim=-1)

def _torch_dreglu(grad_output, input_tensor, quantizer=None):
    """Pure-PyTorch reference for the backward of ReGLU.

    ReGLU forward:  output = relu(a) * b   (input split along last dim)
    Backward:
        grad_a = grad_output * d_relu(a) * b
        grad_b = grad_output * relu(a)
    """
    N = input_tensor.shape[-1] // 2
    a = input_tensor[..., :N]
    b = input_tensor[..., N:]
    relu_a = torch.relu(a)
    d_relu_a = (a > 0).to(input_tensor.dtype)
    grad_a = grad_output * d_relu_a * b
    grad_b = grad_output * relu_a
    return torch.cat([grad_a, grad_b], dim=-1)


REF_OP = TE_OP if TE_OP is not None else _torch_dreglu


@pytest.mark.dreglu
@pytest.mark.parametrize("shape", utils.GLU_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_dreglu(shape, dtype):
    input_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    grad_output_shape = list(shape)
    grad_output_shape[-1] //= 2
    grad_output = torch.randn(
        tuple(grad_output_shape), dtype=dtype, device=flag_gems.device
    )

    ref_out = REF_OP(grad_output, input_tensor, None)
    ref_out = utils.to_reference(ref_out)
    with flag_gems.use_gems():
        res_out = flag_gems.dreglu(grad_output, input_tensor, None)
    utils.gems_assert_close(res_out, ref_out, dtype)
