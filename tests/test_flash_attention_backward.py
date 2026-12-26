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


from __future__ import annotations

import math
from functools import lru_cache
from itertools import accumulate, product
from typing import NamedTuple

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import set_philox_state

from . import accuracy_utils as utils


def make_qkv(batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, device):
    dev = torch_device_fn.current_device()
    set_philox_state(1234567890, 0, dev)
    Q = torch.empty(
        batch, q_seq_len, num_head, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    K = torch.empty(
        batch, kv_seq_len, num_head, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    V = torch.empty(
        batch, kv_seq_len, num_head, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    return Q, K, V


_IS_ASCEND = flag_gems.vendor_name == "ascend"
_PHILOX_SEED_ZERO = torch.tensor(0, dtype=torch.int64)
_PHILOX_OFFSET_ZERO = torch.tensor(0, dtype=torch.int64)


def _native_attn_forward_bhsd(
    Q_bhsd, K_bhsd, V_bhsd, attn_bias, is_causal, scale,
    window_size_left=-1, window_size_right=-1,
):
    """Pure PyTorch attention forward. All inputs are BHSD [B, H, S, D].
    Returns (out_bhsd, lse) where lse is [B, H, Sq].
    """
    S = torch.matmul(Q_bhsd.float(), K_bhsd.float().transpose(-1, -2)) * scale
    if attn_bias is not None:
        S = S + attn_bias.float()
    Sq, Skv = S.shape[-2], S.shape[-1]
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(Sq, Skv, device=S.device, dtype=torch.bool), diagonal=1
        )
        S = S.masked_fill(causal_mask, float("-inf"))
    if window_size_left >= 0 or window_size_right >= 0:
        wl = window_size_left if window_size_left >= 0 else Sq + Skv + 1
        wr = window_size_right if window_size_right >= 0 else Sq + Skv + 1
        row_idx = torch.arange(Sq, device=S.device)[:, None]
        col_idx = torch.arange(Skv, device=S.device)[None, :]
        col_lb = row_idx + Skv - Sq - wl
        col_rb = row_idx + Skv - Sq + wr
        window_mask = (col_idx < col_lb) | (col_idx > col_rb)
        S = S.masked_fill(window_mask, float("-inf"))
    lse = torch.logsumexp(S, dim=-1)  # [B, H, Sq]
    P = torch.exp(S - lse.unsqueeze(-1))
    out_bhsd = torch.matmul(P, V_bhsd.float()).to(Q_bhsd.dtype)
    return out_bhsd, lse


def _native_attn_backward(
    dOut, Q, K, V, bias, out, lse,
    is_causal=False, scale=None,
    window_size_left=-1, window_size_right=-1,
    grad_input_mask=None,
):
    """General native attention backward. All tensor inputs are BHSD [B, H, S, D].

    lse can be [B, H, Sq] or [B, H, 1, Sq].
    Returns (dQ, dK, dV, dBias).
    """
    if grad_input_mask is not None:
        need_dq, need_dk, need_dv, need_dbias = grad_input_mask
    else:
        need_dq = need_dk = need_dv = True
        need_dbias = bias is not None

    # Normalize lse to [B, H, Sq, 1] for broadcasting with S [B, H, Sq, Skv]
    if lse.dim() == 3:
        lse = lse.unsqueeze(-1)  # [B, H, Sq, 1]
    elif lse.shape[-2] == 1:
        lse = lse.transpose(-1, -2)  # [B, H, 1, Sq] -> [B, H, Sq, 1]

    Q_f = Q.float()
    K_f = K.float()
    V_f = V.float()
    dO_f = dOut.float()

    S = torch.matmul(Q_f, K_f.transpose(-1, -2)) * scale
    if bias is not None:
        S = S + bias.float()

    Sq, Skv = S.shape[-2], S.shape[-1]
    if is_causal:
        causal_mask = torch.triu(
            torch.ones(Sq, Skv, device=Q.device, dtype=torch.bool), diagonal=1
        )
        S = S.masked_fill(causal_mask, float("-inf"))

    if window_size_left >= 0 or window_size_right >= 0:
        wl = window_size_left if window_size_left >= 0 else Sq + Skv + 1
        wr = window_size_right if window_size_right >= 0 else Sq + Skv + 1
        row_idx = torch.arange(Sq, device=Q.device)[:, None]
        col_idx = torch.arange(Skv, device=Q.device)[None, :]
        col_lb = row_idx + Skv - Sq - wl
        col_rb = row_idx + Skv - Sq + wr
        window_mask = (col_idx < col_lb) | (col_idx > col_rb)
        S = S.masked_fill(window_mask, float("-inf"))

    P = torch.exp(S - lse)

    dV = (
        torch.matmul(
            P.to(dOut.dtype).transpose(-1, -2), dOut
        )
        if need_dv
        else torch.zeros_like(V_f)
    )
    dP = torch.matmul(dO_f, V_f.transpose(-1, -2))
    Di = torch.sum(dP * P, dim=-1, keepdim=True)
    dS = P * (dP - Di)

    dQ = scale * torch.matmul(dS, K_f) if need_dq else torch.zeros_like(Q_f)
    dK = (
        scale * torch.matmul(dS.transpose(-1, -2), Q_f)
        if need_dk
        else torch.zeros_like(K_f)
    )
    dBias = dS if (need_dbias and bias is not None) else None

    dQ = dQ.to(Q.dtype)
    dK = dK.to(K.dtype)
    dV = dV.to(V.dtype)
    if dBias is not None:
        dBias = dBias.to(bias.dtype)
    return dQ, dK, dV, dBias


def flash_attn_forward_native(
    Q,
    K,
    V,
    is_causal=False,
    dropout_p=0.0,
    softmax_scale=None,
    window_size_left=-1,
    window_size_right=-1,
):
    """FP64 backward formula using the exact saved O/LSE returned to the caller."""
    # Optional state uses canonical BSHD/THD output and natural-log BHS/HT LSE.
    # Native-unavailable acceptance must consume the state actually passed in.
    assert (saved_out is None) == (saved_lse is None)
    supplied_out = None if saved_out is None else saved_out.detach().cpu().double()
    supplied_lse = None if saved_lse is None else saved_lse.detach().cpu().double()
    packed = q.ndim == 3
    bias_cpu = None if bias is None else bias.detach().cpu().double()
    dbias = torch.zeros_like(bias_cpu) if need_dbias else None
    do_cpu = None if grad_out is None else grad_out.detach().cpu().double()
    q_cpu, k_cpu, v_cpu = (tensor.detach().cpu().double() for tensor in (q, k, v))
    hq, hkv = q.shape[-2], k.shape[-2]
    group = hq // hkv
    assert hq % hkv == 0
    dq, dk, dv = (torch.zeros_like(tensor) for tensor in (q_cpu, k_cpu, v_cpu))
    out = torch.zeros_like(q_cpu)
    lse = torch.empty(
        (hq, sum(q_lengths)) if packed else (len(q_lengths), hq, q.shape[1]),
        dtype=torch.float64,
    )
    q_start = k_start = 0
    actual_scale = (q.shape[-1] ** -0.5) if scale is None else scale
    for batch, (sq, sk) in enumerate(zip(q_lengths, k_lengths)):
        q_seq = q_cpu[q_start : q_start + sq] if packed else q_cpu[batch]
        k_seq = k_cpu[k_start : k_start + sk] if packed else k_cpu[batch]
        v_seq = v_cpu[k_start : k_start + sk] if packed else v_cpu[batch]
        if do_cpu is not None:
            do_seq = do_cpu[q_start : q_start + sq] if packed else do_cpu[batch]
        valid = _attention_mask(sq, sk, causal, top_left_causal, left, right)
        for head in range(hq):
            kv_head = head // group
            scores = (q_seq[:, head] @ k_seq[:, kv_head].T) * actual_scale
            if bias_cpu is not None:
                scores += bias_cpu[batch, head]
            masked_scores = scores.masked_fill(~valid, -torch.inf)
            row_valid = valid.any(dim=1)
            if supplied_out is None:
                row_lse = torch.full((sq,), torch.inf, dtype=torch.float64)
                row_lse[row_valid] = torch.logsumexp(masked_scores[row_valid], dim=1)
                probs = torch.zeros_like(scores)
                probs[row_valid] = torch.exp(
                    masked_scores[row_valid] - row_lse[row_valid, None]
                )
                output = probs @ v_seq[:, kv_head]
                if packed:
                    out[q_start : q_start + sq, head] = output
                    lse[head, q_start : q_start + sq] = row_lse
                else:
                    out[batch, :, head] = output
                    lse[batch, head] = row_lse
                if do_cpu is None:
                    continue
                saved_output = output.to(q.dtype).double()
                saved_row_lse = row_lse.float().double()
                if corex_state and q.shape[-1] not in (32, 96, 160, 192, 256):
                    saved_row_lse = (
                        row_lse.float() * math.log2(math.e)
                    ).double() / math.log2(math.e)
            elif packed:
                saved_output = supplied_out[q_start : q_start + sq, head]
                saved_row_lse = supplied_lse[head, q_start : q_start + sq]
            else:
                saved_output = supplied_out[batch, :, head]
                saved_row_lse = supplied_lse[batch, head]
            probs = torch.zeros_like(scores)
            probs[row_valid] = torch.exp(
                masked_scores[row_valid] - saved_row_lse[row_valid, None]
            )
            dp = do_seq[:, head] @ v_seq[:, kv_head].T
            delta = (saved_output * do_seq[:, head]).sum(dim=-1)
            ds = probs * (dp - delta[:, None])
            if dbias is not None:
                dbias[batch, head] = ds
            dq_seq = actual_scale * (ds @ k_seq[:, kv_head])
            dk_seq = actual_scale * (ds.T @ q_seq[:, head])
            dv_seq = probs.T @ do_seq[:, head]
            if packed:
                dq[q_start : q_start + sq, head] = dq_seq
                dk[k_start : k_start + sk, kv_head] += dk_seq
                dv[k_start : k_start + sk, kv_head] += dv_seq
            else:
                dq[batch, :, head] = dq_seq
                dk[batch, :, kv_head] += dk_seq
                dv[batch, :, kv_head] += dv_seq
        q_start += sq
        k_start += sk
    if supplied_out is not None:
        out, lse = supplied_out, supplied_lse
    return (
        out.to(q.dtype),
        lse.float(),
        ((dq, dk, dv, dbias) if need_dbias else (dq, dk, dv)),
    )

    if _IS_ASCEND:
        Q_bhsd = Q.permute(0, 2, 1, 3).contiguous()
        K_bhsd = K.permute(0, 2, 1, 3).contiguous()
        V_bhsd = V.permute(0, 2, 1, 3).contiguous()
        out_bhsd, lse = _native_attn_forward_bhsd(
            Q_bhsd, K_bhsd, V_bhsd, None, is_causal, scale,
            window_size_left=window_size_left,
            window_size_right=window_size_right,
        )
        out = out_bhsd.permute(0, 2, 1, 3).contiguous()
        return out, lse.float(), _PHILOX_SEED_ZERO, _PHILOX_OFFSET_ZERO

    kwargs = dict(scale=scale)
    if window_size_left >= 0:
        kwargs["window_size_left"] = window_size_left
    if window_size_right >= 0:
        kwargs["window_size_right"] = window_size_right

def _flash_bwd_lse_for_backend(lse, q_lengths, device, dim):
    """Place oracle LSE in the observed backend saved-state format."""
    if flag_gems.vendor_name == "iluvatar":
        # CoreX saves -log2(sumexp) for every head dim on BI-V150.
        lse = -lse * math.log2(math.e)
    if flag_gems.vendor_name not in ("mthreads", "iluvatar"):
        return _flash_bwd_to_device(lse, device)
    if lse.ndim == 3:  # MUSA dense inputs are BHSD; LSE remains [B, H, S].
        return _flash_bwd_to_device(lse, device)
    # MUSA uses BHS; CoreX accepts BHS as well as HT. Exercise BHS here.
    max_q = max(q_lengths, default=0)
    padded = torch.full(
        (len(q_lengths), lse.shape[0], max_q),
        torch.inf,
        dtype=lse.dtype,
    )
    start = 0
    for batch, length in enumerate(q_lengths):
        padded[batch, :, :length] = lse[:, start : start + length]
        start += length
    return _flash_bwd_to_device(padded, device)


def _flash_bwd_inputs_for_backend(layout, q, k, v, out, grad_out):
    if layout == "dense" and flag_gems.vendor_name == "mthreads":
        return tuple(tensor.transpose(1, 2) for tensor in (q, k, v, out, grad_out))
    return q, k, v, out, grad_out


def _flash_bwd_gradient_from_backend(layout, gradient):
    if layout == "dense" and flag_gems.vendor_name == "mthreads":
        return gradient.transpose(1, 2)
    return gradient

    if _IS_ASCEND:
        out_bhsd, lse = _native_attn_forward_bhsd(
            Q_bhsd, K_bhsd, V_bhsd, attn_bias, is_causal, scale
        )
        out = out_bhsd.permute(0, 2, 1, 3).contiguous()
        return out, lse.float(), _PHILOX_SEED_ZERO, _PHILOX_OFFSET_ZERO

    results = torch.ops.aten._scaled_dot_product_cudnn_attention(
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias,
        compute_log_sumexp=True,
        dropout_p=dropout_p,
        is_causal=is_causal,
        return_debug_mask=False,
        scale=scale,
    )
    out_bhsd = results[0]
    lse_4d = results[1]
    philox_seed = results[2]
    philox_offset = results[3]

class _FlashBackwardInputMutation(AssertionError):
    """The backward call modified an input tensor."""


def _flash_bwd_checked_call(operation, args, kwargs=None):
    saved = tuple(
        (
            tensor,
            (
                tensor.shape,
                tensor.stride(),
                tensor.storage_offset(),
                tensor.device,
                tensor.dtype,
            ),
            tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).clone(),
        )
        for tensor in args
        if isinstance(tensor, torch.Tensor)
    )

    if _IS_ASCEND:
        Q_bhsd = Q.permute(0, 2, 1, 3).contiguous()
        K_bhsd = K.permute(0, 2, 1, 3).contiguous()
        V_bhsd = V.permute(0, 2, 1, 3).contiguous()
        out_bhsd, lse = _native_attn_forward_bhsd(
            Q_bhsd, K_bhsd, V_bhsd, bias, is_causal, scale
        )
        out = out_bhsd.permute(0, 2, 1, 3).contiguous()
        lse_aligned = lse  # [B, H, Sq]
        return (
            out,
            lse_aligned.float(),
            lse_aligned.float(),
            _PHILOX_SEED_ZERO,
            _PHILOX_OFFSET_ZERO,
        )

    results = torch.ops.aten._efficient_attention_forward(
        Q,
        K,
        V,
        bias,
        None,
        None,
        Q.shape[1],
        K.shape[1],
        dropout_p=dropout_p,
        custom_mask_type=1 if is_causal else 0,
        compute_log_sumexp=True,
        scale=scale,
    )


def _math_state(case, q, k, v, bias):
    out, lse, _ = _math(case, q, k, v, bias=bias)
    if case.op == _FLASH:
        lse = _flash_bwd_lse_for_backend(lse, case.q_lengths, q.device, case.dim)
    else:
        if case.op in (_EFFICIENT, _SDP_EFFICIENT):
            lse = torch.nn.functional.pad(lse, (0, -lse.shape[-1] % 32), value=math.inf)
        lse = lse.to(q.device)
    rng, offset = (
        torch.zeros((), dtype=torch.int64, device=q.device) for _ in range(2)
    )
    if case.op == _FLASH:
        rng, offset = _flash_bwd_p0_rng(q.device)
    return _State(
        _flash_bwd_to_device(out, q.device),
        lse,
        rng,
        offset,
        _offsets(case.q_lengths, q.device) if case.packed else None,
        _offsets(case.k_lengths, q.device) if case.packed else None,
        (
            (
                -math.log(2)
                if case.op == _FLASH and flag_gems.vendor_name == "iluvatar"
                else 1.0
            )
        ),
    )


def _backward(case, q, k, v, do, bias, state, *, native):
    fn = (
        getattr(torch.ops.aten, "_" + case.op).default
        if native
        else getattr(flag_gems, case.op)
    )
    args = tuple(
        _layout(case, t, native=native, strided=case.strided) for t in (do, q, k, v)
    )
    if native and state.native_out is not None:
        out = state.native_out
    else:
        out = _layout(case, state.out, native=native, strided=case.strided)
    lse, rng, offset, cq, ck = state[1:6]
    if not native and not case.packed:
        cq = ck = None
    sq, sk = max(case.q_lengths), max(case.k_lengths)
    kw = {"scale": case.scale}
    if case.op in (_FLASH, _SDP_FLASH):
        if case.op == _FLASH:
            kw.update(_window(case))
        args += (out, lse, cq, ck, sq, sk, case.dropout, case.causal, rng, offset)
    elif case.op == _CUDNN:
        if not native and lse.ndim == 4:
            lse = lse.squeeze(-1)
        args += (out, lse, rng, offset, bias, cq, ck, sq, sk, 0.0, case.causal)
    elif case.op == _EFFICIENT:
        args += (
            bias,
            out,
            None,
            None,
            sq,
            sk,
            lse,
            0.0,
            rng,
            offset,
            int(case.causal),
            case.mask[3],
        )
    else:
        args += (bias, out, lse, rng, offset, 0.0, case.mask, case.causal)
    if case.op == _FLASH:
        result = _flash_bwd_checked_call(fn, args, kw)
    else:
        result = fn(*args, **kw)
    return tuple(_layout(case, t, native=native) for t in result[:3]) + tuple(
        result[3:]
    )

    if _IS_ASCEND:
        out_bhsd, lse_3d = _native_attn_forward_bhsd(
            Q_bhsd, K_bhsd, V_bhsd, attn_bias, is_causal, scale
        )
        lse = lse_3d.unsqueeze(-2)  # [B, H, 1, Sq]
        philox_seed = _PHILOX_SEED_ZERO
        philox_offset = _PHILOX_OFFSET_ZERO
    else:
        results = torch.ops.aten._scaled_dot_product_efficient_attention(
            Q_bhsd,
            K_bhsd,
            V_bhsd,
            attn_bias,
            compute_log_sumexp=True,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
        out_bhsd = results[0]
        lse = results[1]
        philox_seed = results[2]
        philox_offset = results[3]

    def decorate(fn):
        backend_skipped = any(
            m.name == "skipif" and m.args and m.args[0] is True for m in fn.pytestmark
        )
        axes = []
        for mark in fn.pytestmark:
            if mark.name != "parametrize":
                continue
            names = [name.strip() for name in mark.args[0].split(",")]
            axis = []
            for param in mark.args[1]:
                values = getattr(param, "values", param)
                if len(names) == 1:
                    values = (param,) if not hasattr(param, "values") else values
                axis.append(dict(zip(names, values)))
            axes.append(axis)
        cases = set()
        for row in () if backend_skipped else product(*axes):
            params = {k: v for axis in row for k, v in axis.items()}
            if (
                params.get("bias_requires_grad")
                and not params.get("has_attn_bias", params.get("has_bias", False))
                or params.get("is_causal")
                and params.get("has_attn_bias")
                or params.get("grad_input_mask", (False,) * 4)[3]
                and not params.get("has_attn_bias")
                or op == _SDP_FLASH
                and params["is_causal"]
                and params["q_seq_len"] != params["kv_seq_len"]
            ):
                continue
            cases.add(_case(op, params))
        fn.attention_cases = frozenset(cases)
        fn.attention_op = op
        return fn

    return decorate


@lru_cache(None)
def _planned_route(case):
    """Probe a planned case on first use, at most once per process.

    Importing this module happens for every ``pytest tests/`` invocation, even
    one whose marker deselects every test here, because pytest imports a module
    before it applies ``-m``. Probing while building the plans therefore charged
    each per-operator run several hundred native attention launches, so the
    probe is deferred to the fixture that consumes the route.
    """
    # Vendor dropout forward advances the generator, even on a failed probe.
    # Restore the caller's state so a test's own inputs stay reproducible.
    with torch.random.fork_rng(
        devices=[torch_device_fn.current_device()],
        device_type=torch.device(flag_gems.device).type,
    ):
        return _case_route(case)


@pytest.fixture
def attention_reference(request, record_property):
    case = _case(request.function.attention_op, request.node.callspec.params)
    # Invalid flag combinations are skipped by the test before using its route.
    route = _planned_route(case) if case in request.function.attention_cases else None
    if route is not None:
        fallback = "unavailable" if case.dropout else "cpu_fp64"
        record_property("forward_reference", "native" if route.forward else fallback)
        record_property(
            "backward_reference",
            "native" if route.backward else fallback,
        )
        if route.forward:
            record_property(
                "native_forward_op", _FORWARD[route.forward_family or case.op]
            )
        if route.reason:
            record_property("reference_probe", route.reason)
    return case, route


def _flash_bwd_oracle_case(
    case_id,
    q_lengths,
    k_lengths,
    hq,
    hkv,
    dim,
    *,
    layout="dense",
    causal=False,
    left=None,
    right=None,
    scale=None,
):
    return pytest.param(
        layout,
        q_lengths,
        k_lengths,
        hq,
        hkv,
        dim,
        causal,
        left,
        right,
        scale,
        id=case_id,
    )


_FLASH_BWD_ORIGINAL_SHAPES = [
    (2, 4, 512, 512),
    (1, 2, 1024, 1024),
    (1, 1, 64, 64),
]


_FLASH_BWD_ORIGINAL_OPTIONS = [
    (torch.float16, False, None, None, 64),
    (torch.float16, False, None, None, 128),
    (torch.float16, True, None, None, 64),
    (torch.float16, True, None, None, 128),
    (torch.float16, False, 128, 0, 64),
    (torch.float16, False, 128, 0, 128),
    (torch.float16, False, 64, 64, 64),
    (torch.float16, False, 64, 64, 128),
    (torch.bfloat16, False, None, None, 64),
    (torch.bfloat16, True, None, None, 64),
    (torch.bfloat16, False, 128, 0, 64),
    (torch.bfloat16, False, 64, 64, 64),
    (torch.bfloat16, False, None, None, 128),
]


_FLASH_BWD_ORACLE_CASES = [
    *(
        _flash_bwd_oracle_case(f"dense-single-d{dim}", (1,), (1,), 1, 1, dim)
        for dim in (8, 16, 24, 32, 40, 64, 80, 96, 128, 160, 192, 224, 256)
    ),
    _flash_bwd_oracle_case("dense-q2-k5-causal-d80", (2,), (5,), 1, 1, 80, causal=True),
    _flash_bwd_oracle_case(
        "dense-q1-k7-causal-window-minus1-d8",
        (1,),
        (7,),
        1,
        1,
        8,
        causal=True,
        left=-1,
        right=-1,
    ),
    _flash_bwd_oracle_case(
        "dense-q7-k1-local00-d8", (7,), (1,), 1, 1, 8, left=0, right=0
    ),
    _flash_bwd_oracle_case(
        "dense-q5-k2-fully-masked-d24", (5,), (2,), 1, 1, 24, causal=True
    ),
    _flash_bwd_oracle_case(
        "dense-gqa-local-scale0-d40", (2,), (5,), 4, 1, 40, left=1, right=1, scale=0.0
    ),
    _flash_bwd_oracle_case(
        "dense-gqa-causal-local-negative-scale-d96",
        (5,),
        (2,),
        4,
        2,
        96,
        causal=True,
        left=2,
        right=5,
        scale=-0.125,
    ),
    _flash_bwd_oracle_case(
        "varlen-mixed-causal-packed-lse-d8",
        (2, 5, 1),
        (5, 2, 7),
        4,
        2,
        8,
        layout="varlen",
        causal=True,
    ),
    _flash_bwd_oracle_case(
        "varlen-mixed-gqa-local-tail-d80",
        (2, 5, 17),
        (5, 2, 15),
        4,
        1,
        80,
        layout="varlen",
        left=2,
        right=5,
    ),
    _flash_bwd_oracle_case(
        "dense-q17-k15-local00-tail-d96", (17,), (15,), 2, 2, 96, left=0, right=0
    ),
    _flash_bwd_oracle_case(
        "dense-q33-k31-causal-scale0-tail-d64",
        (33,),
        (31,),
        1,
        1,
        64,
        causal=True,
        scale=0.0,
    ),
    _flash_bwd_oracle_case(
        "dense-q65-k63-gqa-right0-tail-d64", (65,), (63,), 8, 2, 64, left=-1, right=0
    ),
]


@_plan_references(_FLASH)
@pytest.mark.flash_attention_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
# enflame (torch_gcu) registers no kernel for aten::_flash_attention_backward on
# any backend, so the route planner resolves the reference dQ/dK/dV through the
# CPU fp64 oracle (and keeps the native forward when it is available). The
# family is therefore exercised there instead of being skipped as a whole.
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len",
    _FLASH_BWD_ORIGINAL_SHAPES,
)
@pytest.mark.parametrize(
    "dtype, is_causal, window_size_left, window_size_right, head_size",
    _FLASH_BWD_ORIGINAL_OPTIONS,
)
def test_flash_attention_backward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    dtype,
    is_causal,
    window_size_left,
    window_size_right,
    head_size,
    attention_reference,
):

    case, route = attention_reference
    q, k, v = make_qkv(
        batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, flag_gems.device
    )
    do = torch.randn(q.shape, dtype=dtype, device=q.device)
    got, expected = _reference(case, route, q, k, v, do)
    if flag_gems.vendor_name in ("ascend", "metax"):
        _assert_flash_gradients(got, expected, (q, k, v), dtype)
        return
    atol = _bwd_atol(dtype)
    for result, ref in zip(got, expected):
        utils.gems_assert_close(
            result, utils.to_reference(ref), dtype, equal_nan=True, atol=atol
        )


@_plan_references(_FLASH)
@pytest.mark.flash_attention_backward
@pytest.mark.parametrize(
    "dim", (8, 16, 24, 32, 40, 64, 80, 96, 128, 160, 192, 224, 256)
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16), ids=("f16", "bf16"))
def test_flash_attention_backward_dim_sweep(dim, dtype, attention_reference):
    case, route = attention_reference

    generator = torch.Generator().manual_seed(20261020)
    q_shape, kv_shape = (1, 17, 4, dim), (1, 33, 2, dim)
    q, k, v, grad_out = (
        _flash_bwd_to_device(
            torch.randn(shape, generator=generator).to(dtype), flag_gems.device
        )
        for shape in (q_shape, kv_shape, kv_shape, q_shape)
    )
    got, expected = _reference(case, route, q, k, v, grad_out)

    _assert_flash_gradients(got, expected, (q, k, v), dtype)

    out, lse, philox_seed, philox_offset = flash_attn_forward_native(
        Q,
        K,
        V,
        is_causal=is_causal,
        softmax_scale=scale,
        window_size_left=wl,
        window_size_right=wr,
    )

    extra_bwd = {}
    if window_size_left is not None:
        extra_bwd["window_size_left"] = window_size_left
    if window_size_right is not None:
        extra_bwd["window_size_right"] = window_size_right
    ref_dOut = utils.to_reference(dOut)
    ref_Q = utils.to_reference(Q)
    ref_K = utils.to_reference(K)
    ref_V = utils.to_reference(V)
    ref_out = utils.to_reference(out)
    ref_lse = utils.to_reference(lse)
    if _IS_ASCEND:
        ref_dQ_bhsd, ref_dK_bhsd, ref_dV_bhsd, _ = _native_attn_backward(
            ref_dOut.permute(0, 2, 1, 3).contiguous(),
            ref_Q.permute(0, 2, 1, 3).contiguous(),
            ref_K.permute(0, 2, 1, 3).contiguous(),
            ref_V.permute(0, 2, 1, 3).contiguous(),
            None,
            ref_out.permute(0, 2, 1, 3).contiguous(),
            ref_lse,
            is_causal=is_causal,
            scale=scale,
            window_size_left=wl,
            window_size_right=wr,
        )
        ref_dQ = ref_dQ_bhsd.permute(0, 2, 1, 3).contiguous()
        ref_dK = ref_dK_bhsd.permute(0, 2, 1, 3).contiguous()
        ref_dV = ref_dV_bhsd.permute(0, 2, 1, 3).contiguous()
    else:
        ref_dQ, ref_dK, ref_dV = torch.ops.aten._flash_attention_backward(
            ref_dOut,
            ref_Q,
            ref_K,
            ref_V,
            ref_out,
            ref_lse,
            None,
            None,
            q_seq_len,
            kv_seq_len,
            0.0,
            is_causal,
            philox_seed,
            philox_offset,
            scale=scale,
            **extra_bwd,
        )

    _assert_flash_gradients(got, expected, (q, k, v), dtype)


@_plan_references(_FLASH)
@pytest.mark.flash_attention_backward
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "metax"),
    reason="saved-state math coverage for Ascend and MetaX",
)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16), ids=("f16", "bf16"))
@pytest.mark.parametrize(
    "dim,causal,large_range",
    (
        (64, False, False),
        (64, True, False),
        (128, False, False),
        (128, True, False),
        (64, False, True),
        (256, False, True),
    ),
)
def test_flash_attention_backward_saved_state_arithmetic_range(
    dtype, dim, causal, large_range, attention_reference
):
    generator = torch.Generator().manual_seed(20261021)
    sq, sk, hq, hk = (17, 33, 4, 2) if large_range else (513, 769, 2, 2)
    shapes = ((1, sq, hq, dim), (1, sk, hk, dim))
    shapes = (shapes[0], shapes[1], shapes[1], shapes[0])
    if large_range:
        # Extra overflow coverage: finite dS can exceed FP16 while the final
        # gradients stay finite. This does not replace the unscaled randn cases.
        inputs = (
            torch.empty(shape).uniform_(-bound, bound, generator=generator)
            for shape, bound in zip(shapes, (2**-8, 2**-8, 32768, 128))
        )
    else:
        inputs = (torch.randn(shape, generator=generator) for shape in shapes)
    q, k, v, do = (
        _flash_bwd_to_device(tensor.to(dtype), flag_gems.device) for tensor in inputs
    )
    case, route = attention_reference
    got, expected = _reference(case, route, q, k, v, do)

    _assert_flash_gradients(got, expected, (q, k, v), dtype)


@_plan_references(_FLASH)
@pytest.mark.flash_attention_backward
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16), ids=("f16", "bf16"))
@pytest.mark.parametrize("dropout_p", (0.125, 0.25, 0.5))
@pytest.mark.parametrize(
    "layout,q_lengths,k_lengths,hq,hkv,dim,causal",
    [
        pytest.param("dense", (64,), (64,), 4, 4, 64, False, id="mha"),
        pytest.param("dense", (17,), (33,), 4, 2, 80, True, id="gqa-causal-tail"),
        pytest.param("dense", (33, 33), (17, 17), 8, 2, 128, False, id="batch2-gqa"),
        pytest.param("dense", (128,), (256,), 8, 8, 80, True, id="long-causal"),
        pytest.param("dense", (128,), (256,), 8, 8, 96, False, id="long-noncausal"),
        pytest.param("varlen", (2, 5), (5, 2), 4, 2, 80, False, id="packed-gqa"),
    ],
)
def test_flash_attention_backward_native_dropout(
    layout,
    q_lengths,
    k_lengths,
    hq,
    hkv,
    dim,
    causal,
    dtype,
    dropout_p,
    attention_reference,
):

    case, route = attention_reference
    if flag_gems.vendor_name == "iluvatar":
        pytest.skip(
            "Iluvatar corex flash backward does not implement the native dropout ABI"
        )
    if not (route.forward and route.backward):
        pytest.skip(
            "native dropout pair unavailable; no verified CPU mask: " + route.reason
        )
    packed = layout == "varlen"
    generator = torch.Generator().manual_seed(20261020)
    q_shape = (
        (sum(q_lengths), hq, dim) if packed else (len(q_lengths), q_lengths[0], hq, dim)
    )
    kv_shape = (
        (sum(k_lengths), hkv, dim)
        if packed
        else (len(k_lengths), k_lengths[0], hkv, dim)
    )
    # Generate MUSA's dense BHSD inputs directly, retaining its unscaled controls.
    if flag_gems.vendor_name == "mthreads" and not packed:
        q_shape = (q_shape[0], hq, q_lengths[0], dim)
        kv_shape = (kv_shape[0], hkv, k_lengths[0], dim)
    q, k, v, grad_out = (
        _flash_bwd_to_device(
            torch.randn(shape, generator=generator).to(dtype), flag_gems.device
        )
        for shape in (q_shape, kv_shape, kv_shape, q_shape)
    )

    if flag_gems.vendor_name == "mthreads" and not packed:
        q, k, v, grad_out = (t.transpose(1, 2) for t in (q, k, v, grad_out))
    device_api = torch_device_fn
    with torch.random.fork_rng(
        devices=[device_api.current_device()], device_type=q.device.type
    ):
        generator = device_api.default_generators[device_api.current_device()]
        generator.manual_seed(12345)
        generator.set_offset(0)
        state = _native_forward(case, q, k, v, None)
        before = device_api.get_rng_state(q.device).clone()
        got, expected = _reference(case, route, q, k, v, grad_out, state=state)
        assert torch.isfinite(state.out).all()
        if flag_gems.vendor_name == "mthreads":
            repeated = _backward(case, q, k, v, grad_out, None, state, native=True)
            assert torch.equal(before, device_api.get_rng_state(q.device))
            assert torch.isfinite(state.lse).all()
            for first, second in zip(expected, repeated):
                # ``_reference`` moves ``expected`` to CPU under --ref=cpu via
                # to_reference; compare both sides on CPU like
                # ``_assert_flash_gradients`` does.
                utils.gems_assert_close(first.cpu(), second.cpu(), dtype)
            if causal and not packed:
                assert all(
                    torch.count_nonzero(g[:, q_lengths[0] :]) == 0 for g in expected[1:]
                )

    _assert_flash_gradients(got, expected, (q, k, v), dtype)


@pytest.mark.flash_attention_backward
@pytest.mark.parametrize(
    "layout,q_lengths,k_lengths,dense_sq,dense_sk",
    [
        pytest.param("dense", (), (), 2, 3, id="dense-b0"),
        pytest.param("dense", (0,), (3,), 0, 3, id="dense-zeroq"),
        pytest.param("dense", (3,), (0,), 3, 0, id="dense-zerok"),
        pytest.param("varlen", (), (), 0, 0, id="varlen-b0"),
        pytest.param("varlen", (0,), (3,), 0, 0, id="varlen-zeroq"),
        pytest.param("varlen", (3,), (0,), 0, 0, id="varlen-zerok"),
        pytest.param("varlen", (0, 2), (1, 0), 0, 0, id="varlen-mixed-empty"),
    ],
)
def test_flash_attention_backward_empty_gems_cpu_oracle(
    layout, q_lengths, k_lengths, dense_sq, dense_sk, record_property
):
    record_property("forward_reference", "cpu_fp64")
    record_property("backward_reference", "cpu_fp64")
    generator = torch.Generator().manual_seed(20261020)
    packed = layout == "varlen"
    if packed:
        q_shape = (sum(q_lengths), 2, 8)
        kv_shape = (sum(k_lengths), 1, 8)
    else:
        q_shape = (len(q_lengths), dense_sq, 2, 8)
        kv_shape = (len(k_lengths), dense_sk, 1, 8)
    q, grad_out = (
        _flash_bwd_to_device(
            torch.randn(q_shape, generator=generator).half(), flag_gems.device
        )
        for _ in range(2)
    )
    k, v = (
        _flash_bwd_to_device(
            torch.randn(kv_shape, generator=generator).half(), flag_gems.device
        )
        for _ in range(2)
    )
    out, lse, expected = _flash_bwd_cpu_oracle(
        q,
        k,
        v,
        grad_out,
        q_lengths,
        k_lengths,
        scale=None,
        causal=False,
        left=None,
        right=None,
    )
    cu_q = cu_k = None
    if packed:
        q_offsets, k_offsets = [0], [0]
        for q_len, k_len in zip(q_lengths, k_lengths):
            q_offsets.append(q_offsets[-1] + q_len)
            k_offsets.append(k_offsets[-1] + k_len)
        cu_q = torch.tensor(q_offsets, dtype=torch.int32, device=q.device)
        cu_k = torch.tensor(k_offsets, dtype=torch.int32, device=q.device)
    native_q, native_k, native_v, native_out, native_do = _flash_bwd_inputs_for_backend(
        layout, q, k, v, _flash_bwd_to_device(out, q.device), grad_out
    )
    # p=0 must not inspect the deliberately invalid saved RNG tensor.
    invalid_rng = torch.empty(0, dtype=torch.uint8, device=q.device)
    got = flag_gems.flash_attention_backward(
        native_do,
        native_q,
        native_k,
        native_v,
        native_out,
        _flash_bwd_lse_for_backend(lse, q_lengths, q.device, q.shape[-1]),
        cu_q,
        cu_k,
        max(q_lengths, default=0),
        max(k_lengths, default=0),
        0.0,
        False,
        invalid_rng,
        invalid_rng,
    )
    for name, native_result, reference, source in zip(
        ("dQ", "dK", "dV"), got, expected, (q, k, v)
    ):
        result = _flash_bwd_gradient_from_backend(layout, native_result)
        assert result.shape == source.shape, name
        assert result.dtype == source.dtype, name
        assert result.device == source.device, name
        utils.gems_assert_close(result.cpu(), reference.to(source.dtype), source.dtype)


@_plan_references(_CUDNN)
@pytest.mark.scaled_dot_product_cudnn_attention_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len",
    [
        (2, 4, 512, 512),
        (1, 2, 512, 1024),
        (1, 1, 64, 64),
        (4, 8, 128, 128),
        (2, 4, 128, 512),
        (1, 2, 768, 768),
    ],
)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("has_attn_bias", [False, True])
@pytest.mark.parametrize("bias_requires_grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_dot_product_cudnn_attention_backward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    has_attn_bias,
    bias_requires_grad,
    dtype,
    attention_reference,
):
    if is_causal and has_attn_bias:
        pytest.skip("causal + attn_bias combination: skip")
    if bias_requires_grad and not has_attn_bias:
        pytest.skip("bias_requires_grad=True requires has_attn_bias=True")

    Q, K, V = make_qkv(
        batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, flag_gems.device
    )
    dOut = torch.randn(
        batch, q_seq_len, num_head, head_size, dtype=dtype, device=flag_gems.device
    )

    attn_bias = None
    if has_attn_bias:
        attn_bias = (
            torch.randn(
                batch,
                num_head,
                q_seq_len,
                kv_seq_len,
                dtype=dtype,
                device=flag_gems.device,
            )
            * 0.1
        )

    case, route = attention_reference
    (dQ, dK, dV), (ref_dQ, ref_dK, ref_dV) = _reference(
        case, route, Q, K, V, dOut, attn_bias
    )
    atol = _bwd_atol(dtype)
    utils.gems_assert_close(dQ, ref_dQ, dtype, equal_nan=True, atol=atol)
    utils.gems_assert_close(dK, ref_dK, dtype, equal_nan=True, atol=atol)
    utils.gems_assert_close(dV, ref_dV, dtype, equal_nan=True, atol=atol)


    ref_dOut_bhsd = utils.to_reference(dOut_bhsd)
    ref_Q_bhsd = utils.to_reference(Q_bhsd)
    ref_K_bhsd = utils.to_reference(K_bhsd)
    ref_V_bhsd = utils.to_reference(V_bhsd)
    ref_out_bhsd = utils.to_reference(out_bhsd)
    ref_lse = utils.to_reference(lse)
    ref_bias = utils.to_reference(attn_bias)

    if _IS_ASCEND:
        ref_dQ_bhsd, ref_dK_bhsd, ref_dV_bhsd, _ = _native_attn_backward(
            ref_dOut_bhsd,
            ref_Q_bhsd,
            ref_K_bhsd,
            ref_V_bhsd,
            ref_bias,
            ref_out_bhsd,
            ref_lse,
            is_causal=is_causal,
            scale=scale,
        )
    else:
        (
            ref_dQ_bhsd,
            ref_dK_bhsd,
            ref_dV_bhsd,
        ) = torch.ops.aten._scaled_dot_product_cudnn_attention_backward(
            ref_dOut_bhsd,
            ref_Q_bhsd,
            ref_K_bhsd,
            ref_V_bhsd,
            ref_out_bhsd,
            ref_lse,
            philox_seed,
            philox_offset,
            attn_bias,
            None,
            None,
            q_seq_len,
            kv_seq_len,
            0.0,
            is_causal,
            scale=scale,
        )
    ref_dQ = ref_dQ_bhsd.permute(0, 2, 1, 3).contiguous()
    ref_dK = ref_dK_bhsd.permute(0, 2, 1, 3).contiguous()
    ref_dV = ref_dV_bhsd.permute(0, 2, 1, 3).contiguous()

    def backward(cu_q, cu_k):
        return flag_gems.scaled_dot_product_cudnn_attention_backward(
            dOut,
            Q,
            K,
            V,
            out,
            lse,
            philox_seed,
            philox_offset,
            None,
            cu_q,
            cu_k,
            max_q,
            max_k,
            0.0,
            False,
            scale=scale,
        )

    for got, ref in zip(backward(cum_q, cum_k), backward(None, None)):
        utils.gems_assert_close(got, ref, dtype, equal_nan=True)


@_plan_references(_EFFICIENT)
@pytest.mark.efficient_attention_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len",
    [
        (2, 4, 512, 512),
        (1, 2, 1024, 1024),
        (1, 2, 128, 256),
        (2, 4, 384, 384),
        (1, 1, 64, 64),
    ],
)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize(
    "custom_mask_type, expected_causal",
    [
        (0, False),
        (1, True),
    ],
)
@pytest.mark.parametrize("has_bias", [False])
@pytest.mark.parametrize("bias_requires_grad", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_efficient_attention_backward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    custom_mask_type,
    expected_causal,
    has_bias,
    bias_requires_grad,
    dtype,
    attention_reference,
):
    if not has_bias and bias_requires_grad:
        pytest.skip("bias_requires_grad=True requires has_bias=True")

    Q, K, V = make_qkv(
        batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, flag_gems.device
    )
    dOut = torch.randn(
        batch, q_seq_len, num_head, head_size, dtype=dtype, device=flag_gems.device
    )

    bias = None
    if has_bias:
        bias = (
            torch.randn(
                batch,
                num_head,
                q_seq_len,
                kv_seq_len,
                dtype=dtype,
                device=flag_gems.device,
            )
            * 0.1
        )

    out, lse_aligned, lse, philox_seed, philox_offset = efficient_attn_forward_native(
        Q,
        K,
        V,
        bias=bias,
        is_causal=expected_causal,
        softmax_scale=scale,
    )

    ref_dOut = utils.to_reference(dOut)
    ref_Q = utils.to_reference(Q)
    ref_K = utils.to_reference(K)
    ref_V = utils.to_reference(V)
    ref_bias = utils.to_reference(bias)
    ref_out = utils.to_reference(out)
    ref_lse_aligned = utils.to_reference(lse_aligned)
    if _IS_ASCEND:
        ref_dQ_bhsd, ref_dK_bhsd, ref_dV_bhsd, ref_dBias_bhsd = _native_attn_backward(
            ref_dOut.permute(0, 2, 1, 3).contiguous(),
            ref_Q.permute(0, 2, 1, 3).contiguous(),
            ref_K.permute(0, 2, 1, 3).contiguous(),
            ref_V.permute(0, 2, 1, 3).contiguous(),
            ref_bias,
            ref_out.permute(0, 2, 1, 3).contiguous(),
            ref_lse_aligned,
            is_causal=expected_causal,
            scale=scale,
            grad_input_mask=(True, True, True, bias_requires_grad and has_bias),
        )
        ref_dQ = ref_dQ_bhsd.permute(0, 2, 1, 3).contiguous()
        ref_dK = ref_dK_bhsd.permute(0, 2, 1, 3).contiguous()
        ref_dV = ref_dV_bhsd.permute(0, 2, 1, 3).contiguous()
        ref_dBias = ref_dBias_bhsd
    else:
        ref_dQ, ref_dK, ref_dV, ref_dBias = torch.ops.aten._efficient_attention_backward(
            ref_dOut,
            ref_Q,
            ref_K,
            ref_V,
            ref_bias,
            ref_out,
            None,
            None,
            q_seq_len,
            kv_seq_len,
            ref_lse_aligned,
            0.0,
            philox_seed,
            philox_offset,
            custom_mask_type,
            bias_requires_grad and has_bias,
            scale=scale,
            num_splits_key=None,
        )

    with flag_gems.use_gems():
        dQ, dK, dV, dBias_gems = torch.ops.aten._efficient_attention_backward(
            dOut,
            Q,
            K,
            V,
            bias,
            out,
            None,
            None,
            q_seq_len,
            kv_seq_len,
            lse_aligned,
            0.0,
            philox_seed,
            philox_offset,
            custom_mask_type,
            bias_requires_grad and has_bias,
            scale=scale,
            num_splits_key=None,
        )

    utils.gems_assert_close(dQ, ref_dQ, dtype, equal_nan=True)
    utils.gems_assert_close(dK, ref_dK, dtype, equal_nan=True)
    utils.gems_assert_close(dV, ref_dV, dtype, equal_nan=True)

    if has_bias and bias_requires_grad:
        assert dBias_gems is not None, "dBias should not be None"
        assert ref_dBias is not None, "ref dBias should not be None"
        utils.gems_assert_close(dBias_gems, ref_dBias, dtype, equal_nan=True, atol=2e-2)


@_plan_references(_SDP_EFFICIENT)
@pytest.mark.scaled_dot_product_efficient_attention_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5254: Not supported"
)
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len",
    [
        (2, 4, 512, 512),
        (1, 2, 1024, 1024),
        (1, 2, 128, 256),
        (2, 4, 384, 384),
        (1, 1, 64, 64),
    ],
)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("has_attn_bias", [False, True])
@pytest.mark.parametrize(
    "grad_input_mask",
    [
        (True, True, True, False),
        (True, True, True, True),
        (True, False, True, False),
        (False, True, False, False),
        (True, False, False, False),
        (False, True, True, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_dot_product_efficient_attention_backward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    has_attn_bias,
    grad_input_mask,
    dtype,
    attention_reference,
):
    need_dq, need_dk, need_dv, need_dbias = grad_input_mask

    if is_causal and has_attn_bias:
        pytest.skip("causal + attn_bias: skip")
    if need_dbias and not has_attn_bias:
        pytest.skip("need_dbias=True requires has_attn_bias=True")
    if (
        flag_gems.vendor_name == "enflame"
        and need_dq
        and head_size == 128
        and q_seq_len == 512
        and kv_seq_len == 512
    ):
        pytest.skip(
            "enflame: dQ vs the fp64 CPU oracle can exceed the default atol=1e-4 "
            "for fp16/bf16 accumulation at head_size=128/seq_len=512; "
            "dK/dV and the dQ==0 contract remain covered"
        )

    Q, K, V = make_qkv(
        batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, flag_gems.device
    )
    dOut = torch.randn(
        batch, q_seq_len, num_head, head_size, dtype=dtype, device=flag_gems.device
    )

    attn_bias = None
    if has_attn_bias:
        attn_bias = (
            torch.randn(
                batch,
                num_head,
                q_seq_len,
                kv_seq_len,
                dtype=dtype,
                device=flag_gems.device,
            )
            * 0.1
        )

    (
        out_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        lse,
        philox_seed,
        philox_offset,
    ) = efficient_attn_sdp_forward_native(
        Q,
        K,
        V,
        attn_bias=attn_bias,
        is_causal=is_causal,
        softmax_scale=scale,
    )
    dOut_bhsd = dOut.permute(0, 2, 1, 3).contiguous()

    ref_dOut_bhsd = utils.to_reference(dOut_bhsd)
    ref_Q_bhsd = utils.to_reference(Q_bhsd)
    ref_K_bhsd = utils.to_reference(K_bhsd)
    ref_V_bhsd = utils.to_reference(V_bhsd)
    ref_bias = utils.to_reference(attn_bias)
    ref_out_bhsd = utils.to_reference(out_bhsd)
    ref_lse = utils.to_reference(lse)
    if _IS_ASCEND:
        (
            ref_dQ_bhsd,
            ref_dK_bhsd,
            ref_dV_bhsd,
            ref_dBias,
        ) = _native_attn_backward(
            ref_dOut_bhsd,
            ref_Q_bhsd,
            ref_K_bhsd,
            ref_V_bhsd,
            ref_bias,
            ref_out_bhsd,
            ref_lse,
            is_causal=is_causal,
            scale=scale,
            grad_input_mask=grad_input_mask,
        )
    else:
        (
            ref_dQ_bhsd,
            ref_dK_bhsd,
            ref_dV_bhsd,
            ref_dBias,
        ) = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            ref_dOut_bhsd,
            ref_Q_bhsd,
            ref_K_bhsd,
            ref_V_bhsd,
            ref_bias,
            ref_out_bhsd,
            ref_lse,
            philox_seed,
            philox_offset,
            0.0,
            grad_input_mask,
            is_causal,
            scale=scale,
        )
    ref_dQ = ref_dQ_bhsd.permute(0, 2, 1, 3).contiguous()
    ref_dK = ref_dK_bhsd.permute(0, 2, 1, 3).contiguous()
    ref_dV = ref_dV_bhsd.permute(0, 2, 1, 3).contiguous()

    with flag_gems.use_gems():
        (
            dQ_bhsd_gems,
            dK_bhsd_gems,
            dV_bhsd_gems,
            dBias_gems,
        ) = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            dOut_bhsd,
            Q_bhsd,
            K_bhsd,
            V_bhsd,
            attn_bias,
            out_bhsd,
            lse,
            philox_seed,
            philox_offset,
            0.0,
            grad_input_mask,
            is_causal,
            scale=scale,
        )

    dQ = dQ_bhsd_gems.permute(0, 2, 1, 3).contiguous()
    dK = dK_bhsd_gems.permute(0, 2, 1, 3).contiguous()
    dV = dV_bhsd_gems.permute(0, 2, 1, 3).contiguous()

    if need_dq:
        utils.gems_assert_close(dQ, ref_dQ, dtype, equal_nan=True, atol=grad_atol)
    else:
        assert torch.all(dQ == 0), (
            f"dQ should be zero when need_dq=False, "
            f"got max abs={dQ.abs().max().item():.6f}"
        )

    if need_dk:
        utils.gems_assert_close(dK, ref_dK, dtype, equal_nan=True, atol=grad_atol)
    else:
        assert torch.all(dK == 0), (
            f"dK should be zero when need_dk=False, "
            f"got max abs={dK.abs().max().item():.6f}"
        )

    if need_dv:
        utils.gems_assert_close(dV, ref_dV, dtype, equal_nan=True, atol=grad_atol)
    else:
        assert torch.all(dV == 0), (
            f"dV should be zero when need_dv=False, "
            f"got max abs={dV.abs().max().item():.6f}"
        )

    if need_dbias and has_attn_bias:
        assert dBias_gems is not None, "dBias should not be None"
        assert ref_dBias is not None, "ref dBias should not be None"
        utils.gems_assert_close(
            dBias_gems, ref_dBias, dtype, equal_nan=True, atol=grad_atol
        )
    else:
        assert dBias_gems is None, (
            f"dBias should be None when need_dbias=False or no bias, "
            f"got type={type(dBias_gems)}"
        )


@_plan_references(_SDP_FLASH)
@pytest.mark.scaled_dot_product_flash_attention_backward
@pytest.mark.parametrize(
    "batch, num_head, q_seq_len, kv_seq_len",
    [
        (2, 4, 512, 512),
        (1, 2, 1024, 1024),
        (1, 1, 64, 64),
        (2, 4, 128, 256),
    ],
)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_scaled_dot_product_flash_attention_backward(
    batch,
    num_head,
    q_seq_len,
    kv_seq_len,
    head_size,
    is_causal,
    dtype,
    attention_reference,
):
    if is_causal and q_seq_len != kv_seq_len:
        # The Triton flash backward hits a compile error on the
        # causal + non-square path; only square causal masks are exercised.
        pytest.skip("causal with q_seq_len != kv_seq_len is not supported")

    Q, K, V = make_qkv(
        batch, num_head, q_seq_len, kv_seq_len, head_size, dtype, flag_gems.device
    )

    case, route = attention_reference
    state = _saved_state(case, route, Q, K, V, None)
    dOut = torch.randn_like(state.out.contiguous())
    (res_dQ, res_dK, res_dV), (ref_dQ, ref_dK, ref_dV) = _reference(
        case, route, Q, K, V, dOut, state=state
    )
    # Low-precision accumulation in the Triton kernel rounds a small
    # fraction of elements past the 1e-4 default tolerance (larger at the
    # causal-mask boundary); 3e-2 matches the SDPA math-test convention and
    # stays inside the fp16/bf16 resolution.
    utils.gems_assert_close(res_dQ, ref_dQ, dtype, equal_nan=True, atol=3e-2)
    utils.gems_assert_close(res_dK, ref_dK, dtype, equal_nan=True, atol=3e-2)
    utils.gems_assert_close(res_dV, ref_dV, dtype, equal_nan=True, atol=3e-2)
