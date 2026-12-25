"""Experimental Ascend GDN adapters for the Qwen3.8 model path."""

import os

import torch
import torch.nn.functional as F
from vllm_ascend.utils import enable_custom_op

if not enable_custom_op():
    raise RuntimeError("vLLM-Ascend custom kernels were not loaded")

_library = torch.library.Library("infini_ascend_gdn", "DEF")
_library.define(
    "causal_conv(Tensor x, Tensor w, Tensor(a!) state, Tensor? bias, Tensor offsets, "
    "Tensor initial, Tensor final, Tensor(b!) out) -> ()"
)
_library.define(
    "gating(Tensor a_log, Tensor a, Tensor b, Tensor bias, float beta, float threshold, "
    "Tensor(a!) g, Tensor(b!) out_beta) -> ()"
)
_library.define(
    "delta(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, "
    "Tensor? offsets, Tensor initial, Tensor final, Tensor(b!) out, bool normalize) -> ()"
)

_library.define(
    "mrope(Tensor q, Tensor k, Tensor cos, Tensor sin, Tensor positions, int head, "
    "int rotary, int section_t, int section_h, int section_w, bool interleaved, "
    "Tensor(a!) q_out, Tensor(b!) k_out) -> ()"
)


def _initial_state(state, slots):
    slots = slots.long()
    selected = state.index_select(0, slots.clamp_min(0))
    mask = (slots < 0).view((-1,) + (1,) * (selected.ndim - 1))
    return selected.masked_fill(mask, 0)


def _write_state(state, slots, values):
    slots = slots.long()
    valid = slots >= 0
    state.index_copy_(0, slots[valid], values[valid].to(state.dtype))


def _causal_conv(x, w, state, bias, offsets, initial, final, out):
    history = _initial_state(state, initial).transpose(1, 2).contiguous()
    count = initial.numel()
    slots = torch.arange(count, dtype=torch.int32, device=x.device)
    sequence = x.squeeze(0).contiguous()
    weight = w.squeeze(1).transpose(0, 1).contiguous()
    unit_offsets = torch.arange(count + 1, dtype=torch.int32, device=x.device)
    if sequence.shape[0] == count and torch.equal(offsets.int(), unit_offsets):
        window = torch.cat((history, sequence.unsqueeze(1)), dim=1)
        result = (window.float() * weight.float()).sum(dim=1)
        if bias is not None:
            result = result + bias.float()
        history = window[:, 1:, :]
    else:
        result = torch.empty_like(sequence)
        torch.ops._C_ascend.npu_causal_conv1d_custom(
            result,
            sequence,
            weight,
            history,
            bias,
            offsets.int(),
            slots,
            (initial >= 0).int(),
            None,
            0,
            -1,
            0,
        )
    out.copy_(result.unsqueeze(0))
    _write_state(state, final, history.transpose(1, 2))


def _gating(a_log, a, b, bias, beta, threshold, g, out_beta):
    g.copy_(
        -a_log.float().exp() * F.softplus(a.float() + bias.float(), beta, threshold)
    )
    out_beta.copy_(b.float().sigmoid())


def _normalize(x):
    return x * (x.square().sum(-1, keepdim=True) + 1e-6).rsqrt()


def _delta_reference(q, k, v, g, beta, state, offsets, initial, final, out, normalize):
    # This FP32 reference computes on the NPU. Only packed-sequence boundaries
    # are copied to the host. Both routes preserve the same state-slot contract.
    q_flat = q.reshape(-1, *q.shape[-2:]).float()
    k_flat = k.reshape_as(q_flat).float()
    v_flat = v.reshape(-1, *v.shape[-2:]).float()
    g_flat = g.reshape(-1, g.shape[-1]).float().exp()
    beta_flat = beta.reshape_as(g_flat).float()
    if normalize:
        q_flat, k_flat = _normalize(q_flat), _normalize(k_flat)
    q_flat = q_flat * k.shape[-1] ** -0.5
    group = v.shape[-2] // q.shape[-2]
    q_flat = q_flat.repeat_interleave(group, dim=1)
    k_flat = k_flat.repeat_interleave(group, dim=1)
    history = _initial_state(state, initial).float()
    result = torch.zeros_like(v_flat)
    if offsets is None:
        state_fp32 = history * g_flat[:, :, None, None]
        key = k_flat.unsqueeze(-2)
        delta = (v_flat - (state_fp32 * key).sum(-1)) * beta_flat.unsqueeze(-1)
        state_fp32 = state_fp32 + delta.unsqueeze(-1) * key
        result = (state_fp32 * q_flat.unsqueeze(-2)).sum(-1)
        _write_state(state, final, state_fp32)
    else:
        boundaries = offsets.cpu().tolist()
        for request, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
            state_fp32 = history[request]
            for token in range(begin, end):
                key = k_flat[token].unsqueeze(-2)
                state_fp32 = state_fp32 * g_flat[token, :, None, None]
                delta = (v_flat[token] - (state_fp32 * key).sum(-1)) * beta_flat[
                    token
                ].unsqueeze(-1)
                state_fp32 = state_fp32 + delta.unsqueeze(-1) * key
                result[token].copy_((state_fp32 * q_flat[token].unsqueeze(-2)).sum(-1))
            history[request].copy_(state_fp32)
        _write_state(state, final, history)
    out.copy_(result.reshape_as(out))


def _mrope(
    q,
    k,
    cos,
    sin,
    positions,
    head,
    rotary,
    section_t,
    section_h,
    section_w,
    interleaved,
    q_out,
    k_out,
):
    half = rotary // 2
    pair = torch.arange(half, device=q.device)
    if positions.ndim == 1:
        selected = positions.long()[:, None]
    else:
        if interleaved:
            axes = ((pair % 3 == 1) & (pair < section_h * 3)).long()
            axes = axes + 2 * ((pair % 3 == 2) & (pair < section_w * 3)).long()
        else:
            axes = (pair >= section_t).long() + (pair >= section_t + section_h).long()
        selected = positions.index_select(0, axes).transpose(0, 1).long()
    selected = torch.where((selected >= 0) & (selected < cos.shape[0]), selected, 0)
    offsets = (selected * half + pair).flatten()
    cos_selected = cos.reshape(-1).index_select(0, offsets).view(-1, 1, half).float()
    sin_selected = sin.reshape(-1).index_select(0, offsets).view(-1, 1, half).float()

    def rotate(values, out):
        values = values.view(values.shape[0], -1, head)
        first = values[:, :, :half].float()
        second = values[:, :, half:rotary].float()
        result = torch.cat(
            (
                (first * cos_selected - second * sin_selected).to(values.dtype),
                (second * cos_selected + first * sin_selected).to(values.dtype),
                values[:, :, rotary:],
            ),
            dim=-1,
        )
        out.copy_(result.reshape_as(out))

    rotate(q, q_out)
    rotate(k, k_out)


def solve_block(power, rhs):
    heads, n = power.shape[:2]
    rounded = 1 << (n - 1).bit_length()
    lower = F.pad(power, (0, rounded - n, 0, rounded - n)) if rounded != n else power
    inv = torch.ones((heads, rounded, 1, 1), device=power.device, dtype=power.dtype)
    size = 1
    while size < rounded:
        groups = rounded // (2 * size)
        span = 2 * size
        a = inv[:, 0::2]
        d = inv[:, 1::2]
        x = (torch.arange(groups, device=power.device) * span).view(
            -1, 1
        ) + torch.arange(size, device=power.device).view(1, -1)
        cross = lower[:, x[:, :, None] + size, x[:, None, :]]
        cross = torch.bmm(
            d.reshape(-1, size, size),
            torch.bmm(cross.reshape(-1, size, size), a.reshape(-1, size, size)),
        ).reshape_as(a)
        inv = torch.cat(
            (
                torch.cat((a, torch.zeros_like(cross)), dim=-1),
                torch.cat((cross, d), dim=-1),
            ),
            dim=-2,
        )
        size = span
    return torch.bmm(inv[:, 0, :n, :n], rhs)


def _delta_block(args, width):
    q, k, v, g, beta, state, offsets, initial, final, out, normalize = args
    H, K = q.shape[-2:]
    VH, V = v.shape[-2:]
    q = q.reshape(-1, H, K).float()
    k = k.reshape_as(q).float()
    v = v.reshape(-1, VH, V).float().transpose(0, 1)
    g = g.reshape(-1, VH).float().transpose(0, 1)
    beta = beta.reshape(-1, VH).float().transpose(0, 1)
    if normalize:
        q, k = _normalize(q), _normalize(k)
    q = (q * K**-0.5).repeat_interleave(VH // H, dim=1).transpose(0, 1)
    k = k.repeat_interleave(VH // H, dim=1).transpose(0, 1)
    history = _initial_state(state, initial).transpose(-1, -2).float()
    result = torch.empty_like(v)
    boundaries = offsets.cpu().tolist()
    for request, (begin, end) in enumerate(zip(boundaries, boundaries[1:])):
        h = history[request]
        for start in range(begin, end, width):
            stop = min(start + width, end)
            qb, kb, vb = q[:, start:stop], k[:, start:stop], v[:, start:stop]
            b = beta[:, start:stop, None]
            log_decay = g[:, start:stop].cumsum(-1)
            prefix = log_decay.exp()
            relative = (
                (log_decay[:, :, None] - log_decay[:, None, :]).clamp_max(0).exp()
            )
            kt = kb.transpose(-1, -2)
            power = -(torch.bmm(kb, kt) * relative * b).tril(-1)
            update = b * (vb - prefix[:, :, None] * torch.bmm(kb, h))
            # A is strictly lower triangular. Repeated doubling evaluates
            # the finite series I + A + ... + A**(C-1).
            update = solve_block(power, update)
            result[:, start:stop] = prefix[:, :, None] * torch.bmm(qb, h) + torch.bmm(
                (torch.bmm(qb, kt) * relative).tril(), update
            )
            h = prefix[:, -1, None, None] * h + torch.bmm(
                kt, relative[:, -1, :, None] * update
            )
        history[request] = h
    _write_state(state, final, history.transpose(-1, -2))
    out.copy_(result.transpose(0, 1).reshape_as(out))


_experimental_route_counts = {"stable": 0, "reference": 0}


def _delta(q, k, v, g, beta, state, offsets, initial, final, out, normalize):
    args = (q, k, v, g, beta, state, offsets, initial, final, out, normalize)
    packed_tokens = q.numel() // (q.shape[-2] * q.shape[-1])
    if (
        os.getenv("INFINILM_EXPERIMENTAL_STABLE_GDN") == "1"
        and offsets is not None
        and packed_tokens >= 128
        and (tuple(q.shape[-2:]), tuple(v.shape[-2:]))
        in (((8, 128), (24, 128)), ((16, 128), (48, 128)))
        and k.shape == q.shape
    ):
        _experimental_route_counts["stable"] += 1
        return _delta_block(args, 64)
    _experimental_route_counts["reference"] += 1
    return _delta_reference(*args)


_library.impl("causal_conv", _causal_conv, "PrivateUse1")
_library.impl("gating", _gating, "PrivateUse1")
_library.impl("delta", _delta, "PrivateUse1")

_library.impl("mrope", _mrope, "PrivateUse1")
