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

"""Staged V32 and dense decode without a live 512-wide attention accumulator."""
from typing import Optional

import flag_gems
import torch
import triton
import triton.language as tl
from flag_gems.ops.bmm import bmm_out as bmm_fp32_out


@triton.jit
def attention_sink_factor(sink, h, lse):
    """exp(lse) / (exp(lse) + exp(sink)), including sink = +-inf and lse = +inf."""
    sink_value = tl.load(sink + h)
    return tl.where(
        sink_value == float("inf"), 0.0, 1.0 / (1.0 + tl.exp(sink_value - lse))
    )


@triton.jit
def gather_attention_scores(
    Q,
    KV,
    INDICES,
    TABLE,
    LENGTHS,
    SCORES,
    VALUES,
    QB: tl.constexpr,
    QH: tl.constexpr,
    KP: tl.constexpr,
    IB: tl.constexpr,
    TB: tl.constexpr,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    TOKENS: tl.constexpr,
    SPARSE: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    head_group, token_group, batch = (
        tl.program_id(0),
        tl.program_id(1),
        tl.program_id(2),
    )
    heads = head_group * BH + tl.arange(0, BH)
    positions = token_group * BN + tl.arange(0, BN)
    dims = tl.arange(0, 128)
    rope_dims = tl.arange(0, 64)
    if SPARSE:
        tokens = tl.load(INDICES + batch * IB + positions, positions < TOKENS, -1)
        valid = (positions < TOKENS) & (tokens >= 0) & (tokens < PAGES * PAGE)
        rows = KV + (tokens // PAGE).to(tl.int64) * KP + (tokens % PAGE) * 656
    else:
        length = tl.load(LENGTHS + batch)
        valid = positions < length
        pages = tl.load(TABLE + batch * TB + positions // PAGE, valid, 0)
        rows = KV + pages.to(tl.int64) * KP + (positions % PAGE) * 576
    scores = tl.zeros((BH, BN), tl.float32)
    for chunk in range(4):
        query = tl.load(
            Q + batch * QB + heads[:, None] * QH + chunk * 128 + dims[None, :],
            heads[:, None] < HEADS,
            0.0,
        )
        if SPARSE:
            raw = tl.load(
                rows.to(tl.pointer_type(tl.float8e4nv))[:, None]
                + chunk * 128
                + dims[None, :],
                valid[:, None],
                0.0,
            )
            scale = tl.load(
                (rows + 512).to(tl.pointer_type(tl.float32)) + chunk, valid, 0.0
            )
            keys = (raw.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        else:
            keys = tl.load(
                rows[:, None] + chunk * 128 + dims[None, :], valid[:, None], 0.0
            )
        if head_group == 0:
            tl.store(
                VALUES
                + (batch * TOKENS + positions[:, None]) * 512
                + chunk * 128
                + dims[None, :],
                keys,
                positions[:, None] < TOKENS,
            )
        scores = tl.dot(query, tl.trans(keys), scores)
    query_rope = tl.load(
        Q + batch * QB + heads[:, None] * QH + 512 + rope_dims[None, :],
        heads[:, None] < HEADS,
        0.0,
    )
    if SPARSE:
        rope = tl.load(
            (rows + 528).to(tl.pointer_type(tl.bfloat16))[:, None] + rope_dims[None, :],
            valid[:, None],
            0.0,
        )
    else:
        rope = tl.load(rows[:, None] + 512 + rope_dims[None, :], valid[:, None], 0.0)
    scores = tl.dot(query_rope, tl.trans(rope), scores)
    scores = tl.where(valid[None, :], scores, -float("inf"))
    tl.store(
        SCORES + (batch * HEADS + heads[:, None]) * TOKENS + positions[None, :],
        scores,
        (heads[:, None] < HEADS) & (positions[None, :] < TOKENS),
    )


@triton.jit
def pack_v32_kv(
    KV,
    INDICES,
    KEY,
    VALUE,
    KP: tl.constexpr,
    IB: tl.constexpr,
    PAGE: tl.constexpr,
    PAGES: tl.constexpr,
    TOKENS: tl.constexpr,
):
    tile, batch = tl.program_id(0), tl.program_id(1)
    positions = tile * 16 + tl.arange(0, 16)
    dims = tl.arange(0, 512)
    rope_dims = tl.arange(0, 64)
    tokens = tl.load(INDICES + batch * IB + positions, positions < TOKENS, -1)
    valid = (positions < TOKENS) & (tokens >= 0) & (tokens < PAGES * PAGE)
    rows = KV + (tokens // PAGE).to(tl.int64) * KP + (tokens % PAGE) * 656
    raw = tl.load(
        rows.to(tl.pointer_type(tl.float8e4nv))[:, None] + dims[None, :],
        valid[:, None],
        0.0,
    )
    scale = tl.load(
        (rows + 512).to(tl.pointer_type(tl.float32))[:, None] + dims[None, :] // 128,
        valid[:, None],
        0.0,
    )
    values = (raw.to(tl.float32) * scale).to(tl.bfloat16)
    rope = tl.load(
        (rows + 528).to(tl.pointer_type(tl.bfloat16))[:, None] + rope_dims[None, :],
        valid[:, None],
        0.0,
    )
    tl.store(
        KEY + (batch * 576 + dims[None, :]) * TOKENS + positions[:, None],
        values,
        positions[:, None] < TOKENS,
    )
    tl.store(
        KEY + (batch * 576 + 512 + rope_dims[None, :]) * TOKENS + positions[:, None],
        rope,
        positions[:, None] < TOKENS,
    )
    tl.store(
        VALUE + (batch * TOKENS + positions[:, None]) * 512 + dims[None, :],
        values,
        positions[:, None] < TOKENS,
    )


@triton.jit
def attention_probabilities(
    SCORES,
    PROB,
    INDICES,
    LENGTHS,
    SINK,
    LSE,
    IB: tl.constexpr,
    HEADS: tl.constexpr,
    TOKENS: tl.constexpr,
    TOTAL_TOKENS: tl.constexpr,
    SPARSE: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_SINK: tl.constexpr,
    SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    batch = row // HEADS
    positions = tl.arange(0, BLOCK)
    scores = tl.load(SCORES + row * TOKENS + positions, positions < TOKENS, 0.0) * SCALE
    if SPARSE:
        indices = tl.load(INDICES + batch * IB + positions, positions < TOKENS, -1)
        valid = (positions < TOKENS) & (indices >= 0) & (indices < TOTAL_TOKENS)
    else:
        length = tl.load(LENGTHS + batch)
        valid = positions < length
    scores = tl.where(valid, scores, -float("inf"))
    maximum = tl.max(scores, 0)
    maximum = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(scores - maximum)
    denominator = tl.sum(weights, 0)
    natural = tl.where(
        denominator > 0,
        (maximum + tl.log2(denominator)) * 0.6931471805599453,
        float("inf"),
    )
    factor = tl.where(denominator > 0, 1.0 / denominator, 0.0)
    if HAS_SINK:
        factor *= attention_sink_factor(SINK, row % HEADS, natural)
    tl.store(PROB + row * TOKENS + positions, weights * factor, positions < TOKENS)
    tl.store(LSE + row, natural)


def decode_staged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    indices: Optional[torch.Tensor],
    attn_sink: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: torch.Tensor,
    softmax_scale: float,
    tokens: int,
) -> None:
    batch, _, heads, _ = q.shape
    scores = torch.empty((batch, heads, tokens), dtype=torch.float32, device=q.device)
    probabilities = torch.empty_like(scores, dtype=q.dtype)
    values = torch.empty((batch, tokens, 512), dtype=q.dtype, device=q.device)
    indices_stride = indices.stride(0) if indices is not None else 0
    table_stride = block_table.stride(0) if block_table is not None else 0
    if indices is not None and heads == 128:
        # More heads amortize packing K across both head groups.
        keys = torch.empty((batch, 576, tokens), dtype=q.dtype, device=q.device)
        pack_v32_kv[(triton.cdiv(tokens, 16), batch)](
            k_cache,
            indices,
            keys,
            values,
            k_cache.stride(0),
            indices_stride,
            k_cache.shape[1],
            k_cache.shape[0],
            tokens,
            num_warps=4,
        )
        # The generic BMM accepts FP32 output; scores must not round through BF16.
        bmm_fp32_out(q[:, 0], keys, scores)
    else:
        # 128-wide reduction tiles avoid HCU register spills from wider Q/K tiles.
        gather_attention_scores[
            (triton.cdiv(heads, 64), triton.cdiv(tokens, 64), batch)
        ](
            q,
            k_cache,
            indices,
            block_table,
            cache_seqlens,
            scores,
            values,
            q.stride(0),
            q.stride(2),
            k_cache.stride(0),
            indices_stride,
            table_stride,
            heads,
            k_cache.shape[1],
            k_cache.shape[0],
            tokens,
            indices is not None,
            64,
            64,
            num_warps=8,
            num_stages=1,
        )
    attention_probabilities[(batch * heads,)](
        scores,
        probabilities,
        indices,
        cache_seqlens,
        attn_sink,
        lse,
        indices_stride,
        heads,
        tokens,
        k_cache.shape[0] * k_cache.shape[1],
        indices is not None,
        triton.next_power_of_2(tokens),
        attn_sink is not None,
        softmax_scale * 1.4426950408889634,
        num_warps=4,
    )
    flag_gems.bmm_out(probabilities, values, out[:, 0])
