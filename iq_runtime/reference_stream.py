"""Inference-only full replay, independent of IQSession and its page kernels.

Process aligned tiles from position zero. Keep only compressed rows, one
overlap group, the local window and SSD carry per layer. Never use the live
session as an oracle. Short prompts retain the original dense references.
"""

import torch
import torch.nn.functional as F

from iq_model.attention.compressed import compression_pool, compression_project
from iq_model.norm import rms_norm_fp32
from iq_model.state.mamba3_cpu import CPUMamba3State

from .cache import canonical_index_projection, fused_attention_values
from .model import parallel_prefill

TILE = 128


class ReferenceAttention:
    def __init__(self):
        self.local = None
        self.previous = None
        self.sparse = []
        self.global_rows = []

    def _select(self, m, x, qr, p):
        c = m.core
        z = c.config
        r = z.csa_compress_rate
        # Recompute the preceding group from its raw input. Discard its own
        # summary: only its first half contributes to the next overlap.
        raw = x if self.previous is None else torch.cat((self.previous, x), 1)
        skip = int(self.previous is not None)
        pos = torch.arange(raw.shape[1], device=x.device) + p[0] - skip * r
        if x.shape[1] >= r:
            values = m.overlap_memory(
                raw,
                c.compressor_kv_proj,
                c.compressor_gate_proj,
                c.compressor_position_bias,
                c.compressor_kv_norm,
                z.head_dim,
                r,
                pos,
            )
            keys = m.overlap_memory(
                raw,
                c.index_kv_proj,
                c.index_gate_proj,
                c.index_position_bias,
                c.index_kv_norm,
                z.index_head_dim,
                r,
                pos,
            )
            self.sparse.append((keys[0, skip:].clone(), values[0, skip:].clone()))
            self.previous = x[:, -r:].clone()
        iq = m.rope(
            canonical_index_projection(c.index_q_proj, qr).reshape(
                1, len(p), z.index_n_heads, z.index_head_dim
            ),
            p,
        )[0].float()
        iw = (
            canonical_index_projection(c.index_weight_proj, x)[0].float()
            * z.index_n_heads**-0.5
        )
        with torch.autocast(x.device.type, enabled=False):
            best = iq.new_empty((len(p), 0))
            ids = best.long()
            offset = 0
            # Stable descending merge: ties retain earlier groups. Only
            # materialize the winning vectors, not a query x history bank.
            for keys, _ in self.sparse:
                score = (
                    torch.einsum("qhd,kd->qhk", iq, keys.float()).relu()
                    * z.index_head_dim**-0.5
                )
                score = (score * iw[..., None]).sum(1)
                idx = torch.arange(len(keys), device=x.device) + offset
                score.masked_fill_(idx[None] >= (p[:, None] + 1) // r, -torch.inf)
                candidates = torch.cat((best, score), 1)
                order = candidates.argsort(dim=1, descending=True, stable=True)[
                    :, : z.index_topk
                ]
                best = candidates.gather(1, order)
                ids = torch.cat((ids, idx.expand(len(p), -1)), 1).gather(1, order)
                offset += len(keys)
            ids = ids.sort(1).values
            selected = qr.new_zeros((*ids.shape, z.head_dim))
            offset = 0
            for _, bank in self.sparse:
                index = ids - offset
                selected = torch.where(
                    ((index >= 0) & (index < len(bank)))[..., None],
                    bank[index.clamp(0, len(bank) - 1)],
                    selected,
                )
                offset += len(bank)
            return selected, ids < (p[:, None] + 1) // r

    def forward(self, m, x, start):
        c = m.core
        z = c.config
        h, r = z.hca_compress_rate, z.csa_compress_rate
        if m.training or x.shape[0] != 1 or start % TILE or TILE % h or TILE % r:
            raise ValueError("reference requires aligned single-sequence evaluation")
        p = torch.arange(start, start + x.shape[1], device=x.device)
        qr = c.q_a_norm(
            c.q_a_proj(x)
            if m.mode == "hca"
            else canonical_index_projection(c.q_a_proj, x)
        )
        q = c.q_b_proj(qr).reshape(1, len(p), z.num_attention_heads, z.head_dim)
        q = m.rope(c.q_b_norm(q) if z.normalize_query_output else q, p)[0]
        local = m.rope(c.kv_norm(c.kv_proj(x)), p)[0]
        if self.local is not None:
            local = torch.cat((self.local, local))
        self.local = local[max(0, len(local) - z.sliding_window + 1) :].clone()
        lp = torch.arange(len(local), device=x.device) + start + len(p) - len(local)
        valid = (lp <= p[:, None]) & (lp > p[:, None] - z.sliding_window)
        sparse = None if m.mode == "hca" else self._select(m, x, qr, p)
        if m.mode != "csa" and len(p) >= h:
            kv, gate, bias, norm = m.hca_parameters()
            n = len(p) // h
            raw = x[:, : n * h]
            k = compression_project(kv, raw).reshape(1, n, h, z.head_dim)
            g = compression_project(gate, raw).reshape_as(k) + bias.float()
            pooled = norm(compression_pool(k, g, 2, local.dtype))
            self.global_rows.append(m.rope(pooled, p[::h][:n])[0])
        # Retain the dense reference reduction order while the HCA pool
        # fits one bounded chunk. No dependence on production page kernels.
        groups = max(1, 256 // (TILE // h))
        if len(self.global_rows) <= groups:
            global_bank = torch.cat(self.global_rows) if self.global_rows else local[:0]
            idx = torch.arange(len(global_bank), device=x.device)
            global_mask = idx < (p[:, None] + 1) // h
            selected, allowed = (
                sparse
                if sparse is not None
                else (local[:0].expand(len(p), 0, -1), valid[:, :0])
            )
            result = fused_attention_values(
                q[None],
                local[None],
                selected[None],
                global_bank[None],
                valid[None, :, None],
                allowed[None, :, None],
                global_mask[None, :, None],
                c.sinks,
                c.scale,
            )[0]
            return c.output(m.rope(result[None], p, inverse=True)[0])[None]
        with torch.autocast(x.device.type, enabled=False):

            def banks():
                yield local, valid, "qhd,kd->qhk", "qhk,kd->qhd"
                if sparse is not None and sparse[0].shape[1]:
                    yield *sparse, "qhd,qkd->qhk", "qhk,qkd->qhd"
                for i in range(0, len(self.global_rows), groups):
                    rows = torch.cat(self.global_rows[i : i + groups])
                    idx = torch.arange(len(rows), device=x.device) + i * (TILE // h)
                    yield (
                        rows,
                        idx < (p[:, None] + 1) // h,
                        "qhd,kd->qhk",
                        "qhk,kd->qhd",
                    )

            def scores():
                for bank, mask, dot, reduce in banks():
                    logits = torch.einsum(dot, q.float(), bank.float()) * c.scale
                    yield logits.masked_fill(~mask[:, None], -torch.inf), bank, reduce

            # Three independent reductions, including the zero-value sink.
            # Avoid exp(logit-logsumexp) cancellation for large common offsets.
            sink = c.sinks.float()[None, :, None]
            peak = sink
            for score, _, _ in scores():
                peak = torch.maximum(peak, score.amax(-1, keepdim=True))
            mass = (sink - peak).exp()
            for score, _, _ in scores():
                mass = mass + (score - peak).exp().sum(-1, keepdim=True)
            result = torch.zeros_like(q, dtype=torch.float32)
            for score, bank, reduce in scores():
                prob = ((score - peak).exp() / mass).to(local.dtype)
                result += torch.einsum(reduce, prob.float(), bank.float())
        return c.output(m.rope(result.to(local.dtype)[None], p, inverse=True)[0])[None]


@torch.inference_mode()
def replay(model, tokens, dtype, attention_layers):
    """Return final logits and final-token block boundaries for same-input checks."""
    if model.training or not tokens:
        raise ValueError("nonempty inference prefix required")
    device = model.embedding.device
    states = {i: ReferenceAttention() for i in attention_layers}
    carries: dict[int, CPUMamba3State] = {}
    inputs, outputs = {}, {}
    for start in range(0, len(tokens), TILE):
        ids = torch.tensor(
            [tokens[start : start + TILE]], device=device, dtype=torch.long
        )
        residual = F.embedding(ids, model.embedding).float()
        last = start + TILE >= len(tokens)
        for block in model.blocks:
            i = block.i
            if last:
                inputs[i] = residual[:, -1:].clone()
            x = rms_norm_fp32(residual.to(dtype), block.norm_weight, eps=1e-5)
            if i in states:
                y = states[i].forward(block.mixer, x, start)
            else:
                pieces = []
                with torch.autocast(device.type, enabled=False):
                    for piece in x.split(8, dim=1):
                        out, carries[i] = parallel_prefill(
                            block.mixer, piece, carries.get(i), chunk_size=8
                        )
                        pieces.append(out)
                y = torch.cat(pieces, dim=1)
            residual = residual + y.float()
            z = rms_norm_fp32(residual.to(dtype), block.norm2_weight, eps=1e-5)
            a, g = F.linear(z, block.mlp_fc1_weight).chunk(2, -1)
            residual = residual + F.linear(a * F.silu(g), block.mlp_fc2_weight).float()
            if last:
                outputs[i] = residual[:, -1:].clone()
    hidden = rms_norm_fp32(residual[:, -1:].to(dtype), model.final_norm, eps=1e-5)
    logits = F.linear(hidden[:, 0], model.head).float().squeeze(0)
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("nonfinite streamed reference logits")
    return logits, inputs, outputs
