"""Kestrel for Transformers, in plain PyTorch, so it runs on CPU, CUDA or Apple MPS without custom kernels.

A sequence may hold several documents separated by <eos>: after each <eos> the attention mask,
the Gated DeltaNet-2 state, its short convolutions and the TN-gram / n-gram history restart, as in
training. Generation recomputes the whole prefix each step (no cache): fine for scoring and short samples.

Hybrid architecture with Block Attention Residuals (arXiv:2603.15031) and TN-gram n-gram embeddings (arXiv:2606.08347).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_kestrel import KestrelConfig
except ImportError:
    from configuration_kestrel import KestrelConfig

CONV = 4


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


def segments(tokens, eos_id):
    B, T = tokens.shape
    starts = torch.zeros_like(tokens, dtype=torch.bool)
    starts[:, 1:] = tokens[:, :-1] == eos_id
    starts[:, 0] = True
    idx = torch.arange(T, device=tokens.device).expand(B, T)
    pos = idx - torch.where(starts, idx, 0).cummax(1).values
    return starts, starts.cumsum(1), pos


def rope(x, positions, theta):
    """Half-rotation RoPE on (B, H, T, D)."""
    dim = x.shape[-1]
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
    ang = positions.float()[:, None] * freqs
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def attnres(query, residuals, rms_weight, out_weight, eps):
    """Block-AttnRes mix (same math as fla's naive_attnres): softmax over sources of
    RMSNorm(source) . query, weighted sum of the raw sources, then the output RMSNorm."""
    v = torch.stack(residuals, 0).float()
    k = F.rms_norm(v, (v.shape[-1],), rms_weight.float(), eps)
    p = (k @ query.float()).softmax(0)
    o = (p.unsqueeze(-1) * v).sum(0)
    return F.rms_norm(o, (o.shape[-1],), out_weight.float(), eps).to(residuals[0].dtype)


# ----------------------------------------------------------------------------- memories

def lookup(keys, queries):
    queries = queries.to(keys.dtype)
    p = torch.searchsorted(keys, queries).clamp_(max=keys.numel() - 1)
    return torch.where(keys[p] == queries, p + 1, 0)


class NgramMemory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.register_buffer("bigram_keys", torch.zeros(cfg.n_bigrams, dtype=torch.int32))
        self.register_buffer("trigram_keys", torch.zeros(cfg.n_trigrams, dtype=torch.int64))
        self.bigram = nn.Embedding(cfg.n_bigrams + 1, cfg.ngram_dim)
        self.trigram = nn.Embedding(cfg.n_trigrams + 1, cfg.ngram_dim)
        self.bigram_proj = nn.Linear(cfg.ngram_dim, cfg.hidden_size, bias=False)
        self.trigram_proj = nn.Linear(cfg.ngram_dim, cfg.hidden_size, bias=False)

    def forward(self, tokens, eos_id):
        t = tokens.long()
        n, v = t.shape[1], self.vocab_size
        prev1 = F.pad(t, (1, 0))[:, :n]
        prev2 = F.pad(t, (2, 0))[:, :n]
        reset = prev1 == eos_id
        prev1 = prev1.masked_fill(reset, 0)
        prev2 = prev2.masked_fill(reset | (prev2 == eos_id), 0)
        return (self.bigram_proj(self.bigram(lookup(self.bigram_keys, prev1 * v + t)))
                + self.trigram_proj(self.trigram(lookup(self.trigram_keys, (prev2 * v + prev1) * v + t))))


class TNGram(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.orders = tuple(sorted(cfg.tn_orders))
        self.N = max(self.orders)
        R = cfg.tn_rank
        self.factors = nn.Parameter(torch.zeros(self.N, cfg.vocab_size, R))
        self.absorb = nn.Parameter(torch.ones(max(self.N - 2, 1), R))
        self.log_s = nn.Parameter(torch.zeros(len(self.orders)))
        self.out_dim = len(self.orders) * R

    def forward(self, tokens, pos):
        N = self.N
        prod = F.embedding(tokens, self.factors[N - 1]).float()
        outs = []
        for lag in range(1, N):
            prev = F.pad(tokens, (lag, 0))[:, : tokens.shape[1]]
            prod = prod * F.embedding(prev, self.factors[N - 1 - lag]).float()
            n = lag + 1
            if n in self.orders:
                unused = N - n
                b = prod * self.absorb[:unused].float().prod(0) if unused > 0 else prod
                e = F.rms_norm(b, (b.shape[-1],), eps=1e-6) * self.log_s[self.orders.index(n)].float().exp()
                outs.append(e * (pos >= lag).unsqueeze(-1))
        return torch.cat(outs, -1)


class TNGramHead(nn.Module):
    def __init__(self, cfg, in_dim, dilation):
        super().__init__()
        d = cfg.hidden_size
        self.k_proj = nn.Linear(in_dim, d, bias=False)
        self.v_proj = nn.Linear(in_dim, d, bias=False)
        self.h_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.v_norm = RMSNorm(d, cfg.rms_norm_eps)
        self.conv = nn.Parameter(torch.zeros(d, cfg.tn_conv))
        self.dilation = dilation

    def forward(self, h_normed, e, pos):
        e = e.to(h_normed.dtype)
        k, v = self.k_proj(e), self.v_proj(e)
        alpha = (h_normed.float() * self.k_norm(k).float()).sum(-1) / math.sqrt(k.shape[-1])
        gate = torch.sigmoid(alpha.sign() * alpha.abs().clamp_min(1e-6).sqrt())
        vt = gate.unsqueeze(-1).to(v.dtype) * v
        z = self.v_norm(vt)
        K, T = self.conv.shape[1], z.shape[1]
        acc = 0
        for i in range(K):
            lag = (K - 1 - i) * self.dilation
            zl = z if lag == 0 else F.pad(z, (0, 0, lag, 0))[:, :T]
            if lag:
                zl = zl * (pos >= lag).unsqueeze(-1).to(zl.dtype)
            acc = acc + zl * self.conv[:, i].to(zl.dtype)
        return vt + F.silu(acc)


# ----------------------------------------------------------------------------- mixers

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.hidden_size
        self.n_heads, self.n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
        self.head_dim = d // self.n_heads
        self.theta = cfg.rope_theta
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.value_mix = nn.Parameter(torch.tensor([0.5, 0.5]))

    def forward(self, x, v_first, positions, mask):
        B, T, d = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv, self.head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv, self.head_dim)
        if v_first is None:
            v_first = v
        mix = self.value_mix.float()
        values = (mix[0] * v.float() + mix[1] * v_first.float()).to(x.dtype).transpose(1, 2)
        q = rope(self.q_norm(q.float()).transpose(1, 2), positions, self.theta).to(x.dtype)
        k = rope(self.k_norm(k.float()).transpose(1, 2), positions, self.theta).to(x.dtype)
        rep = self.n_heads // self.n_kv
        k, values = k.repeat_interleave(rep, 1), values.repeat_interleave(rep, 1)
        out = F.scaled_dot_product_attention(q, k, values, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.o_proj(out * torch.sigmoid(self.gate_proj(x))), v_first


def short_conv(weight, x, taps_valid):
    B, T, C = x.shape
    ext = torch.cat([x.new_zeros(B, CONV - 1, C), x], 1)
    windows = ext.unfold(1, CONV, 1)                       # (B, T, C, CONV), oldest first
    out = (windows * weight.view(C, CONV).to(x.dtype) * taps_valid.unsqueeze(2)).sum(-1)
    return F.silu(out)


def l2norm(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def recurrence(q, k, v, g, b, w, starts):
    """GDN-2 step by step in fp32: S <- (I - k (b*k)^T) diag(exp g) S + k (w*v)^T; o = q^T S / sqrt(K)."""
    B, T, H, K = k.shape
    q = q * K ** -0.5
    state = q.new_zeros(B, H, K, v.shape[-1])
    keep = (~starts).float()
    out = []
    for t in range(T):
        state = state * (keep[:, t, None, None, None] * g[:, t].exp().unsqueeze(-1))
        erase = torch.einsum("bhk,bhkv->bhv", b[:, t] * k[:, t], state)
        state = state + k[:, t].unsqueeze(-1) * (w[:, t] * v[:, t] - erase).unsqueeze(-2)
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(out, 1)


class GatedDeltaNet2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.heads, self.head_dim = cfg.hidden_size, cfg.gdn_heads, cfg.gdn_head_dim
        inner = self.heads * self.head_dim
        self.decay_floor = cfg.decay_floor
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.q_conv1d = nn.Conv1d(inner, inner, CONV, groups=inner, bias=False)
        self.k_conv1d = nn.Conv1d(inner, inner, CONV, groups=inner, bias=False)
        self.v_conv1d = nn.Conv1d(inner, inner, CONV, groups=inner, bias=False)
        self.f_proj = nn.Sequential(nn.Linear(d, self.head_dim, bias=False),
                                    nn.Linear(self.head_dim, inner, bias=False))
        self.b_proj = nn.Linear(d, inner, bias=False)
        self.w_proj = nn.Linear(d, inner, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.dt_bias = nn.Parameter(torch.zeros(inner))
        self.g_proj = nn.Sequential(nn.Linear(d, self.head_dim, bias=False),
                                    nn.Linear(self.head_dim, inner, bias=True))
        self.o_norm = RMSNorm(self.head_dim, cfg.gdn_norm_eps)
        self.o_proj = nn.Linear(inner, d, bias=False)

    def log_decay(self, x):
        s = self.f_proj(x).float().unflatten(-1, (self.heads, self.head_dim)) + \
            self.dt_bias.float().view(self.heads, self.head_dim)
        log_act = torch.where(s < -20, s, F.softplus(s.clamp_min(-20)).log())
        log_mag = self.A_log.float().unsqueeze(-1) + log_act
        ceiling = math.log(-self.decay_floor)
        return torch.where(log_mag >= ceiling, torch.full_like(log_mag, self.decay_floor),
                           -log_mag.clamp(max=ceiling).exp())

    def forward(self, x, starts, taps_valid):
        B, T, _ = x.shape
        q = short_conv(self.q_conv1d.weight, self.q_proj(x), taps_valid)
        k = short_conv(self.k_conv1d.weight, self.k_proj(x), taps_valid)
        v = short_conv(self.v_conv1d.weight, self.v_proj(x), taps_valid)
        heads = lambda t: t.float().view(B, T, self.heads, self.head_dim)  # noqa: E731
        o = recurrence(l2norm(heads(q)), l2norm(heads(k)), heads(v), self.log_decay(x),
                       torch.sigmoid(heads(self.b_proj(x))), torch.sigmoid(heads(self.w_proj(x))), starts)
        gate = self.g_proj(x).view(B, T, self.heads, self.head_dim)
        o = self.o_norm(o.to(x.dtype)) * torch.sigmoid(gate)
        return self.o_proj(o.reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.is_attention = cfg.is_attention(index)
        self.mixer_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mixer = Attention(cfg) if self.is_attention else GatedDeltaNet2(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg.hidden_size, cfg.intermediate_size)


class KestrelModel(nn.Module):
    def __init__(self, cfg: KestrelConfig):
        super().__init__()
        self.cfg = cfg
        d, L = cfg.hidden_size, cfg.num_hidden_layers
        self.embed = nn.Embedding(cfg.vocab_size, d)
        if cfg.memory == "ngram":
            self.memory = NgramMemory(cfg)
        elif cfg.memory == "tngram":
            self.tngram = TNGram(cfg)
            self.tn_heads = nn.ModuleList([TNGramHead(cfg, self.tngram.out_dim, self.tngram.N)
                                           for _ in cfg.tn_insert_before])
            n = len(cfg.tn_insert_before)
            self.tn_query = nn.Parameter(torch.zeros(n, d))
            self.tn_query_norm = nn.Parameter(torch.ones(n, d))
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(L)])
        self.attn_res_query = nn.Parameter(torch.zeros(2 * L + 1, d))
        self.attn_res_norm = nn.Parameter(torch.ones(2 * L + 1, d))
        self.norm = RMSNorm(d, cfg.rms_norm_eps)

    def _mix(self, i, sources, out_norm, partial=None):
        res = sources if partial is None else sources + [partial]
        return attnres(self.attn_res_query[i], res, self.attn_res_norm[i], out_norm, self.cfg.rms_norm_eps)

    def forward(self, tokens):
        cfg, eps = self.cfg, self.cfg.rms_norm_eps
        B, T = tokens.shape
        starts, docs, pos = segments(tokens, cfg.eos_token_id)
        positions = torch.arange(T, device=tokens.device)
        causal = positions[None, :] <= positions[:, None]
        mask = ((docs[:, :, None] == docs[:, None, :]) & causal).unsqueeze(1)
        lags = torch.arange(CONV - 1, -1, -1, device=tokens.device)
        taps_valid = (pos[..., None] >= lags).to(self.embed.weight.dtype)
        first = self.embed(tokens)
        dt = first.dtype
        sources = [first]
        if cfg.memory == "ngram":
            sources.append(self.memory(tokens, cfg.eos_token_id).to(dt))
        e_tn = None
        if cfg.memory == "tngram" and cfg.tn_scale > 0:
            e_tn = self.tngram(tokens, pos)
        G, partial, v_first = cfg.attnres_group, None, None
        for i, block in enumerate(self.blocks):
            if partial is not None and i % G == 0:
                sources.append(partial)
                partial = None
            if e_tn is not None and i in cfg.tn_insert_before:
                j = cfg.tn_insert_before.index(i)
                head = self.tn_heads[j]
                res = sources if partial is None else sources + [partial]
                h = attnres(self.tn_query[j], res, self.tn_query_norm[j], head.h_norm.weight, eps)
                sources.append((cfg.tn_scale * head(h, e_tn, pos)).to(dt))
            h = self._mix(2 * i, sources, block.mixer_norm.weight, partial)
            if block.is_attention:
                out, v_first = block.mixer(h, v_first, positions, mask)
            else:
                out = block.mixer(h, starts, taps_valid)
            out = out.to(dt)
            partial = out if partial is None else partial + out
            f = block.ffn(self._mix(2 * i + 1, sources, block.ffn_norm.weight, partial))
            partial = (partial + f).to(dt)
        x = self._mix(2 * cfg.num_hidden_layers, sources, self.norm.weight, partial)
        return F.linear(x, self.embed.weight.to(x.dtype))


class KestrelForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = KestrelConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _no_split_modules = ["Block"]

    def __init__(self, config: KestrelConfig):
        super().__init__(config)
        self.model = KestrelModel(config)
        self.post_init()

    def _init_weights(self, module):
        pass  # every weight comes from the checkpoint

    def get_input_embeddings(self):
        return self.model.embed

    def set_input_embeddings(self, value):
        self.model.embed = value

    def get_output_embeddings(self):
        return self.model.embed  # tied: logits use the input embedding matrix

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        logits = self.model(input_ids)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}
