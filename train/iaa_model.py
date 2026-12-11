"""Modelo PyTorch que replica exactamente la arquitectura de IA_A 11 kila
(RMSNorm pre-norm, RoPE half-split, SwiGLU, GQA 8q/4kv, encoder-decoder 8+8)
con los mismos nombres de pesos que IA_A.py / IA_A_int8.npz."""
import json, math, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIR = os.path.dirname(os.path.abspath(__file__))


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True)
        return x / torch.sqrt(v + 1e-5) * self.weight


def rope_tab(T, dh, device):
    f = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, dtype=torch.float32, device=device) / dh))
    a = torch.arange(T, dtype=torch.float32, device=device)[:, None] * f[None, :]
    return torch.cos(a), torch.sin(a)


def rope(x, cos, sin):
    d2 = cos.shape[-1]
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    """GQA: q (d->d), kv (d->2*(kv_h*dh)), o (d->d)."""
    def __init__(self, d, h, kv_h):
        super().__init__()
        self.h, self.kv_h, self.dh = h, kv_h, d // h
        self.q = nn.Linear(d, d, bias=True)
        self.kv = nn.Linear(d, 2 * kv_h * self.dh, bias=True)
        self.o = nn.Linear(d, d, bias=True)

    def forward(self, x, mem, cos, sin, causal=False, use_rope=True, pad_mask=None):
        # x: (T,B,D) al estilo numpy del original; mem: (S,B,D)
        T, B, _ = x.shape
        S = mem.shape[0]
        q = self.q(x).reshape(T, B, self.h, self.dh).permute(2, 0, 1, 3)
        k, v = self.kv(mem).split(self.kv_h * self.dh, dim=-1)
        k = k.reshape(S, B, self.kv_h, self.dh).permute(2, 0, 1, 3)
        v = v.reshape(S, B, self.kv_h, self.dh).permute(2, 0, 1, 3)
        if use_rope:
            q = rope(q, cos[:, None, :], sin[:, None, :])
            k = rope(k, cos[:S, None, :], sin[:S, None, :])
        g = self.h // self.kv_h
        k = k.repeat_interleave(g, dim=0)
        v = v.repeat_interleave(g, dim=0)
        z = torch.einsum('htbd,hsbd->htbs', q, k) / math.sqrt(self.dh)
        if causal:
            tri = torch.triu(torch.full((T, S), float('-inf'), device=x.device), 1)
            z = z + tri[None, :, None, :]
        if pad_mask is not None:
            z = z.masked_fill(pad_mask[None, None, :, :], float('-inf'))
        w = torch.softmax(z, dim=-1)
        y = torch.einsum('htbs,hsbd->htbd', w, v)
        y = y.permute(1, 2, 0, 3).reshape(T, B, self.h * self.dh)
        return self.o(y)


class FF(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.gate = nn.Linear(d, ff, bias=True)
        self.up = nn.Linear(d, ff, bias=True)
        self.down = nn.Linear(ff, d, bias=True)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class EncBlock(nn.Module):
    def __init__(self, d, h, kv_h, ff):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.sa = Attn(d, h, kv_h)
        self.ff = FF(d, ff)

    def forward(self, x, cos, sin, pad_mask=None):
        y = self.n1(x)
        x = x + self.sa(y, y, cos, sin, pad_mask=pad_mask)
        x = x + self.ff(self.n2(x))
        return x


class IAA(nn.Module):
    def __init__(self, cfg, vq, va):
        super().__init__()
        d, h, kv_h, ff, L = cfg['d'], cfg['h'], cfg['kv_h'], cfg['ff'], cfg['capas']
        self.cfg = cfg
        self.eq = nn.Embedding(vq, d)
        self.ea = nn.Embedding(va, d)
        self.nq, self.na = RMSNorm(d), RMSNorm(d)
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()
        for _ in range(L):
            e = nn.Module()
            e.n1, e.n2 = RMSNorm(d), RMSNorm(d)
            e.sa = Attn(d, h, kv_h)
            e.ff = FF(d, ff)
            self.enc.append(e)
            dd = nn.Module()
            dd.n1, dd.n2, dd.n3 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
            dd.sa = Attn(d, h, kv_h)
            dd.ca = Attn(d, h, kv_h)
            dd.ff = FF(d, ff)
            self.dec.append(dd)

    def encode(self, ids):
        # ids: (T,B)
        cos, sin = rope_tab(ids.shape[0], self.cfg['d'] // self.cfg['h'], ids.device)
        x = self.eq(ids)
        pm = (ids == 0).t()  # (B,T) claves
        for blk in self.enc:
            y = blk.n1(x)
            x = x + blk.sa(y, y, cos, sin, pad_mask=pm)
            x = x + blk.ff(blk.n2(x))
        return self.nq(x)

    def decode(self, mem, ids, mem_pad=None, all_pos=False):
        cos, sin = rope_tab(ids.shape[0], self.cfg['d'] // self.cfg['h'], ids.device)
        x = self.ea(ids)
        for blk in self.dec:
            y = blk.n1(x)
            x = x + blk.sa(y, y, cos, sin, causal=True)
            x = x + blk.ca(blk.n2(x), mem, cos, sin, use_rope=False, pad_mask=mem_pad)
            x = x + blk.ff(blk.n3(x))
        h = self.na(x)
        if all_pos:
            return h @ self.ea.weight.T
        return h[-1] @ self.ea.weight.T

    def forward(self, q_ids, a_in, mem=None):
        mem = self.encode(q_ids) if mem is None else mem
        return self.decode(mem, a_in, mem_pad=(q_ids == 0).t(), all_pos=True)


def cargar_torch(dir_base=DIR, float32=True):
    cfg = json.load(open(os.path.join(dir_base, 'IA_A.json')))['cfg']
    P = np.load(os.path.join(dir_base, 'IA_A.npz'))
    m = IAA(cfg, P['eq.weight'].shape[0], P['ea.weight'].shape[0])
    sd = {}
    for k in P.files:
        t = torch.from_numpy(P[k]).float()
        if k.endswith('.weight') and ('.n' in k.lower() or k.split('.')[1] in ('n1', 'n2', 'n3')) and t.ndim == 1:
            pass
        sd[k] = t
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


if __name__ == '__main__':
    m = cargar_torch()
    print('modelo torch cargado, params:',
          f"{sum(p.numel() for p in m.parameters()):,}")
