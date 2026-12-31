#!/data/data/com.termux/files/usr/bin/python3
"""
IA_B 5.2 kion - Transformer real en NumPy puro
Encoder (7 capas) + decoder (9 capas) con self-attention multi-cabeza (4),
atencion cruzada, embeddings posicionales aprendidos, pre-LayerNorm y FFN.
Corpus: dialogos propios + chatterbot-corpus (GitHub) + geografia
(250 paises) + Wikipedia + matematicas generadas (numeros en palabras).
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

import numpy as np
import json, re, sys, math, random, time, difflib, unicodedata
from collections import deque

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("IA_B_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets", "corpus_v5.json"))
MODELO = os.path.join(DIR, "IA_B_int8.npz")
if not os.path.exists(MODELO):
    MODELO = os.path.join(DIR, "IA_B.npz")
META = os.path.join(DIR, "IA_B.json")

D, H, F = 320, 4, 1280
NE, ND = 5, 7
QE, AE = 24, 62
try:
    _meta0 = json.load(open(META, encoding="utf-8"))
    D, H, F = _meta0["D"], _meta0["H"], _meta0["F"]
    NE, ND = _meta0["NE"], _meta0["ND"]
    QE, AE = _meta0.get("QE", QE), _meta0.get("AE", AE)
except Exception:
    _meta0 = None
PAD, BOS, EOS, UNK = 0, 1, 2, 3
DROP = 0.1
NEG = -1e9
RAM_BAJO = os.environ.get("IA_B_RAM", "").lower() in ("bajo", "low", "1", "si", "yes")

CAP = {
    "ia_b": "IA_B", "ia": "IA", "python": "Python", "termux": "Termux",
    "android": "Android", "github": "GitHub", "numpy": "NumPy",
    "grok": "Grok", "claude": "Claude", "gemini": "Gemini", "gpt": "GPT"
}

UNIDADES = ['cero', 'uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez', 'once', 'doce', 'trece', 'catorce', 'quince', 'dieciseis', 'diecisiete', 'dieciocho', 'diecinueve', 'veinte', 'veintiuno', 'veintidos', 'veintitres', 'veinticuatro', 'veinticinco', 'veintiseis', 'veintisiete', 'veintiocho', 'veintinueve']
DECENAS = ['', '', 'veinti', 'treinta', 'cuarenta', 'cincuenta', 'sesenta', 'setenta', 'ochenta', 'noventa']
CENTENAS = ['', 'ciento', 'doscientos', 'trescientos', 'cuatrocientos', 'quinientos', 'seiscientos', 'setecientos', 'ochocientos', 'novecientos']

def num2es(n):
    n = int(n)
    if n < 30:
        return UNIDADES[n]
    if n < 100:
        d, u = divmod(n, 10)
        return DECENAS[d] + (UNIDADES[u] if u else '')
    if n == 100:
        return 'cien'
    if n < 1000:
        c, r = divmod(n, 100)
        return CENTENAS[c] + (' ' + num2es(r) if r else '')
    if n < 1000000:
        m, r = divmod(n, 1000)
        miles = 'mil' if m == 1 else num2es(m) + ' mil'
        return miles + (' ' + num2es(r) if r else '')
    return str(n)

def normalizar(t):
    return re.sub(r'\d+', lambda m: num2es(int(m.group())), t)

def tok(t):
    return re.findall(r"\w+|[¿¡.,!?;:]", normalizar(t.lower()), re.UNICODE)

def detok(ws):
    out = [CAP.get(w, w) for w in ws]
    s = ' '.join(out)
    s = re.sub(r" ([.,!?;:])", r"\1", s)
    s = re.sub(r"([¿¡]) ", r"\1", s)
    s = re.sub(r"([.!?]) (\w)", lambda m: m.group(1) + ' ' + m.group(2).upper(), s)
    s = re.sub(r"^([¿¡]?)(\w)", lambda m: m.group(1) + m.group(2).upper(), s)
    s = re.sub(r"IA_B cinco punto dos kion", "IA_B 5.2 kion", s, flags=re.IGNORECASE)
    s = re.sub(r"IA_B cinco kion", "IA_B 5.2 kion", s, flags=re.IGNORECASE)
    s = re.sub(r"IA_B 5[.,]?[01]? kion", "IA_B 5.2 kion", s, flags=re.IGNORECASE)
    return s

def xav(r, c):
    return (np.random.randn(r, c) * math.sqrt(2.0 / (r + c))).astype(np.float32)

def _dequantizar_npz(ruta):
    """Lee un npz int8/fp16 y devuelve pesos float32, liberando cada bloque al ir."""
    P = {}
    z = np.load(ruta)
    for k in z.files:
        if k.endswith("|q"):
            s = z[k[:-2] + "|s"]
            arr = z[k].astype(np.float32)
            arr *= (float(s) if s.ndim == 0 else s[:, None])
            P[k[:-2]] = arr
        elif k.endswith("|fp16"):
            P[k[:-5]] = z[k].astype(np.float32)
        else:
            P[k] = z[k].astype(np.float32)
    z.close()
    return P

class Wq8:
    """Matriz int8 en RAM; se dequantiza solo al usarse (modo RAM bajo)."""
    _lruc = []
    _max = 2

    def __init__(self, q, s):
        self._q = q
        self._s = s

    @property
    def shape(self):
        return self._q.shape

    @property
    def ndim(self):
        return self._q.ndim

    @property
    def size(self):
        return self._q.size

    @property
    def dtype(self):
        return np.float32

    def __array__(self, dtype=None):
        for i, (w, arr) in enumerate(Wq8._lruc):
            if w is self:
                Wq8._lruc.pop(i)
                Wq8._lruc.append((self, arr))
                return arr if dtype is None else arr.astype(dtype)
        arr = self._q.astype(np.float32)
        arr *= (float(self._s) if self._s.ndim == 0 else self._s[:, None])
        Wq8._lruc.append((self, arr))
        if len(Wq8._lruc) > Wq8._max:
            Wq8._lruc.pop(0)
        return arr if dtype is None else arr.astype(dtype)

    def __getitem__(self, i):
        return np.asarray(self)[i]

# ---------- primitivas ----------
def layernorm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(v + 1e-5)
    xh = (x - mu) * inv
    return xh * g + b, (xh, inv)

def ln_bwd(dy, xh, inv, g):
    dg = (dy * xh).sum(axis=(0, 1))
    db = dy.sum(axis=(0, 1))
    dxh = dy * g
    m = dxh.mean(-1, keepdims=True)
    dot = (dxh * xh).mean(-1, keepdims=True)
    dx = inv * (dxh - m - xh * dot)
    return dx, dg, db

def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)

def heads(x, B, T):
    return x.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)

def unheads(x, B, T):
    return x.transpose(0, 2, 1, 3).reshape(B, T, D)

def attn_fwd(q, k, v, mask):
    s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(D // H) + mask
    p = softmax(s)
    return p @ v, (q, k, v, p)

def attn_bwd(dout, cache):
    q, k, v, p = cache
    dp = dout @ v.transpose(0, 1, 3, 2)
    dv = p.transpose(0, 1, 3, 2) @ dout
    ds = p * (dp - (dp * p).sum(-1, keepdims=True))
    ds /= math.sqrt(D // H)
    dq = ds @ k
    dk = ds.transpose(0, 1, 3, 2) @ q
    return dq, dk, dv

def proj_bwd(dy, x, P, G, pre, w):
    """y = x@W -> devuelve dx y pone G[W]. x: (B,T,D), dy: (B,T,D)"""
    G[pre + '_' + w] = x.reshape(-1, D).T @ dy.reshape(-1, D)
    return dy @ P[pre + '_' + w].T

# ---------- bloques ----------
def selfattn_fwd(x, P, pre, mask, C):
    B, T, _ = x.shape
    q = heads(x @ P[pre + '_wq'], B, T)
    k = heads(x @ P[pre + '_wk'], B, T)
    v = heads(x @ P[pre + '_wv'], B, T)
    oh, c = attn_fwd(q, k, v, mask)
    o = unheads(oh, B, T)
    y = o @ P[pre + '_wo']
    C[pre] = (x, c, o)
    return y

def selfattn_bwd(dy, P, G, C, pre):
    x, c, o = C[pre]
    B, T, _ = x.shape
    do = dy @ P[pre + '_wo'].T
    G[pre + '_wo'] = o.reshape(-1, D).T @ dy.reshape(-1, D)
    dq, dk, dv = attn_bwd(heads(do, B, T), c)
    dq, dk, dv = unheads(dq, B, T), unheads(dk, B, T), unheads(dv, B, T)
    dx = proj_bwd(dq, x, P, G, pre, 'wq') + proj_bwd(dk, x, P, G, pre, 'wk') + proj_bwd(dv, x, P, G, pre, 'wv')
    return dx

def ffn_fwd(x, P, pre, C):
    hpre = x @ P[pre + '_f1'] + P[pre + '_f1b']
    h = np.maximum(hpre, 0)
    y = h @ P[pre + '_f2'] + P[pre + '_f2b']
    C[pre + '_f'] = (x, hpre, h)
    return y

def ffn_bwd(dy, P, G, C, pre):
    x, hpre, h = C[pre + '_f']
    G[pre + '_f2'] = h.reshape(-1, F).T @ dy.reshape(-1, D)
    G[pre + '_f2b'] = dy.sum(axis=(0, 1))
    dh = dy @ P[pre + '_f2'].T
    dh = dh * (hpre > 0)
    dx = dh @ P[pre + '_f1'].T
    G[pre + '_f1'] = x.reshape(-1, D).T @ dh.reshape(-1, F)
    G[pre + '_f1b'] = dh.sum(axis=(0, 1))
    return dx

def drop(x, train):
    if train and DROP > 0:
        return x * (np.random.random(x.shape) > DROP).astype(np.float32) / (1 - DROP)
    return x

def enc_layer_fwd(x, pre, P, mask, train, C):
    n, ln1 = layernorm(x, P[pre + '_ln1g'], P[pre + '_ln1b'])
    a = selfattn_fwd(n, P, pre + '_sa', mask, C)
    x = x + drop(a, train)
    n2, ln2 = layernorm(x, P[pre + '_ln2g'], P[pre + '_ln2b'])
    f = ffn_fwd(n2, P, pre, C)
    x = x + drop(f, train)
    C[pre + '_ln'] = (ln1, ln2)
    return x

def enc_layer_bwd(dx, pre, P, G, C):
    ln1, ln2 = C[pre + '_ln']
    dn2 = ffn_bwd(dx, P, G, C, pre)
    dln2, dg2, db2 = ln_bwd(dn2, *ln2, P[pre + '_ln2g'])
    G[pre + '_ln2g'], G[pre + '_ln2b'] = dg2, db2
    dx1 = dx + dln2
    dn1 = selfattn_bwd(dx1, P, G, C, pre + '_sa')
    dln1, dg1, db1 = ln_bwd(dn1, *ln1, P[pre + '_ln1g'])
    G[pre + '_ln1g'], G[pre + '_ln1b'] = dg1, db1
    return dx1 + dln1

def cross_fwd(x, enc_out, P, pre, mask, C):
    B, T, _ = x.shape
    Te = enc_out.shape[1]
    n, ln = layernorm(x, P[pre + '_ln2g'], P[pre + '_ln2b'])
    q = heads(n @ P[pre + '_cx_wq'], B, T)
    k = heads(enc_out @ P[pre + '_cx_wk'], B, Te)
    v = heads(enc_out @ P[pre + '_cx_wv'], B, Te)
    oh, c = attn_fwd(q, k, v, mask)
    o = unheads(oh, B, T)
    y = o @ P[pre + '_cx_wo']
    C[pre + '_cx'] = (n, c, o, enc_out, ln)
    return y

def cross_bwd(dy, P, G, C, pre):
    n, c, o, enc_out, ln2 = C[pre + '_cx']
    B, T, _ = n.shape
    Te = enc_out.shape[1]
    do = dy @ P[pre + '_cx_wo'].T
    G[pre + '_cx_wo'] = o.reshape(-1, D).T @ dy.reshape(-1, D)
    dq, dk, dv = attn_bwd(heads(do, B, T), c)
    dq = unheads(dq, B, T)
    dk = unheads(dk, B, Te)
    dv = unheads(dv, B, Te)
    dn = proj_bwd(dq, n, P, G, pre, 'cx_wq')
    G[pre + '_cx_wk'] = enc_out.reshape(-1, D).T @ dk.reshape(-1, D)
    G[pre + '_cx_wv'] = enc_out.reshape(-1, D).T @ dv.reshape(-1, D)
    denc = dk @ P[pre + '_cx_wk'].T + dv @ P[pre + '_cx_wv'].T
    dn2, dg2, db2 = ln_bwd(dn, *ln2, P[pre + '_ln2g'])
    G[pre + '_ln2g'], G[pre + '_ln2b'] = dg2, db2
    return dn2, denc

def dec_layer_fwd(x, enc_out, pre, P, self_mask, cross_mask, train, C):
    n, ln1 = layernorm(x, P[pre + '_ln1g'], P[pre + '_ln1b'])
    a = selfattn_fwd(n, P, pre + '_sa', self_mask, C)
    x2 = x + drop(a, train)
    cx = cross_fwd(x2, enc_out, P, pre, cross_mask, C)
    x3 = x2 + drop(cx, train)
    n3, ln3 = layernorm(x3, P[pre + '_ln3g'], P[pre + '_ln3b'])
    f = ffn_fwd(n3, P, pre, C)
    x4 = x3 + drop(f, train)
    C[pre + '_ln'] = (ln1, ln3)
    return x4

def dec_layer_bwd(dx, pre, P, G, C):
    ln1, ln3 = C[pre + '_ln']
    dn3 = ffn_bwd(dx, P, G, C, pre)
    dln3, dg3, db3 = ln_bwd(dn3, *ln3, P[pre + '_ln3g'])
    G[pre + '_ln3g'], G[pre + '_ln3b'] = dg3, db3
    dx3 = dx + dln3
    dn2, denc = cross_bwd(dx3, P, G, C, pre)
    dx2 = dx3 + dn2
    dn1 = selfattn_bwd(dx2, P, G, C, pre + '_sa')
    dln1, dg1, db1 = ln_bwd(dn1, *ln1, P[pre + '_ln1g'])
    G[pre + '_ln1g'], G[pre + '_ln1b'] = dg1, db1
    dx = dx2 + dln1
    return dx, denc

# ---------- construccion ----------
def init_params(V):
    P = {}
    P['emb'] = (np.random.randn(V, D) * 0.02).astype(np.float32)
    P['posq'] = (np.random.randn(QE, D) * 0.02).astype(np.float32)
    P['posa'] = (np.random.randn(AE + 1, D) * 0.02).astype(np.float32)
    for i in range(NE):
        pre = f'e{i}'
        for w in ('wq', 'wk', 'wv', 'wo'):
            P[f'{pre}_sa_{w}'] = xav(D, D)
        P[f'{pre}_f1'], P[f'{pre}_f1b'] = xav(D, F), np.zeros(F, np.float32)
        P[f'{pre}_f2'], P[f'{pre}_f2b'] = xav(F, D), np.zeros(D, np.float32)
        P[f'{pre}_ln1g'], P[f'{pre}_ln1b'] = np.ones(D, np.float32), np.zeros(D, np.float32)
        P[f'{pre}_ln2g'], P[f'{pre}_ln2b'] = np.ones(D, np.float32), np.zeros(D, np.float32)
    for j in range(ND):
        pre = f'd{j}'
        for suf in ('sa', 'cx'):
            for w in ('wq', 'wk', 'wv', 'wo'):
                P[f'{pre}_{suf}_{w}'] = xav(D, D)
        P[f'{pre}_f1'], P[f'{pre}_f1b'] = xav(D, F), np.zeros(F, np.float32)
        P[f'{pre}_f2'], P[f'{pre}_f2b'] = xav(F, D), np.zeros(D, np.float32)
        for ln in ('ln1', 'ln2', 'ln3'):
            P[f'{pre}_{ln}g'], P[f'{pre}_{ln}b'] = np.ones(D, np.float32), np.zeros(D, np.float32)
    P['fin_g'] = np.ones(D, np.float32)
    P['fin_b'] = np.zeros(D, np.float32)
    P['wout'] = xav(D, V)
    P['bout'] = np.zeros(V, np.float32)
    return P

def nparams(P):
    return sum(v.size for v in P.values())

def pad_mask(ids):
    m = np.zeros(ids.shape, np.float32)
    m[ids == PAD] = NEG
    return m[:, None, None, :]

def causal_mask(T):
    m = np.zeros((T, T), np.float32)
    m[np.triu_indices(T, 1)] = NEG
    return m.reshape(1, 1, T, T)

def forward_batch(P, q_ids, in_ids, V, train):
    B, Te = q_ids.shape
    Tb = in_ids.shape[1]
    C = {}
    xq = P['emb'][q_ids] + P['posq'][:Te]
    em = pad_mask(q_ids)
    for i in range(NE):
        xq = enc_layer_fwd(xq, f'e{i}', P, em, train, C)
    enc_out = xq
    xd = P['emb'][in_ids] + P['posa'][:Tb]
    sm = causal_mask(Tb) + pad_mask(in_ids)
    cm = pad_mask(q_ids)
    denc = np.zeros_like(enc_out)
    for j in range(ND):
        xd = dec_layer_fwd(xd, enc_out, f'd{j}', P, sm, cm, train, C)
    nfin, lnf = layernorm(xd, P['fin_g'], P['fin_b'])
    logits = nfin @ P['wout'] + P['bout']
    return logits, C, (lnf, enc_out)

def backward_batch(P, G, C, dz, aux):
    lnf, enc_out = aux
    dh = dz @ P['wout'].T
    G['wout'] = lnf[0].reshape(-1, D).T @ dz.reshape(-1, dz.shape[-1])
    G['bout'] = dz.sum(axis=(0, 1))
    dfin, dfg, dfb = ln_bwd(dh, *lnf, P['fin_g'])
    G['fin_g'], G['fin_b'] = dfg, dfb
    denc = np.zeros_like(enc_out)
    dh = dfin
    for j in reversed(range(ND)):
        dh, de = dec_layer_bwd(dh, f'd{j}', P, G, C)
        denc += de
    for i in reversed(range(NE)):
        denc = enc_layer_bwd(denc, f'e{i}', P, G, C)
    return denc, dh

# ---------- entrenamiento ----------
def preparar_datos(V, vocab):
    pares = json.load(open(DATA, encoding='utf-8'))
    X, Yin, Yt = [], [], []
    for p in pares:
        q = tok(p['q'])[:QE - 1]
        a = tok(p['a'])[:AE - 1]
        if not q or not a:
            continue
        qi = [vocab.get(w, UNK) for w in q]
        ai = [vocab.get(w, UNK) for w in a]
        X.append(qi)
        Yin.append([BOS] + ai)
        Yt.append(ai + [EOS])
    return X, Yin, Yt

def entrenar(epocas=30, lr0=3e-4, bs=32, desde=False, warmup_steps=500):
    np.random.seed(42)
    random.seed(42)
    pares = json.load(open(DATA, encoding='utf-8'))
    freq = {}
    for p in pares:
        for w in tok(p['q']) + tok(p['a']):
            freq[w] = freq.get(w, 0) + 1
    V_MAX = int(os.environ.get('IA_B_VMAX', '26000'))
    if desde:
        meta_vocab = json.load(open(META, encoding='utf-8'))['vocab']
        viejas = set(meta_vocab)
        vocab_list = list(meta_vocab) + [w for w, c in sorted(freq.items(), key=lambda kv: -kv[1]) if w not in viejas][:max(0, V_MAX - len(meta_vocab))]
    else:
        vocab_list = ['<pad>', '<s>', '</s>', '<unk>'] + [w for w, c in sorted(freq.items(), key=lambda kv: -kv[1])]
    vocab = {w: i for i, w in enumerate(vocab_list)}
    V = len(vocab_list)

    X, Yin, Yt = preparar_datos(vocab, vocab)
    n = len(X)
    print(f"{len(pares)} pares | {n} ejemplos | vocab={V} | d={D} H={H} F={F} enc={NE} dec={ND}", flush=True)

    if desde:
        P = _dequantizar_npz(MODELO)
        if desde and V > len(P['emb']):
            Vold = len(P['emb'])
            print(f'expansion de vocabulario: {Vold} -> {V}', flush=True)
            prom = P['emb'].mean(axis=0)
            emb = np.zeros((V, D), np.float32)
            emb[:Vold] = P['emb']
            emb[Vold:] = prom
            wout = np.zeros((D, V), np.float32)
            wout[:, :Vold] = P['wout']
            P['emb'] = emb
            P['wout'] = wout
            bout = np.zeros(V, np.float32)
            bout[:len(P['bout'])] = P['bout']
            P['bout'] = bout
        print('fine-tuning desde checkpoint existente', flush=True)
    else:
        P = init_params(V)
    print(f"params: {nparams(P):,}", flush=True)
    M = {k: np.zeros_like(v, dtype=np.float32) for k, v in P.items()}
    S = {k: np.zeros_like(v, dtype=np.float32) for k, v in P.items()}
    G = {k: None for k in P}

    steps_per_ep = math.ceil(n / bs)
    total_steps = epocas * steps_per_ep
    t = 0
    t0 = time.time()
    mejor = float('inf')
    warmup = warmup_steps

    for ep in range(1, epocas + 1):
        orden = np.random.permutation(n)
        tot, cnt = 0.0, 0
        for s in range(0, n, bs):
            idx = orden[s:s + bs]
            B = len(idx)
            lq = max(len(X[i]) for i in idx)
            la = max(len(Yin[i]) for i in idx)
            q_ids = np.full((B, lq), PAD, np.int64)
            in_ids = np.full((B, la), PAD, np.int64)
            tg_ids = np.full((B, la), PAD, np.int64)
            for r, i in enumerate(idx):
                q_ids[r, :len(X[i])] = X[i]
                in_ids[r, :len(Yin[i])] = Yin[i]
                tg_ids[r, :len(Yt[i])] = Yt[i]

            logits, C, aux = forward_batch(P, q_ids, in_ids, V, True)
            tgt_mask = (tg_ids != PAD)
            zmax = logits.max(-1, keepdims=True)
            e = np.exp(logits - zmax)
            p = e / e.sum(-1, keepdims=True)
            filas, cols = np.where(tgt_mask)
            tgt = tg_ids[filas, cols]
            perd = float(-np.log(p[filas, cols, tgt] + 1e-9).sum())
            dz = p
            dz[filas, cols, tgt] -= 1.0
            dz /= max(len(filas), 1)
            dz *= tgt_mask[:, :, None]

            for k in P:
                G[k] = np.zeros_like(P[k])
            dxq, dxd = backward_batch(P, G, C, dz, aux)

            dEmb = np.zeros_like(P['emb'])
            np.add.at(dEmb, q_ids.ravel(), dxq.reshape(-1, D))
            np.add.at(dEmb, in_ids.ravel(), dxd.reshape(-1, D))
            G['emb'] = dEmb
            G['posq'][:dxq.shape[1]] = dxq.sum(axis=0)
            G['posa'][:dxd.shape[1]] = dxd.sum(axis=0)

            t += 1
            if t < warmup:
                lr = lr0 * t / warmup
            else:
                prog = (t - warmup) / max(total_steps - warmup, 1)
                lr = 0.1 * lr0 + 0.9 * lr0 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

            gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
            if t % 100 == 0:
                nw = math.sqrt(float((G['wout'] ** 2).sum()))
                nb = math.sqrt(sum(float((G[k] ** 2).sum()) for k in G if k not in ('wout', 'emb', 'posq', 'posa')))
                print(f"  [gn total {gn:.2f} | wout {nw:.2f} | bloques {nb:.2f}]", flush=True)
            if gn > 5.0:
                esc = 5.0 / gn
                for k in G:
                    G[k] = G[k] * esc

            for k in P:
                M[k] = 0.9 * M[k] + 0.1 * G[k]
                S[k] = 0.999 * S[k] + 0.001 * (G[k] ** 2)
                mh = M[k] / (1 - 0.9 ** t)
                sh = S[k] / (1 - 0.999 ** t)
                P[k] -= (lr * mh / (np.sqrt(sh) + 1e-8)).astype(np.float32)

            tot += perd
            cnt += len(filas)
            if cnt and (s // bs) % 25 == 24:
                print(f"  paso {s // bs + 1}/{steps_per_ep}  perdida {tot / cnt:.4f}  ({time.time()-t0:.0f}s)", flush=True)

        perdida = tot / max(cnt, 1)
        print(f"epoca {ep:3d}/{epocas}  perdida {perdida:.4f}  lr {lr:.6f}  ({time.time()-t0:.0f}s)", flush=True)
        if perdida < mejor:
            mejor = perdida
            tmp = os.path.join(DIR, "tmp_IA_B.npz")
            np.savez(tmp, **P)
            os.replace(tmp, MODELO)
            json.dump({"vocab": vocab_list, "D": D, "H": H, "F": F, "NE": NE, "ND": ND,
                       "QE": QE, "AE": AE, "version": 5}, open(META, "w", encoding="utf-8"))
            print("  * mejor modelo guardado", flush=True)

    print("listo. params:", f"{nparams(P):,}", "| peso:", os.path.getsize(MODELO) // 1024, "KB", flush=True)

# ---------- inferencia ----------
_cache = {}

def liberar():
    """Suelta de verdad la memoria del motor (pesos, vocabulario, caches)."""
    _cache.clear()
    HECHOS.clear()
    import gc as _gc
    _gc.collect()
def cargar():
    if not _cache:
        m = json.load(open(META, encoding="utf-8"))
        if RAM_BAJO and MODELO.endswith("int8.npz"):
            z = np.load(MODELO)
            P = {}
            for k in z.files:
                if k.endswith("|q"):
                    P[k[:-2]] = Wq8(z[k], z[k[:-2] + "|s"])
                elif k.endswith("|fp16"):
                    P[k[:-5]] = z[k].astype(np.float32)
            z.close()
            _cache['P'] = P
        else:
            _cache['P'] = _dequantizar_npz(MODELO)
        _cache['vocab'] = m['vocab']
        _cache['vmap'] = {w: i for i, w in enumerate(m['vocab'])}
        _cache['inv'] = {i: w for i, w in enumerate(m['vocab'])}
        _cache['meta'] = m
    return _cache

def _sin_acentos(s):
    return ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')

def corregir(words, vocab):
    c = _cache.get('corr')
    if c is None or c[3] is not vocab:
        cand = [w for w in vocab if w not in ('<pad>', '<s>', '</s>', '<unk>')]
        sin_ac = {}
        for w in cand:
            sin_ac.setdefault(_sin_acentos(w), w)
        idx = {w: i for i, w in enumerate(vocab)}
        c = (cand, sin_ac, idx, vocab, {})
        _cache['corr'] = c
    cand, sin_ac, idx, _, memo = c
    out = []
    for w in words:
        if w in vocab:
            wa = sin_ac.get(_sin_acentos(w))
            if wa and wa != w and w not in ('cual', 'que') and len(w) > 3 and idx[wa] < idx[w]:
                out.append(wa)
            else:
                out.append(w)
            continue
        if _sin_acentos(w) in sin_ac:
            out.append(sin_ac[_sin_acentos(w)])
            continue
        if w not in memo:
            m = difflib.get_close_matches(w, cand, n=3, cutoff=0.78)
            memo[w] = m[0] if m else '<unk>'
        out.append(memo[w])
    return out

def codificar(P, vocab, pregunta, vmap):
    words = corregir(tok(pregunta), vocab)[:QE - 1]
    qi = np.array([[vmap.get(w, UNK) for w in (words or ['<unk>'])]], np.int64)
    B, Te = qi.shape
    C = {}
    xq = P['emb'][qi] + P['posq'][:Te]
    em = pad_mask(qi)
    for i in range(NE):
        xq = enc_layer_fwd(xq, f'e{i}', P, em, False, C)
    return xq, em

HECHOS = {}
_ART_HECHOS = {'de', 'del', 'el', 'la', 'los', 'las', 'un', 'una', 'unos', 'unas',
               'es', 'son', 'por', 'y', 'o', 'a', 'al', 'me', 'se', 'lo', 'sobre', 'hay',
               'oye', 'mira', 'ey', 'hey', 'dime', 'favor', 'porfa', 'ver', 'disculpa',
               'bueno', 'pues', 'eso', 'ya', 'vale', 'entonces'}

def _cargar_hechos(vocab):
    """Banco de hechos verificados con parafasis: dict clave -> respuesta."""
    if HECHOS:
        return HECHOS
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for nombre in ("corpus_refuerzo_v2.json", "corpus_refuerzo_extra.json"):
        ruta = os.path.join(raiz, "datasets", nombre)
        if not os.path.exists(ruta):
            continue
        try:
            for p in json.load(open(ruta, encoding="utf-8")):
                clave = " ".join(corregir(tok(p["q"]), vocab))
                if clave and clave not in HECHOS:
                    HECHOS[clave] = p["a"].strip()
        except Exception:
            pass
    return HECHOS

def _buscar_hecho(pregunta, vocab):
    hechos = _cargar_hechos(vocab)
    if not hechos:
        return None
    ws = corregir(tok(pregunta), vocab)
    clave = " ".join(ws)
    if clave in hechos:
        return hechos[clave]
    contenido = [w for w in ws if w not in _ART_HECHOS and w != "<unk>"]
    if len(contenido) < 2:
        return None
    cj = set(contenido)
    mejor = None
    for k, a in hechos.items():
        if cj <= set(k.split()):
            if mejor is None or len(k) < len(mejor[0]):
                mejor = (k, a)
    return mejor[1] if mejor else None

# Seguridad minima (media geometrica de la probabilidad por palabra) para dar
# una respuesta de la red. Por debajo, la red casi siempre inventa.
SEGURIDAD_MIN = 0.80
NO_SE = "Eso no lo se todavia. Prefiero no inventar."

def responder(pregunta, temp=0.6, top_p=0.88, maxn=60, verbose=False):
    c = cargar()
    P, vocab, inv = c['P'], c['vocab'], c['inv']
    hecho = _buscar_hecho(pregunta, vocab)
    if hecho:
        return hecho
    enc_out, em = codificar(P, vocab, pregunta, c['vmap'])
    Te = enc_out.shape[1]
    KX, VX = [], []
    for j in range(ND):
        pre = f'd{j}'
        KX.append(heads(enc_out @ P[pre + '_cx_wk'], 1, Te))
        VX.append(heads(enc_out @ P[pre + '_cx_wv'], 1, Te))
    Ks = [[] for _ in range(ND)]
    Vs = [[] for _ in range(ND)]
    tokn = BOS
    out = []
    logs = []
    hd = D // H
    for paso in range(maxn):
        h = P['emb'][[tokn]] + P['posa'][[min(paso, AE)]]
        for j in range(ND):
            pre = f'd{j}'
            n, _ = layernorm(h, P[pre + '_ln1g'], P[pre + '_ln1b'])
            q = heads(n @ P[pre + '_sa_wq'], 1, 1)
            k = heads(n @ P[pre + '_sa_wk'], 1, 1)
            v = heads(n @ P[pre + '_sa_wv'], 1, 1)
            Ks[j].append(k)
            Vs[j].append(v)
            Kc = np.concatenate(Ks[j], axis=2)
            Vc = np.concatenate(Vs[j], axis=2)
            oh, _ = attn_fwd(q, Kc, Vc, 0.0)
            a = unheads(oh, 1, 1) @ P[pre + '_sa_wo']
            h2 = h + a
            n2, _ = layernorm(h2, P[pre + '_ln2g'], P[pre + '_ln2b'])
            q2 = heads(n2 @ P[pre + '_cx_wq'], 1, 1)
            oh2, _ = attn_fwd(q2, KX[j], VX[j], em)
            cx = unheads(oh2, 1, 1) @ P[pre + '_cx_wo']
            h3 = h2 + cx
            n3, _ = layernorm(h3, P[pre + '_ln3g'], P[pre + '_ln3b'])
            hp = n3 @ P[pre + '_f1'] + P[pre + '_f1b']
            f = np.maximum(hp, 0) @ P[pre + '_f2'] + P[pre + '_f2b']
            h = h3 + f
        nf, _ = layernorm(h, P['fin_g'], P['fin_b'])
        z = (nf @ P['wout'] + P['bout'])[0, 0].astype(np.float64)
        z[PAD] = NEG
        z[BOS] = NEG
        if len(out) < 2:
            z[EOS] = NEG
        elif len(out) < 6:
            z[EOS] -= 3.0
        logits = z / max(temp, 0.05)
        for w in set(out[-12:]):
            logits[w] -= 2.5
        if len(out) >= 2 and out[-1] == out[-2]:
            logits[out[-1]] -= 5.0
        logits -= logits.max()
        pr = np.exp(logits)
        pr /= pr.sum()
        if pr.max() >= 0.55:
            nx = int(np.argmax(pr))
        else:
            orden = np.argsort(pr)[::-1]
            acum = np.cumsum(pr[orden])
            keep = orden[acum <= top_p]
            if len(keep) == 0:
                keep = orden[:1]
            kp = pr[keep] / pr[keep].sum()
            nx = int(np.random.choice(keep, p=kp))
        if nx == EOS:
            break
        real = z - z.max()
        logs.append(real[nx] - np.log(np.exp(real).sum()))
        out.append(nx)
        tokn = nx
    if not out or UNK in out or np.exp(np.mean(logs)) < SEGURIDAD_MIN:
        return NO_SE
    return detok([inv[i] for i in out])

def chat():
    print("=" * 52)
    print("  IA_B 5.2 kion  ·  Transformer  ·  camino propio")
    print("=" * 52)
    print("Escribe 'salir' para terminar · 'reset' para limpiar memoria\n")
    while True:
        try:
            t = input("tú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n¡hasta luego!")
            break
        if not t:
            continue
        if t.lower() in ("salir", "exit", "quit", "chao"):
            print("IA_B> Hasta luego. Sigo mejorando.")
            break
        print("IA_B>", responder(t))

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "entrenar":
        ep = int(args[1]) if len(args) > 1 else 30
        entrenar(epocas=ep)
    elif args and args[0] == "afinar":
        ep = int(args[1]) if len(args) > 1 else 6
        entrenar(epocas=ep, lr0=1e-4, desde=True, warmup_steps=150)
    elif args and args[0] == "mejorar":
        ep = int(args[1]) if len(args) > 1 else 4
        entrenar(epocas=ep, lr0=1.2e-4, desde='expand', warmup_steps=200, bs=48)
    elif args and args[0] == "decir":
        print(responder(" ".join(args[1:]), temp=0.5, top_p=0.9))
    else:
        chat()
