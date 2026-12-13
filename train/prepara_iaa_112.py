# -*- coding: utf-8 -*-
"""Prepara IA_A 11.2 kila desde la 11.1: expande pesos (net2net) de d=512 a
d=576, anade 3 capas nuevas por lado (salida cero = identidad al inicio),
extiende los tokenizadores BPE con merges nuevos aprendidos del corpus v7 y
escribe IA_A/IA_A_112.npz + IA_A/IA_A_112.json sin tocar los archivos 11.1."""
import json, os, re, sys, gzip, random, math, time
from collections import Counter

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_A = os.path.join(RAIZ, 'IA_A')
random.seed(1122)
np.random.seed(1122)

D_OLD, D_NEW = 512, 576
H, KV_H, DH_OLD, DH_NEW = 8, 4, 64, 72
CAPAS_OLD, CAPAS_NEW = 8, 11
FF = 1536
MERGES_Q_NUEVOS = 1500
MERGES_A_NUEVOS = 2500

def norm_q(t):
    t = t.lower()
    for a, b in zip('áéíóúü', 'aeiouu'):
        t = t.replace(a, b)
    return t

def qtok(t):
    return re.findall(r"[a-z0-9ñ_']+", norm_q(t))

def atok(t):
    return re.findall(r"\w+(?:'\w+)?|[^\w\s]", t)

class BPE:
    def __init__(self, merges, vocab):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.vocab = list(vocab)
        self.id = {t: i for i, t in enumerate(self.vocab)}
        self.cache = {}

    def partir(self, w):
        r = self.cache.get(w)
        if r is None:
            s = ["▁" + w[0]] + list(w[1:])
            while len(s) > 1:
                k, i = min((self.rank.get((s[i], s[i + 1]), 10**9), i) for i in range(len(s) - 1))
                if k == 10**9:
                    break
                s[i:i + 2] = [s[i] + s[i + 1]]
            r = self.cache[w] = s
        return r

    def codificar(self, palabras):
        return [self.id.get(t, 3) for w in palabras for t in self.partir(w)]

def ampliar_bpe(bpe, textos, n_nuevos, limite=800000):
    """Entrena merges nuevos respetando los existentes (los viejos ganan siempre)."""
    freq = Counter()
    for t in textos:
        for w in t:
            freq[w] += 1
    del textos
    bpe.cache.clear()
    palabras = [(list(bpe.partir(w)), c) for w, c in freq.most_common(limite)]
    pares = Counter()
    donde = {}
    for idx, (s, c) in enumerate(palabras):
        for i in range(len(s) - 1):
            p = (s[i], s[i + 1])
            pares[p] += c
            donde.setdefault(p, set()).add(idx)

    def aplicar(idx, a, b, tok):
        s, cnt = palabras[idx]
        viejos = Counter(zip(s, s[1:]))
        ns, i = [], 0
        while i < len(s):
            if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                ns.append(tok)
                i += 2
            else:
                ns.append(s[i])
                i += 1
        palabras[idx] = (ns, cnt)
        nuevos_p = Counter(zip(ns, ns[1:]))
        for p, c2 in (viejos - nuevos_p).items():
            pares[p] -= c2
            donde.get(p, set()).discard(idx)
        for p, c2 in (nuevos_p - viejos).items():
            pares[p] += c2
            donde.setdefault(p, set()).add(idx)
        return bool(viejos.get((a, b)))

    nuevos = []
    negro = set()
    while len(nuevos) < n_nuevos and pares:
        (a, b), c = pares.most_common(1)[0]
        tok = a + b
        if c < 2 or tok in bpe.id or tok in negro:
            negro.add(tok)
            pares.pop((a, b), None)
            continue
        afectados = sorted(donde.get((a, b), set()))
        for i in afectados:
            aplicar(i, a, b, tok)
        pares.pop((a, b), None)
        donde.pop((a, b), None)
        nuevos.append((a, b))
        bpe.merges.append((a, b))
        bpe.rank[(a, b)] = len(bpe.merges) - 1
        bpe.vocab.append(tok)
        bpe.id[tok] = len(bpe.vocab) - 1
        bpe.cache.clear()
    return len(nuevos)

def mapa_fila(r):
    h, j = divmod(r, DH_NEW)
    return h * DH_OLD + (j % DH_OLD)

def mapa_kv(r):
    seg, p = divmod(r, KV_H * DH_NEW)
    h, j = divmod(p, DH_NEW)
    return seg * (KV_H * DH_OLD) + h * DH_OLD + (j % DH_OLD)

def expandir(W, mapa_in=None, mapa_out=None):
    if W.ndim == 1:
        mo = mapa_out or (lambda r: r % len(W))
        return W[np.array([mo(r) for r in range(D_NEW)])]
    Wo, Wi = W.shape
    no = D_NEW if (mapa_out or Wo == D_OLD) else Wo
    ni = D_NEW if (mapa_in or Wi == D_OLD) else Wi
    mo = mapa_out or (lambda r: r % Wo)
    mi = mapa_in or (lambda c: c % Wi)
    filas = np.array([mo(r) for r in range(no)])
    cols = np.array([mi(c) for c in range(ni)])
    return W[np.ix_(filas, cols)]

def attn_mapas(pref):
    return {
        pref + '.q.weight': (None, mapa_fila),
        pref + '.q.bias': (None, mapa_fila),
        pref + '.kv.weight': (None, mapa_kv),
        pref + '.kv.bias': (None, mapa_kv),
        pref + '.o.weight': (mapa_fila, None),
        pref + '.o.bias': (None, mapa_fila),
    }

def xav(r, c):
    return (np.random.randn(r, c) * math.sqrt(2.0 / (r + c))).astype(np.float32)

def main():
    t0 = time.time()
    m = json.load(open(os.path.join(DIR_A, 'IA_A.json'), encoding='utf-8'))
    tq, ta = BPE(*m['q']), BPE(*m['a'])

    print('cargando corpus v7 para el tokenizador...', flush=True)
    with gzip.open(os.path.join(RAIZ, 'datasets', 'dialogos_a_v7.json.gz'), 'rt', encoding='utf-8') as f:
        data = json.load(f)
    paso = max(1, len(data) // 250000)
    muestra = data[::paso]
    qs = [qtok(p['q']) for p in muestra]
    ans = [atok(p['a'][0] if isinstance(p['a'], list) else p['a']) for p in muestra]
    nq = ampliar_bpe(tq, qs, MERGES_Q_NUEVOS)
    na = ampliar_bpe(ta, ans, MERGES_A_NUEVOS)
    print(f'merges nuevos: q +{nq} (total {len(tq.merges)}), a +{na} (total {len(ta.merges)})', flush=True)

    P = np.load(os.path.join(DIR_A, 'IA_A_int8.npz'))
    W = {}
    for k in P.files:
        v = P[k]
        if k.endswith('|q'):
            s = P[k[:-2] + '|s']
            W[k[:-2]] = v.astype(np.float32) * (float(s) if s.ndim == 0 else s[:, None])
        elif k.endswith('|fp16'):
            W[k[:-5]] = v.astype(np.float32)
    del P
    print('pesos 11.1 cargados:', len(W), f'({time.time()-t0:.0f}s)', flush=True)

    mapas = {}
    for i in range(CAPAS_OLD):
        for blk in ('sa', 'ca'):
            mapas.update(attn_mapas(f'dec.{i}.{blk}'))
        mapas.update(attn_mapas(f'enc.{i}.sa'))

    Wo = {}
    for k, v in W.items():
        if k in mapas:
            mi, mo = mapas[k]
            Wo[k] = expandir(v, mi, mo)
        elif v.ndim == 2:
            Wo[k] = expandir(v)
        elif len(v) == D_OLD:
            Wo[k] = expandir(v)
        else:
            Wo[k] = v
    print('bloques viejos expandidos', f'({time.time()-t0:.0f}s)', flush=True)

    vq_old = Wo['eq.weight'].shape[0]
    va_old = Wo['ea.weight'].shape[0]
    vq_new, va_new = len(tq.vocab), len(ta.vocab)
    prom = Wo['eq.weight'].mean(axis=0)

    def crecer_emb(E, vn):
        X = np.zeros((vn, D_NEW), np.float32)
        X[:E.shape[0]] = E
        X[E.shape[0]:] = prom + np.random.randn(vn - E.shape[0], D_NEW).astype(np.float32) * 0.01
        return X

    Wo['eq.weight'] = crecer_emb(Wo['eq.weight'], vq_new)
    Wo['ea.weight'] = crecer_emb(Wo['ea.weight'], va_new)
    print(f'vocabularios: q {vq_old}->{vq_new}, a {va_old}->{va_new}', flush=True)

    for i in range(CAPAS_OLD, CAPAS_NEW):
        for lado in ('enc', 'dec'):
            pre = f'{lado}.{i}'
            Wo[pre + '.n1.weight'] = np.ones(D_NEW, np.float32)
            Wo[pre + '.n2.weight'] = np.ones(D_NEW, np.float32)
            sufs = ('sa', 'ca') if lado == 'dec' else ('sa',)
            for suf in sufs:
                Wo[pre + f'.{suf}.q.weight'] = xav(D_NEW, D_NEW)
                Wo[pre + f'.{suf}.q.bias'] = np.zeros(D_NEW, np.float32)
                Wo[pre + f'.{suf}.kv.weight'] = xav(D_NEW, 2 * KV_H * DH_NEW)
                Wo[pre + f'.{suf}.kv.bias'] = np.zeros(2 * KV_H * DH_NEW, np.float32)
                Wo[pre + f'.{suf}.o.weight'] = np.zeros((D_NEW, D_NEW), np.float32)
                Wo[pre + f'.{suf}.o.bias'] = np.zeros(D_NEW, np.float32)
            Wo[pre + '.ff.gate.weight'] = xav(FF, D_NEW)
            Wo[pre + '.ff.gate.bias'] = np.zeros(FF, np.float32)
            Wo[pre + '.ff.up.weight'] = xav(FF, D_NEW)
            Wo[pre + '.ff.up.bias'] = np.zeros(FF, np.float32)
            Wo[pre + '.ff.down.weight'] = np.zeros((D_NEW, FF), np.float32)
            Wo[pre + '.ff.down.bias'] = np.zeros(D_NEW, np.float32)
            if lado == 'dec':
                Wo[pre + '.n3.weight'] = np.ones(D_NEW, np.float32)
    print('capas nuevas 9-11 listas (salida cero = identidad)', flush=True)

    total = int(sum(v.size for v in Wo.values()))
    print('params 11.2:', f'{total:,}', flush=True)

    npz_out = {}
    for k, v in Wo.items():
        if v.ndim == 2:
            s = np.abs(v).max(axis=1) / 127.0
            s[s == 0] = 1.0
            npz_out[k + '|q'] = np.clip(np.round(v / s[:, None]), -127, 127).astype(np.int8)
            npz_out[k + '|s'] = s.astype(np.float32)
        else:
            npz_out[k + '|fp16'] = v.astype(np.float16)
    ruta_npz = os.path.join(DIR_A, 'IA_A_112.npz')
    np.savez(ruta_npz, **npz_out)
    print(f'IA_A_112.npz: {os.path.getsize(ruta_npz)/1e6:.1f} MB', flush=True)

    cfg = dict(m['cfg'])
    cfg.update({'d': D_NEW, 'h': H, 'kv_h': KV_H, 'capas': CAPAS_NEW, 'ff': FF,
                'version': '11.2 kila'})
    nuevo = {'cfg': cfg, 'q': [tq.merges, tq.vocab], 'a': [ta.merges, ta.vocab],
             'palabras': m['palabras'], 'mayus': m.get('mayus', {}),
             'gate': m.get('gate', 0.35)}
    json.dump(nuevo, open(os.path.join(DIR_A, 'IA_A_112.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print('IA_A_112.json escrito', flush=True)

    ej = tq.codificar(qtok('hola como estas'))
    print('prueba tokenizador q:', ej[:12], flush=True)
    print('listo', f'({time.time()-t0:.0f}s)', flush=True)

if __name__ == '__main__':
    main()
