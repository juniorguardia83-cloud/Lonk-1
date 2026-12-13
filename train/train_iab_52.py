# -*- coding: utf-8 -*-
"""Prepara y entrena IA_B 5.2 kion desde la 5.1: expande pesos de D=320 a
D=576 (F=2048, encoder 7, decoder 9), amplía el vocabulario a 22 mil y hace
fine-tuning con el corpus v7 (1.37M nuevos) + muestra del corpus viejo.
Uso: python train_iab_52.py [pasos] [batch] [lr]   (por defecto 2500 / 16 / 2.5e-4)"""
import os, sys, json, gzip, math, time, random
from collections import Counter

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, 'IA_B'))
import IA_B as B

B.D, B.F, B.NE, B.ND = 576, 2048, 7, 9

random.seed(5221)
np.random.seed(5221)

D_OLD, D_NEW = 320, 576
F_OLD, F_NEW = 1280, 2048
NE_OLD, NE_NEW = 5, 7
ND_OLD, ND_NEW = 7, 9
V_MAX = 22000
N_VIEJOS = 150000

def exp_mat(W):
    Wo, Wi = W.shape
    no = D_NEW if Wo == D_OLD else F_NEW if Wo == F_OLD else Wo
    ni = D_NEW if Wi == D_OLD else F_NEW if Wi == F_OLD else Wi
    filas = np.array([r % Wo for r in range(no)])
    cols = np.array([c % Wi for c in range(ni)])
    return W[np.ix_(filas, cols)]

def expandir(P, vocab_nueva, V_old):
    Q = {}
    emb = exp_mat(P['emb'])
    prom = emb.mean(axis=0)
    Vn = len(vocab_nueva)
    Q['emb'] = np.zeros((Vn, D_NEW), np.float32)
    Q['emb'][:V_old] = emb
    if Vn > V_old:
        Q['emb'][V_old:] = prom + np.random.randn(Vn - V_old, D_NEW).astype(np.float32) * 0.01
    Q['posq'] = exp_mat(P['posq'])
    Q['posa'] = exp_mat(P['posa'])
    for i in range(NE_OLD):
        pre = f'e{i}'
        for w in ('wq', 'wk', 'wv', 'wo'):
            Q[f'{pre}_sa_{w}'] = exp_mat(P[f'{pre}_sa_{w}'])
        Q[f'{pre}_f1'] = exp_mat(P[f'{pre}_f1'])
        Q[f'{pre}_f1b'] = exp_mat(P[f'{pre}_f1b'].reshape(1, -1)).ravel()
        Q[f'{pre}_f2'] = exp_mat(P[f'{pre}_f2'])
        Q[f'{pre}_f2b'] = exp_mat(P[f'{pre}_f2b'].reshape(1, -1)).ravel()
        for ln in ('ln1', 'ln2'):
            Q[f'{pre}_{ln}g'] = exp_mat(P[f'{pre}_{ln}g'].reshape(1, -1)).ravel()
            Q[f'{pre}_{ln}b'] = exp_mat(P[f'{pre}_{ln}b'].reshape(1, -1)).ravel()
    for j in range(ND_OLD):
        pre = f'd{j}'
        for suf in ('sa', 'cx'):
            for w in ('wq', 'wk', 'wv', 'wo'):
                Q[f'{pre}_{suf}_{w}'] = exp_mat(P[f'{pre}_{suf}_{w}'])
        Q[f'{pre}_f1'] = exp_mat(P[f'{pre}_f1'])
        Q[f'{pre}_f1b'] = exp_mat(P[f'{pre}_f1b'].reshape(1, -1)).ravel()
        Q[f'{pre}_f2'] = exp_mat(P[f'{pre}_f2'])
        Q[f'{pre}_f2b'] = exp_mat(P[f'{pre}_f2b'].reshape(1, -1)).ravel()
        for ln in ('ln1', 'ln2', 'ln3'):
            Q[f'{pre}_{ln}g'] = exp_mat(P[f'{pre}_{ln}g'].reshape(1, -1)).ravel()
            Q[f'{pre}_{ln}b'] = exp_mat(P[f'{pre}_{ln}b'].reshape(1, -1)).ravel()
    Q['fin_g'] = exp_mat(P['fin_g'].reshape(1, -1)).ravel()
    Q['fin_b'] = exp_mat(P['fin_b'].reshape(1, -1)).ravel()
    wout = exp_mat(P['wout'])
    bout = exp_mat(P['bout'].reshape(1, -1)).ravel()
    Q['wout'] = np.zeros((D_NEW, Vn), np.float32)
    Q['wout'][:, :V_old] = wout
    bout_n = np.zeros(Vn, np.float32)
    bout_n[:V_old] = bout
    if Vn > V_old:
        prom_w = wout.mean(axis=1, keepdims=True)
        Q['wout'][:, V_old:] = prom_w + np.random.randn(D_NEW, Vn - V_old).astype(np.float32) * 0.01
        bout_n[V_old:] = bout.mean()
    Q['bout'] = bout_n

    def capa_identidad(pre, es_dec):
        for suf in (('sa', 'cx') if es_dec else ('sa',)):
            for w in ('wq', 'wk', 'wv'):
                Q[f'{pre}_{suf}_{w}'] = B.xav(D_NEW, D_NEW)
            Q[f'{pre}_{suf}_wo'] = np.zeros((D_NEW, D_NEW), np.float32)
        Q[f'{pre}_f1'] = B.xav(D_NEW, F_NEW)
        Q[f'{pre}_f1b'] = np.zeros(F_NEW, np.float32)
        Q[f'{pre}_f2'] = np.zeros((F_NEW, D_NEW), np.float32)
        Q[f'{pre}_f2b'] = np.zeros(D_NEW, np.float32)
        lns = ('ln1', 'ln2', 'ln3') if es_dec else ('ln1', 'ln2')
        for ln in lns:
            Q[f'{pre}_{ln}g'] = np.ones(D_NEW, np.float32)
            Q[f'{pre}_{ln}b'] = np.zeros(D_NEW, np.float32)

    for i in range(NE_OLD, NE_NEW):
        capa_identidad(f'e{i}', False)
    for j in range(ND_OLD, ND_NEW):
        capa_identidad(f'd{j}', True)
    return Q

def preparar(Vn, vmap):
    with gzip.open(os.path.join(RAIZ, 'datasets', 'corpus_b_v7.json.gz'), 'rt', encoding='utf-8') as f:
        nuevos = json.load(f)
    with open(os.path.join(RAIZ, 'datasets', 'corpus_v5.json'), encoding='utf-8') as f:
        viejos = json.load(f)
    random.shuffle(viejos)
    pares = nuevos + viejos[:N_VIEJOS]
    random.shuffle(pares)
    X, Yin, Yt = [], [], []
    for p in pares:
        q = B.tok(p['q'])[:B.QE - 1]
        a = B.tok(p['a'])[:B.AE - 1]
        if not q or not a:
            continue
        X.append(np.array([vmap.get(w, B.UNK) for w in q], np.int16))
        Yin.append(np.array([B.BOS] + [vmap.get(w, B.UNK) for w in a], np.int16))
        Yt.append(np.array([vmap.get(w, B.UNK) for w in a] + [B.EOS], np.int16))
    return X, Yin, Yt

def main():
    pasos = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else 2.5e-4
    t0 = time.time()

    print('cargando corpus para vocabulario...', flush=True)
    with gzip.open(os.path.join(RAIZ, 'datasets', 'corpus_b_v7.json.gz'), 'rt', encoding='utf-8') as f:
        nuevos = json.load(f)
    freq = Counter()
    for p in nuevos:
        for w in B.tok(p['q']) + B.tok(p['a']):
            freq[w] += 1
    meta_viejo = json.load(open(os.path.join(RAIZ, 'IA_B', 'IA_B.json'), encoding='utf-8'))
    vocab_list = list(meta_viejo['vocab'])
    viejas = set(vocab_list)
    for w, _ in sorted(freq.items(), key=lambda kv: -kv[1]):
        if len(vocab_list) >= V_MAX:
            break
        if w not in viejas:
            vocab_list.append(w)
    vmap = {w: i for i, w in enumerate(vocab_list)}
    V = len(vocab_list)
    print(f'vocab: {len(meta_viejo["vocab"])} -> {V}', flush=True)

    P_old = {k: v.astype(np.float32) for k, v in np.load(os.path.join(RAIZ, 'IA_B', 'IA_B.npz')).items()}
    V_old = P_old['emb'].shape[0]
    print('expandiendo pesos...', flush=True)
    P = expandir(P_old, vocab_list, V_old)
    del P_old
    print('params 5.2:', f"{sum(v.size for v in P.values()):,}", flush=True)

    print('preparando datos de entrenamiento...', flush=True)
    X, Yin, Yt = preparar(V, vmap)
    n = len(X)
    print(f'{n} ejemplos listos ({time.time()-t0:.0f}s)', flush=True)

    M = {k: np.zeros_like(v, dtype=np.float32) for k, v in P.items()}
    S = {k: np.zeros_like(v, dtype=np.float32) for k, v in P.items()}
    G = {k: None for k in P}
    warmup = 150
    t = 0
    for step in range(1, pasos + 1):
        idx = np.random.randint(0, n, bs)
        lq = max(len(X[i]) for i in idx)
        la = max(len(Yin[i]) for i in idx)
        q_ids = np.full((bs, lq), B.PAD, np.int64)
        in_ids = np.full((bs, la), B.PAD, np.int64)
        tg_ids = np.full((bs, la), B.PAD, np.int64)
        for r, i in enumerate(idx):
            q_ids[r, :len(X[i])] = X[i]
            in_ids[r, :len(Yin[i])] = Yin[i]
            tg_ids[r, :len(Yt[i])] = Yt[i]

        logits, C, aux = B.forward_batch(P, q_ids, in_ids, V, True)
        tgt_mask = (tg_ids != B.PAD)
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
        dxq, dxd = B.backward_batch(P, G, C, dz, aux)

        dEmb = np.zeros_like(P['emb'])
        np.add.at(dEmb, q_ids.ravel(), dxq.reshape(-1, B.D))
        np.add.at(dEmb, in_ids.ravel(), dxd.reshape(-1, B.D))
        G['emb'] = dEmb
        G['posq'][:dxq.shape[1]] = dxq.sum(axis=0)
        G['posa'][:dxd.shape[1]] = dxd.sum(axis=0)
        t += 1
        if t < warmup:
            lr = lr0 * t / warmup
        else:
            prog = (t - warmup) / max(pasos - warmup, 1)
            lr = 0.1 * lr0 + 0.9 * lr0 * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

        gn = math.sqrt(sum(float((g ** 2).sum()) for g in G.values()))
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

        if step % 25 == 0:
            dt = time.time() - t0
            print(f'paso {step}/{pasos} perdida {perd/max(len(filas),1):.3f} lr {lr:.2e} {dt/step:.2f}s/paso eta {(pasos-step)*dt/step/60:.0f}min', flush=True)

    print('guardando...', flush=True)
    np.savez(os.path.join(RAIZ, 'IA_B', 'IA_B_52.npz'), **P)
    npz_out = {}
    for k, v in P.items():
        if v.ndim == 2:
            s = np.abs(v).max(axis=1) / 127.0
            s[s == 0] = 1.0
            npz_out[k + '|q'] = np.clip(np.round(v / s[:, None]), -127, 127).astype(np.int8)
            npz_out[k + '|s'] = s.astype(np.float32)
        else:
            npz_out[k + '|fp16'] = v.astype(np.float16)
    ruta = os.path.join(RAIZ, 'IA_B', 'IA_B_int8.npz')
    np.savez_compressed(ruta, **npz_out)
    print(f'IA_B_int8.npz: {os.path.getsize(ruta)/1e6:.1f} MB', flush=True)
    json.dump({'vocab': vocab_list, 'D': B.D, 'H': B.H, 'F': B.F, 'NE': B.NE, 'ND': B.ND,
               'QE': B.QE, 'AE': B.AE, 'version': '5.2 kion'},
              open(os.path.join(RAIZ, 'IA_B', 'IA_B_52.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print('listo', flush=True)

if __name__ == '__main__':
    main()
