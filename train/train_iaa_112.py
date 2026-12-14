# -*- coding: utf-8 -*-
"""Fine-tuning de IA_A 11.2 kila (96M params) sobre dialogos viejos + corpus v7.
Uso: python train_iaa_112.py [pasos] [batch] [lr]   (por defecto 2500 / 8 / 1e-4)"""
import os, sys, json, gzip, math, time, random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from iaa_model import IAA

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_A = os.path.join(RAIZ, 'IA_A')
random.seed(912); torch.manual_seed(912)
torch.set_num_threads(int(os.environ.get('IAA_HILOS', '4')))

MAXQ, MAXA = 32, 64
PAD, BOS, EOS, UNK = 0, 1, 2, 3

import re as _re
def sin_acentos(t):
    for a, b in zip("áéíóúü", "aeiouu"):
        t = t.replace(a, b)
    return t
def qtok(t):
    return _re.findall(r"[a-z0-9ñ_']+", sin_acentos(t.lower()))
def atok(t):
    return _re.findall(r"\w+(?:'\w+)?|[^\w\s]", t)

class BPE:
    def __init__(self, merges, vocab):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.id = {t: i for i, t in enumerate(vocab)}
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

def cargar_corpus(max_viejos=None, max_nuevos=None):
    if max_viejos is None:
        max_viejos = int(os.environ.get('IAA_VIEJOS_CAP', '500000'))
    if max_nuevos is None:
        max_nuevos = int(os.environ.get('IAA_V7_CAP', '1200000'))
    if os.environ.get('IAA_REF_V9'):
        max_viejos = 0
        max_nuevos = 0
    ruta_meta = os.path.join(DIR_A, 'IA_A_112.json')
    if not os.path.exists(ruta_meta):
        ruta_meta = os.path.join(DIR_A, 'IA_A.json')
    m = json.load(open(ruta_meta, encoding='utf-8'))
    tq, ta = BPE(*m['q']), BPE(*m['a'])
    ejemplos = []

    if max_viejos:
        with gzip.open(os.path.join(DIR_A, 'dialogos.json.gz'), 'rt', encoding='utf-8') as f:
            viejos = json.load(f)
        random.shuffle(viejos)
        n_v = 0
        for p in viejos:
            if n_v >= max_viejos:
                break
            a = p['a'] if isinstance(p['a'], list) else [p['a']]
            qi = tq.codificar(qtok(p['q']))[:MAXQ]
            if not qi:
                continue
            ejemplos.append((qi, [BOS] + ta.codificar(atok(a[0]))[:MAXA - 1] + [EOS]))
            n_v += 1
    else:
        n_v = 0

    if max_nuevos:
        with gzip.open(os.path.join(RAIZ, 'datasets', 'dialogos_a_v7.json.gz'), 'rt', encoding='utf-8') as f:
            nuevos = json.load(f)
        random.shuffle(nuevos)
        n_n = 0
        for p in nuevos:
            if n_n >= max_nuevos:
                break
            a = p['a'][0] if isinstance(p['a'], list) else p['a']
            qi = tq.codificar(qtok(p['q']))[:MAXQ]
            if not qi:
                continue
            ejemplos.append((qi, [BOS] + ta.codificar(atok(a))[:MAXA - 1] + [EOS]))
            n_n += 1
    else:
        n_n = 0

    ruta_v8 = os.path.join(RAIZ, 'datasets', 'dialogos_a_v8.json.gz')
    if os.path.exists(ruta_v8):
        with gzip.open(ruta_v8, 'rt', encoding='utf-8') as f:
            v8 = json.load(f)
        random.shuffle(v8)
        n_8 = 0
        peso = int(os.environ.get('IAA_V8_PESO', '12'))
        for p in v8:
            a = p['a'][0] if isinstance(p['a'], list) else p['a']
            qi = tq.codificar(qtok(p['q']))[:MAXQ]
            if not qi:
                continue
            ej = [BOS] + ta.codificar(atok(a))[:MAXA - 1] + [EOS]
            for _ in range(peso):
                ejemplos.append((qi, ej))
            n_8 += 1
        print(f'v8: {n_8} ejemplos x peso {peso}', flush=True)

    ruta_v9 = os.path.join(RAIZ, 'datasets', 'dialogos_a_v9.json.gz')
    if os.path.exists(ruta_v9):
        with gzip.open(ruta_v9, 'rt', encoding='utf-8') as f:
            v9 = json.load(f)
        random.shuffle(v9)
        n_9 = 0
        peso9 = int(os.environ.get('IAA_V9_PESO', '8'))
        for p in v9:
            a = p['a'][0] if isinstance(p['a'], list) else p['a']
            qi = tq.codificar(qtok(p['q']))[:MAXQ]
            if not qi:
                continue
            ej = [BOS] + ta.codificar(atok(a))[:MAXA - 1] + [EOS]
            for _ in range(peso9):
                ejemplos.append((qi, ej))
            n_9 += 1
        print(f'v9: {n_9} ejemplos x peso {peso9}', flush=True)
    print(f'ejemplos: {len(ejemplos)} (viejos {n_v}, nuevos v7 {n_n})', flush=True)
    return ejemplos

def collate(batch):
    lq = max(len(q) for q, _ in batch)
    la = max(len(a) for _, a in batch)
    q_ids = torch.full((lq, len(batch)), PAD, dtype=torch.long)
    in_ids = torch.full((la, len(batch)), PAD, dtype=torch.long)
    tg_ids = torch.full((la, len(batch)), PAD, dtype=torch.long)
    for i, (q, a) in enumerate(batch):
        q_ids[:len(q), i] = torch.tensor(q)
        in_ids[:len(a), i] = torch.tensor(a)
        tg_ids[:len(a) - 1, i] = torch.tensor(a[1:])
    return q_ids, in_ids, tg_ids

def cargar_modelo():
    ruta_meta = os.path.join(DIR_A, 'IA_A_112.json')
    if not os.path.exists(ruta_meta):
        ruta_meta = os.path.join(DIR_A, 'IA_A.json')
    m = json.load(open(ruta_meta))
    cfg = m['cfg']
    ruta_npz = os.path.join(DIR_A, 'IA_A_112.npz')
    if not os.path.exists(ruta_npz):
        ruta_npz = os.path.join(DIR_A, 'IA_A_int8.npz')
    P = np.load(ruta_npz)
    model = IAA(cfg, len(m['q'][1]), len(m['a'][1]))
    sd = {}
    for k in P.files:
        v = P[k]
        if k.endswith('|q'):
            s = P[k[:-2] + '|s']
            sd[k[:-2]] = torch.from_numpy(v.astype(np.float32) * (s[:, None] if s.ndim else float(s)))
        elif k.endswith('|fp16'):
            sd[k[:-5]] = torch.from_numpy(v.astype(np.float32))
    model.load_state_dict(sd, strict=True)
    print('params:', f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    return model

def main():
    pasos = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4

    model = cargar_modelo()
    data = cargar_corpus()
    random.shuffle(data)

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=0.01)
    warmup = 150
    crit = nn.CrossEntropyLoss(ignore_index=PAD)
    model.train()
    t0 = time.time()
    running = 0.0
    cnt = 0
    order = list(range(len(data)))
    ptr = 0
    ckpt = os.path.join(RAIZ, 'train', 'ckpt_iaa_112.pt')
    for step in range(1, pasos + 1):
        if ptr + bs > len(order):
            random.shuffle(order)
            ptr = 0
        batch = [data[i] for i in order[ptr:ptr + bs]]
        ptr += bs
        q_ids, in_ids, tg_ids = collate(batch)
        logits = model(q_ids, in_ids)
        loss = crit(logits.reshape(-1, logits.shape[-1]), tg_ids.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr0 * min(step / warmup, 1.0) * (0.5 * (1 + math.cos(math.pi * min(step / pasos, 1.0))) * 0.9 + 0.1)
        for g in opt.param_groups:
            g['lr'] = lr
        opt.step()
        running += float(loss)
        cnt += 1
        if step % 50 == 0:
            dt = time.time() - t0
            print(f'paso {step}/{pasos} loss {running/cnt:.4f} lr {lr:.2e} {dt/step:.2f}s/paso eta {(pasos-step)*dt/step/60:.0f}min', flush=True)
            running = 0.0
            cnt = 0
        if step % 1000 == 0 or step == pasos:
            torch.save({'sd': model.state_dict(), 'step': step}, ckpt)
            print('checkpoint en paso', step, flush=True)

    state = model.state_dict()
    out = {k: v.detach().numpy().astype(np.float32) for k, v in state.items()}
    np.savez(os.path.join(DIR_A, 'IA_A_112_f32.npz'), **out)
    print('exportado IA_A_112_f32.npz', flush=True)

    npz_out = {}
    for k, v in out.items():
        if v.ndim == 2:
            s = np.abs(v).max(axis=1) / 127.0
            s[s == 0] = 1.0
            npz_out[k + '|q'] = np.clip(np.round(v / s[:, None]), -127, 127).astype(np.int8)
            npz_out[k + '|s'] = s.astype(np.float32)
        else:
            npz_out[k + '|fp16'] = v.astype(np.float16)
    ruta = os.path.join(DIR_A, 'IA_A_112_int8.npz')
    np.savez_compressed(ruta, **npz_out)
    print(f'exportado IA_A_112_int8.npz: {os.path.getsize(ruta)/1e6:.1f} MB', flush=True)

if __name__ == '__main__':
    main()
