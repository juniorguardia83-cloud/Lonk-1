"""Reentrenamiento de IA_A 11 kila -> 11.2 kila en PyTorch.
Fine-tuning sobre dialogos viejos (refuerzo) + dialogos nuevos, desde los
pesos int8 des-cuantizados. Exporta de vuelta a int8 con el mismo formato
(|q + |s por filas, |fp16 en tensores 1D) para que IA_A.py lo siga leyendo.

Uso:  python3 train_ia_a_v112.py <pasos> <batch> <lr>
      python3 train_ia_a_v112.py 600 12 6e-5
Reanuda desde train/ckpt_iaa_v112.pt si existe.
Exporta solo con IA_A_EXPORT=1.
"""
import os, sys, json, gzip, math, time, random

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
DIR_A = os.path.join(RAIZ, 'IA_A')
sys.path.insert(0, AQUI)
sys.path.insert(0, DIR_A)

import numpy as np
import torch
import torch.nn as nn
from iaa_model import IAA

random.seed(99); torch.manual_seed(99)
torch.set_num_threads(2)

MAXQ, MAXA = 32, 64
PAD, BOS, EOS = 0, 1, 2

import re as _re
def sin_acentos(t):
    for a, b in zip("áéíóúü", "aeiouu"): t = t.replace(a, b)
    return t
def qtok(t): return _re.findall(r"[a-z0-9ñ_']+", sin_acentos(t.lower()))
def atok(t): return _re.findall(r"\w+(?:'\w+)?|[^\w\s]", t)

class BPE:
    def __init__(self, merges, vocab):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.vocab = vocab
        self.id = {t: i for i, t in enumerate(vocab)}
        self.cache = {}
    def partir(self, w):
        r = self.cache.get(w)
        if r is None:
            s = ["\u2581" + w[0]] + list(w[1:])
            while len(s) > 1:
                k, i = min((self.rank.get((s[i], s[i + 1]), 10**9), i) for i in range(len(s) - 1))
                if k == 10**9: break
                s[i:i + 2] = [s[i] + s[i + 1]]
            r = self.cache[w] = s
        return r
    def codificar(self, palabras):
        return [self.id.get(t, 3) for w in palabras for t in self.partir(w)]

def cargar_tokenizadores():
    m = json.load(open(os.path.join(DIR_A, 'IA_A.json'), encoding='utf-8'))
    return BPE(*m['q']), BPE(*m['a'])

def dequantizar():
    """IA_A_int8.npz -> state dict float32 con nombres originales."""
    zi = np.load(os.path.join(DIR_A, 'IA_A_int8.npz'))
    P = {}
    for k in zi.files:
        v = zi[k]
        if k.endswith("|q"):
            n = k[:-2]; s = zi[n + "|s"]
            P[n] = v.astype(np.float32) * (float(s) if s.ndim == 0 else s[:, None])
        elif k.endswith("|fp16"):
            P[k[:-5]] = v.astype(np.float32)
    return P

def cargar_corpus(tq, ta, max_viejos=180000, max_nuevos=220000):
    ejemplos = []
    with gzip.open(os.path.join(DIR_A, 'dialogos.json.gz'), 'rt', encoding='utf-8') as f:
        viejos = json.load(f)
    random.shuffle(viejos)
    n_v = 0
    for p in viejos:
        if n_v >= max_viejos: break
        answers = p['a'] if isinstance(p['a'], list) else [p['a']]
        a = answers[0]
        qi = tq.codificar(qtok(p['q']))[:MAXQ]
        ai = [BOS] + ta.codificar(atok(a))[:MAXA - 1]
        if not qi: continue
        ejemplos.append((qi, ai + [EOS]))
        n_v += 1

    with gzip.open(os.path.join(RAIZ, 'datasets', 'ia_a_nuevos.json.gz'), 'rt', encoding='utf-8') as f:
        nuevos = json.load(f)
    random.shuffle(nuevos)
    n_n = 0
    for p in nuevos:
        if n_n >= max_nuevos: break
        q = p['q']; a = p['a'][0] if isinstance(p['a'], list) else p['a']
        qi = tq.codificar(qtok(q))[:MAXQ]
        ai = [BOS] + ta.codificar(atok(a))[:MAXA - 1]
        if not qi: continue
        ejemplos.append((qi, ai + [EOS]))
        n_n += 1
    print(f'ejemplos: {len(ejemplos)} (viejos {n_v}, nuevos {n_n})', flush=True)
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

def main():
    pasos = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else 6e-5

    cfg = json.load(open(os.path.join(DIR_A, 'IA_A.json'), encoding='utf-8'))['cfg']
    P = dequantizar()
    model = IAA(cfg, P['eq.weight'].shape[0], P['ea.weight'].shape[0])
    model.load_state_dict({k: torch.from_numpy(v) for k, v in P.items()}, strict=True)
    print('params:', f"{sum(p.numel() for p in model.parameters()):,}", flush=True)

    ckpt_path = os.path.join(AQUI, 'ckpt_iaa_v112.pt')
    paso_inicial = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['sd'])
        paso_inicial = ck['paso']
        print(f'checkpoint reanudado en paso {paso_inicial}', flush=True)

    tq, ta = cargar_tokenizadores()
    data = cargar_corpus(tq, ta)
    random.shuffle(data)

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=0.01)
    crit = nn.CrossEntropyLoss(ignore_index=PAD)

    total = pasos  # agenda cosine sobre los pasos de esta sesion
    warmup = 60
    model.train()
    t0 = time.time(); running = 0.0; cnt = 0
    order = list(range(len(data))); ptr = 0
    for t in range(1, pasos + 1):
        gt = paso_inicial + t
        if ptr + bs > len(order):
            random.shuffle(order); ptr = 0
        batch = [data[i] for i in order[ptr:ptr + bs]]
        ptr += bs
        q_ids, in_ids, tg_ids = collate(batch)
        logits = model(q_ids, in_ids)
        loss = crit(logits.reshape(-1, logits.shape[-1]), tg_ids.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr0 * min(t / warmup, 1.0) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t / total, 1.0))))
        for g in opt.param_groups: g['lr'] = lr
        opt.step()
        running += float(loss.detach()); cnt += 1
        if t % 20 == 0:
            print(f'paso {gt} loss {running/cnt:.4f} lr {lr:.2e} {(time.time()-t0)/t:.2f}s/paso', flush=True)
            running = 0.0; cnt = 0
        if t % 150 == 0:
            torch.save({'sd': model.state_dict(), 'paso': gt}, ckpt_path)
            print('checkpoint en paso', gt, flush=True)

    if pasos < 100 or os.environ.get('IA_A_EXPORT', '0') != '1':
        return  # benchmark o trozo intermedio: no tocar archivos

    # exportar int8 con el mismo formato del runtime
    state = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    out = {}
    for k, v in state.items():
        if v.ndim == 2:
            s = np.abs(v).max(axis=1) / 127.0
            s[s == 0] = 1.0
            q = np.clip(np.round(v / s[:, None]), -127, 127).astype(np.int8)
            out[k + '|q'] = q
            out[k + '|s'] = s.astype(np.float32)
        else:
            out[k + '|fp16'] = v.astype(np.float16)
    tmp = os.path.join(DIR_A, 'tmp_IA_A_int8.npz')
    np.savez(tmp, **out)
    os.replace(tmp, os.path.join(DIR_A, 'IA_A_int8.npz'))
    meta = json.load(open(os.path.join(DIR_A, 'IA_A.json'), encoding='utf-8'))
    meta['cfg']['version'] = '11.2 kila'
    json.dump(meta, open(os.path.join(DIR_A, 'IA_A.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    print('exportado IA_A_int8.npz + version 11.2 kila', flush=True)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

if __name__ == '__main__':
    main()
