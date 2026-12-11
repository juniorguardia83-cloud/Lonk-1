"""Reentrenamiento de IA_A 11 kila -> 11.1 kila en PyTorch.
Fine-tuning con corpus viejo (refuerzo) + dialogos nuevos. Mantiene 60.2M params."""
import os, sys, json, gzip, math, time, random
sys.path.insert(0, '/workspace/IA_A'); sys.path.insert(0, '/workspace/train')
import numpy as np
import torch
import torch.nn as nn
from iaa_model import IAA

DIR_A = '/workspace/IA_A'
random.seed(99); torch.manual_seed(99)
torch.set_num_threads(5)

MAXQ, MAXA = 32, 64
PAD, BOS, EOS, UNK = 0, 1, 2, 3

# ---------- datos ----------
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

def cargar_corpus(max_nuevos=320000, max_viejos=400000):
    tq, ta = cargar_tokenizadores()
    ejemplos = []

    with gzip.open(os.path.join(DIR_A, 'dialogos.json.gz'), 'rt', encoding='utf-8') as f:
        viejos = json.load(f)
    random.shuffle(viejos)
    n_v = 0
    for p in viejos:
        if n_v >= max_viejos: break
        q = p['q']; answers = p['a'] if isinstance(p['a'], list) else [p['a']]
        a = answers[0]
        qi = tq.codificar(qtok(q))[:MAXQ]
        ai = [BOS] + ta.codificar(atok(a))[:MAXA - 1]
        if not qi: continue
        ejemplos.append((qi, ai + [EOS]))
        n_v += 1

    with gzip.open('/workspace/datasets/ia_a_nuevos.json.gz', 'rt', encoding='utf-8') as f:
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
    steps_total = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    lr0 = float(sys.argv[3]) if len(sys.argv) > 3 else 8e-5

    cfg = json.load(open(os.path.join(DIR_A, 'IA_A.json')))['cfg']
    P = np.load(os.path.join(DIR_A, 'IA_A.npz'))
    model = IAA(cfg, P['eq.weight'].shape[0], P['ea.weight'].shape[0])
    sd = {k: torch.from_numpy(P[k]).float() for k in P.files}
    model.load_state_dict(sd, strict=True)
    print('params:', f"{sum(p.numel() for p in model.parameters()):,}", flush=True)

    data = cargar_corpus()
    random.shuffle(data)

    opt = torch.optim.AdamW(model.parameters(), lr=lr0, weight_decay=0.01)
    warmup = 400
    crit = nn.CrossEntropyLoss(ignore_index=PAD)

    model.train()
    t0 = time.time()
    running = 0.0
    paso_guardado = 0
    ckpt_path = '/workspace/train/ckpt_iaa.pt'
    order = list(range(len(data)))
    ptr = 0
    for step in range(1, steps_total + 1):
        if ptr + bs > len(order):
            random.shuffle(order); ptr = 0
        batch = [data[i] for i in order[ptr:ptr + bs]]
        ptr += bs
        q_ids, in_ids, tg_ids = collate(batch)
        logits = model(q_ids, in_ids)  # (Ta, B, V)
        loss = crit(logits.reshape(-1, logits.shape[-1]), tg_ids.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = lr0 * min(step / warmup, 1.0) * (0.5 * (1 + math.cos(math.pi * min(step / steps_total, 1.0))) * 0.9 + 0.1)
        for g in opt.param_groups: g['lr'] = lr
        opt.step()
        running += float(loss)
        if step % 50 == 0:
            dt = time.time() - t0
            print(f'paso {step}/{steps_total} loss {running/200:.4f} lr {lr:.2e} {dt/step:.2f}s/paso eta {(steps_total-step)*dt/step/60:.0f}min', flush=True)
            running = 0.0
        if step % 3000 == 0 or (step == steps_total and steps_total >= 500):
            torch.save({'sd': model.state_dict(), 'step': step}, ckpt_path)
            paso_guardado = step
            print('checkpoint guardado en paso', step, flush=True)

    if steps_total < 500:
        return
    # exportar float32 con nombres originales
    state = model.state_dict()
    out = {k: v.detach().numpy().astype(np.float32) for k, v in state.items()}
    np.savez(os.path.join(DIR_A, 'IA_A.npz'), **out)
    print('exportado IA_A.npz float32', flush=True)

if __name__ == '__main__':
    main()
