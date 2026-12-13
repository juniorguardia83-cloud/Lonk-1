# -*- coding: utf-8 -*-
"""Genera el corpus v7 de conocimiento nuevo para IA_B 5.2 kion.
Objetivo: >= 1 millon de ejemplos unicos.
Base: tablas curadas del repo (espacio, historia, mitologia, religion, razas,
animales, clasificaciones, agencias, empresas, IA, elementos) + paises +
matematica masiva con numeros en palabras + parafrosis de pregunta."""
import json, random, os, re, sys, gzip, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_conocimiento_b as g5
from datos_b import (ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                     CLASIFICACIONES, AGENCIAS, EMPRESAS, IA, ELEMENTOS)

random.seed(5222)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAIZ, 'datasets', 'corpus_b_v7.json.gz')
META = os.path.join(RAIZ, 'datasets', 'corpus_b_v7_meta.json')

from gen_conocimiento_b import num2es, reg, romano

PREF = ['', 'dime ', 'sabes ', 'quiero saber ', 'explicame ', 'cuentame ',
        'hazme saber ', 'una duda: ', 'oye, ', 'necesito saber ']

def norm(t):
    return re.sub(r'\s+', ' ', t.strip().lower())

def para(q):
    p = random.choice(PREF) + q
    p = p.strip()
    if p and p[0].isalpha():
        p = p[0].upper() + p[1:]
    return p

def gen_mate_masiva(n_obj):
    out = []
    for _ in range(n_obj):
        tipo = random.random()
        if tipo < 0.30:
            a, b = random.randint(2, 999), random.randint(2, 999)
            r = a + b
            out.append(reg(f'cuanto es {num2es(a)} mas {num2es(b)}', f'{num2es(a)} mas {num2es(b)} es igual a {num2es(r)}'))
        elif tipo < 0.55:
            a = random.randint(20, 999); b = random.randint(1, a - 1)
            out.append(reg(f'cuanto es {num2es(a)} menos {num2es(b)}', f'{num2es(a)} menos {num2es(b)} es igual a {num2es(a - b)}'))
        elif tipo < 0.80:
            a, b = random.randint(2, 40), random.randint(2, 40)
            out.append(reg(f'cuanto es {num2es(a)} por {num2es(b)}', f'{num2es(a)} por {num2es(b)} es igual a {num2es(a * b)}'))
        elif tipo < 0.92:
            b = random.randint(2, 30); r = random.randint(2, 60); a = b * r
            out.append(reg(f'cuanto es {num2es(a)} dividido entre {num2es(b)}', f'{num2es(a)} dividido entre {num2es(b)} es igual a {num2es(r)}'))
        else:
            n = random.randint(1, 3999)
            out.append(reg(f'como se escribe {n} en numeros romanos', f'{n} en numeros romanos se escribe {romano(n)}'))
    return out

def main():
    t0 = time.time()
    pares = []
    vistos = set()

    def add(r):
        k = norm(r['q'])
        if k in vistos:
            return False
        vistos.add(k)
        pares.append({'q': r['q'], 'a': r['a'] if isinstance(r['a'], str) else r['a'][0]})
        return True

    print('curados x4...', flush=True)
    n0 = len(pares)
    for tabla in [ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                  CLASIFICACIONES, AGENCIAS, EMPRESAS, IA]:
        for r in g5.gen_curados(tabla):
            add(r)
    curados = len(pares) - n0
    for _ in range(3):
        for tabla in [ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                      CLASIFICACIONES, AGENCIAS, EMPRESAS, IA]:
            for r in g5.gen_curados(tabla):
                add(reg(para(r['q']), r['a']))
    print('  curados base:', curados, 'total:', len(pares), flush=True)

    print('paises...', flush=True)
    for r in g5.gen_paises():
        add(r)
    print('  total:', len(pares), flush=True)

    print('elementos, conversiones, comparaciones, numeros...', flush=True)
    for r in g5.gen_elementos():
        add(r)
    for r in g5.gen_conversiones():
        add(r)
    for r in g5.gen_comparaciones():
        add(r)
    for r in g5.gen_numeros():
        add(r)
    for r in g5.gen_traducciones_paises():
        add(r)
    print('  total:', len(pares), flush=True)

    print('matematica masiva...', flush=True)
    n0 = len(pares)
    while len(pares) - n0 < 520000:
        for r in gen_mate_masiva(20000):
            add(r)
    print('  mate nueva:', len(pares) - n0, 'total:', len(pares), flush=True)

    print('parafrosis de conocimiento...', flush=True)
    n0 = len(pares)
    base = list(pares[:120000])
    while len(pares) - n0 < 700000 and base:
        for r in random.sample(base, min(20000, len(base))):
            add(reg(para(r['q']), r['a']))
    print('  para nuevas:', len(pares) - n0, flush=True)

    random.shuffle(pares)
    print('total v7:', len(pares), f'({time.time()-t0:.0f}s)', flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with gzip.open(OUT, 'wt', encoding='utf-8') as f:
        json.dump(pares, f, ensure_ascii=False)
    json.dump({'total': len(pares)}, open(META, 'w'))
    print(f'guardado {OUT}: {os.path.getsize(OUT)/1e6:.1f} MB', flush=True)

if __name__ == '__main__':
    main()
