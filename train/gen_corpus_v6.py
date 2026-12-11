# -*- coding: utf-8 -*-
"""Corpus v6 balanceado para IA_B 5.1 kion.
Leccion del v5: 410k pares unicos vistos 1 vez no se memorizan con 30M params.
v6: conocimiento curado repetido, paises esenciales y matematica de numeros
pequenos, para que cada hecho se vea varias veces por epoca."""
import json, random, re, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_conocimiento_b as g5
from gen_conocimiento_b import num2es, reg, romano
from datos_b import (ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                     CLASIFICACIONES, AGENCIAS, EMPRESAS, IA)

random.seed(5112)
OUT = '/workspace/datasets/corpus_v6.json'

pares = []

# conocimiento curado x3
cur = []
for tabla in [ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
              CLASIFICACIONES, AGENCIAS, EMPRESAS, IA]:
    cur += g5.gen_curados(tabla)
pares += cur * 3

# paises: quitar comparaciones de area masivas, quedarse con lo esencial x3
pais = []
for p in g5.gen_paises():
    q = p['q'].lower()
    a = p['a'].lower()
    if 'mas grande que' in a or 'menor que' in a or 'menos de' in a:
        continue
    if q.startswith('cual es el area') or q.startswith('cuantos veces'):
        continue
    pais.append(p)
pares += pais * 3

pares += g5.gen_elementos() * 3
pares += g5.gen_conversiones()
pares += g5.gen_comparaciones() * 2

# matematica util: numeros pequenos, tablas de multiplicar
mate = []
for _ in range(6000):
    a, b = random.randint(2, 120), random.randint(2, 120)
    r = num2es(a + b)
    mate.append(reg(f'cuanto es {num2es(a)} mas {num2es(b)}', f'{num2es(a)} mas {num2es(b)} es igual a {r}'))
    mate.append(reg(f'suma {num2es(a)} y {num2es(b)}', f'sumar {num2es(a)} y {num2es(b)} da {r}'))
for _ in range(4000):
    a = random.randint(10, 200); b = random.randint(2, a - 1)
    r = num2es(a - b)
    mate.append(reg(f'cuanto es {num2es(a)} menos {num2es(b)}', f'{num2es(a)} menos {num2es(b)} es igual a {r}'))
    mate.append(reg(f'resta {num2es(b)} de {num2es(a)}', f'restar {num2es(b)} de {num2es(a)} da {r}'))
for a in range(2, 16):
    for b in range(2, 16):
        r = num2es(a * b)
        for _ in range(6):
            mate.append(reg(f'cuanto es {num2es(a)} por {num2es(b)}', f'{num2es(a)} por {num2es(b)} es igual a {r}'))
            mate.append(reg(f'multiplica {num2es(a)} por {num2es(b)}', f'multiplicar {num2es(a)} por {num2es(b)} da {r}'))
for _ in range(4000):
    b = random.randint(2, 15); c = random.randint(2, 30)
    a = b * c
    mate.append(reg(f'cuanto es {num2es(a)} dividido entre {num2es(b)}',
                    f'{num2es(a)} dividido entre {num2es(b)} es igual a {num2es(c)}'))
for _ in range(4000):
    a, b = random.randint(1, 500), random.randint(1, 500)
    if a == b: continue
    mate.append(reg(f'que numero es mayor, {num2es(a)} o {num2es(b)}',
                    f'{num2es(max(a, b))} es mayor que {num2es(min(a, b))}'))
pares += mate

# numeros en palabras y romanos
for _ in range(6000):
    n = random.randint(1, 9999)
    pares.append(reg(f'como se escribe {n} en palabras', f'{n} se escribe {num2es(n)}'))
for _ in range(4000):
    n = random.randint(1, 9999)
    pares.append(reg(f'que numero es {num2es(n)}', f'{num2es(n).capitalize()} es el numero {n}'))
for n in range(1, 501):
    pares.append(reg(f'como se escribe {n} en numeros romanos', f'{n} en numeros romanos es {romano(n)}'))
    pares.append(reg(f'que numero es {romano(n)} en romanos', f'{romano(n)} es el numero {n}'))
for p in [5, 10, 15, 20, 25, 50, 75, 80, 90]:
    for n in range(2, 201):
        if n * p % 100: continue
        pares.append(reg(f'cuanto es el {p} por ciento de {n}', f'el {p} por ciento de {n} es {n * p // 100}'))
for mes, d in [('enero',31),('febrero',28),('marzo',31),('abril',30),('mayo',31),('junio',30),
               ('julio',31),('agosto',31),('septiembre',30),('octubre',31),('noviembre',30),('diciembre',31)]:
    pares.append(reg(f'cuantos dias tiene {mes}', f'{mes.capitalize()} tiene {d} dias'))
orden = ['lunes','martes','miercoles','jueves','viernes','sabado','domingo']
for i, d in enumerate(orden):
    pares.append(reg(f'que dia sigue a {d}', f'despues de {d} viene {orden[(i+1)%7]}'))
    pares.append(reg(f'que dia viene antes de {d}', f'antes de {d} viene {orden[(i-1)%7]}'))

# traducciones de paises: muestra
trad = g5.gen_traducciones_paises()
pares += random.sample(trad, min(8000, len(trad)))

# identidad del equipo x20
v5 = json.load(open('/workspace/datasets/corpus_v5.json'))
ident = [p for p in v5 if 'lonk' in p['q'] + p['a'] or 'kion' in p['q'] + p['a'] or 'kila' in p['q'] + p['a']]
pares += ident * 20

# dedup y mezcla
vistos = set(); out = []
for r in pares:
    clave = re.sub(r'\s+', ' ', r['q'].strip().lower())
    if clave in vistos or not r['a']: continue
    vistos.add(clave)
    a = re.sub(r'\s+', ' ', r['a'].strip())
    out.append({'q': clave, 'a': a})
random.shuffle(out)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
print(f'TOTAL corpus_v6: {len(out)} pares (v5 tenia 410961)')
print(f'curados: {len(cur)} | paises: {len(pais)} | mate: {len(mate)} | identidad: {len(ident)}')
