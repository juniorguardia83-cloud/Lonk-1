# -*- coding: utf-8 -*-
"""Genera el corpus v7 de dialogos nuevos para IA_A 11.2 kila.
Objetivo: >= 1.2 millones de ejemplos unicos.
Estrategia: familias combinatorias de gen_dialogos_a (base ~350k) + expansion
con parafrosis de entrada (prefijos de muletilla, variantes de cortesia) y
familias nuevas de creatividad (invenciones, sueños, opiniones, hipotesis),
todas deduplicadas por pregunta normalizada."""
import json, random, gzip, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_dialogos_a as g

random.seed(7222)
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RAIZ, 'datasets', 'dialogos_a_v7.json.gz')
META = os.path.join(RAIZ, 'datasets', 'dialogos_a_v7_meta.json')

PREFIJOS = ['', 'oye ', 'dime ', 'mira ', 'por favor ', 'hola ', 'que tal, ',
            'perdona, ', 'una cosa: ', 'escucha ', 'eh, ', 'bueno ', 'listo, ',
            'oigan ', 'disculpa, ', 'a proposito, ', 'antes que nada, ',
            'queria decirte que ', 'solo para que sepas, ', 'te cuento que ']
SUFIJOS = ['', '', '', ' gracias', ' porfa', ' si puedes', ' de verdad',
           ' cuando puedas', ' pls', ' ok', ', dime', ', quieres?']

INVENCIONES_OBJ = ['una lampara que se enciende con aplausos', 'una mochila con paraguas plegable',
                   'un vaso que avisa cuando el agua esta tibia', 'unas zapatillas con bolsillo para llaves',
                   'un despertador que huele a cafe', 'un paraguas que cabe en el bolsillo',
                   'una ventana que se oscurece sola', 'un plato que mantiene la comida caliente']
SUEGNOS_TEMA = ['volaba sobre mi ciudad', 'encontraba una playa vacia', 'podia hablar con animales',
                'ganaba una carrera', 'encontraba un tesoro viejo', 'viajaba al espacio',
                'reunia a toda mi familia', 'abria una tienda de dulces']
OPINIONES_TEMA = ['la pizza con pina', 'los lunes', 'las peliculas largas', 'los desayunos dulces',
                  'los viajes en tren', 'la lluvia por la tarde', 'los libros de misterio',
                  'los perros contra los gatos', 'el cafe con leche', 'los videojuegos de carreras']
HIPOTESIS = ['si los gatos hablaran', 'si pudiera congelar el tiempo un dia',
             'si la escuela durara solo tres horas', 'si existiera la comida gratis para todos',
             'si pudiera respirar bajo el agua', 'si los autos volaran']

def reg(q, a):
    return {'q': q, 'a': [a] if isinstance(a, str) else list(a)}

def norm(t):
    return re.sub(r'\s+', ' ', t.strip().lower())

def parafraquear(q):
    p = random.choice(PREFIJOS) + q + random.choice(SUFIJOS)
    p = p.strip()
    if p:
        p = p[0].upper() + p[1:]
    return p

def gen_creativas():
    out = []
    nombres = g.NOMBRES
    for obj in INVENCIONES_OBJ:
        for n in random.sample(nombres, 40):
            out.append(reg(f'{n}, inventa algo util', [
                f'si yo fuera {n} inventaria {obj}. que inventarias tu?',
                f'me gusta imaginar: {obj}. a ti que se te ocurre?']))
    for t in SUEGNOS_TEMA:
        for n in random.sample(nombres, 40):
            out.append(reg(f'anoche soné con {n}', [
                f'que buen sueno: {t}. contame mas de esa noche, {n}.',
                f'los suenos de {n} siempre sorprenden. soñaste que {t}?']))
    for t in OPINIONES_TEMA:
        for op in ['me encantan', 'no me gustan', 'me dan risa', 'me parecen geniales', 'me aburren']:
            out.append(reg(f'{op} {t}', [
                f'buena opinion sobre {t}. a mi me gusta como piensas, cada quien tiene su gusto.',
                f'{t}: tema interesante. cuantame por que {op.replace("me ", "te ")} tanto.']))
    for h in HIPOTESIS:
        for n in random.sample(nombres, 40):
            out.append(reg(f'{h}, que pasaria?', [
                f'{h.capitalize()} seria otro mundo. yo creo que cambiaria todo un poco, {n}.',
                f'buena pregunta: {h}. imagino cosas nuevas, como mas juegos y mas risas.']))
    return out

def main():
    t0 = time.time()
    print('generando familias base...', flush=True)
    fams = g.gen_todos()
    base = []
    vistos = set()
    for f in fams:
        for r in f:
            k = norm(r['q'])
            if k in vistos:
                continue
            vistos.add(k)
            base.append({'q': r['q'], 'a': list(dict.fromkeys(r['a']))})
    print('base unica:', len(base), flush=True)

    print('familias creativas...', flush=True)
    extra = []
    for r in gen_creativas():
        k = norm(r['q'])
        if k in vistos:
            continue
        vistos.add(k)
        extra.append(r)
    print('creativas unicas:', len(extra), flush=True)

    todo = base + extra
    print('parafrosis...', flush=True)
    n_para = int(os.environ.get('V7_PARA', '2'))
    para = []
    for r in todo:
        for _ in range(n_para):
            q2 = parafraquear(r['q'])
            k2 = norm(q2)
            if k2 == norm(r['q']) or k2 in vistos:
                continue
            vistos.add(k2)
            para.append({'q': q2, 'a': r['a']})
    todo = todo + para
    print('total v7:', len(todo), f'({time.time()-t0:.0f}s)', flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with gzip.open(OUT, 'wt', encoding='utf-8') as f:
        json.dump(todo, f, ensure_ascii=False)
    json.dump({'total': len(todo), 'base': len(base), 'creativas': len(extra),
               'parafrosis': len(para)}, open(META, 'w'))
    mb = os.path.getsize(OUT) / 1e6
    print(f'guardado {OUT}: {len(todo)} ejemplos, {mb:.1f} MB', flush=True)

if __name__ == '__main__':
    main()
