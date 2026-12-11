# -*- coding: utf-8 -*-
"""Genera el corpus de conocimiento general v5 para IA_B 5.1 kion.
Objetivo: >=400 mil ejemplos (paises, espacio, historia, mitologia, religion,
razas, animales, clasificaciones, agencias, empresas, IA, elementos, matematicas)."""
import json, gzip, random, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datos_b import (ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                     CLASIFICACIONES, AGENCIAS, EMPRESAS, IA, ELEMENTOS, SUPERLATIVOS)

random.seed(5111)
OUT = '/workspace/datasets/corpus_v5.json'
NUM2 = {}
UNI = ['cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve','diez','once','doce','trece',
       'catorce','quince','dieciseis','diecisiete','dieciocho','diecinueve','veinte','veintiuno','veintidos',
       'veintitres','veinticuatro','veinticinco','veintiseis','veintisiete','veintiocho','veintinueve']
DEC = ['','','veinti','treinta','cuarenta','cincuenta','sesenta','setenta','ochenta','noventa']
CEN = ['','ciento','doscientos','trescientos','cuatrocientos','quinientos','seiscientos','setenta','ochocientos','novecientos']
CEN[7] = 'setecientos'

def num2es(n):
    n = int(n)
    if n < 30: return UNI[n]
    if n < 100:
        d, u = divmod(n, 10)
        return DEC[d] + (UNI[u] if u else '')
    if n == 100: return 'cien'
    if n < 1000:
        c, r = divmod(n, 100)
        return CEN[c] + (' ' + num2es(r) if r else '')
    if n < 1000000:
        m, r = divmod(n, 1000)
        miles = 'mil' if m == 1 else num2es(m) + ' mil'
        return miles + (' ' + num2es(r) if r else '')
    if n < 1000000000:
        mi, r = divmod(n, 1000000)
        millones = 'un millon' if mi == 1 else num2es(mi) + ' millones'
        return millones + (' ' + num2es(r) if r else '')
    return str(n)

def reg(q, a):
    return {'q': q, 'a': a}

# ---------------- paises ----------------
def nombre_es(c):
    t = c.get('translations', {}).get('spa', {})
    return (t.get('common') or c['name']['common']).strip()

REGION_ES = {'Americas':'america','Europe':'europa','Asia':'asia','Africa':'africa','Oceania':'oceania','Antarctic':'la antartida'}
CAP_TE = {'Africa':'africa','Europe':'europa','Asia':'asia','Oceania':'oceania'}

def gen_paises():
    pares = []
    cs = json.load(open('/workspace/IA_A/datos/countries.json'))
    cs = [c for c in cs if c.get('status') == 'officially-assigned']
    for c in cs:
        n = nombre_es(c).lower()
        cap = [x.lower() for x in c.get('capital', [])]
        reg_ = REGION_ES.get(c.get('region'), '')
        sub = (c.get('subregion') or '').lower()
        cur = [v.get('name','').lower() for v in c.get('currencies', {}).values() if v.get('name')]
        cur_s = [c2 for c2 in c.get('currencies', {})]
        langs = [v.lower() for v in c.get('languages', {}).values()]
        area = int(c.get('area') or 0)
        fronteras = [nombre_es(x).lower() for x in cs if x['cca3'] in c.get('borders', [])]
        if not n: continue
        if cap:
            pares.append(reg(f'cual es la capital de {n}', f'la capital de {n} es {cap[0]}'))
            pares.append(reg(f'{cap[0]} es la capital de que pais', f'{cap[0]} es la capital de {n}'))
            pares.append(reg(f'donde esta la capital de {n}', f'la capital de {n} es {cap[0]}, que esta en {reg_}'))
        pares.append(reg(f'en que continente esta {n}', f'{n.capitalize()} esta en {reg_}'))
        pares.append(reg(f'que continente es {n}', f'{n.capitalize()} pertenece a {reg_}'))
        if sub:
            pares.append(reg(f'en que region de {reg_} esta {n}', f'{n.capitalize()} esta en {sub}, en {reg_}'))
        if cur:
            pares.append(reg(f'que moneda usa {n}', f'en {n} se usa el {cur[0]}'))
            pares.append(reg(f'cual es la moneda de {n}', f'la moneda de {n} es el {cur[0]}'))
        if langs:
            pares.append(reg(f'que idiomas se hablan en {n}', f'en {n} se habla {" y ".join(langs[:3])}'))
            pares.append(reg(f'que idioma se habla en {n}', f'en {n} se habla {langs[0]}'))
        if area:
            pares.append(reg(f'cuanto mide {n} en kilometros cuadrados',
                             f'{n.capitalize()} tiene un area de unos {num2es(area)} kilometros cuadrados'))
        pares.append(reg(f'{n} es un pais o una ciudad', f'{n.capitalize()} es un pais de {reg_}'))
        if fronteras:
            pares.append(reg(f'con que paises limita {n}',
                             f'{n.capitalize()} limita con {", ".join(fronteras[:5])}'))
            if len(fronteras) >= 2:
                pares.append(reg(f'limita {n} con {fronteras[0]}',
                                 f'si, {n.capitalize()} limita con {fronteras[0]}{" y mas paises" if len(fronteras)>1 else ""}'))
        if c.get('landlocked'):
            pares.append(reg(f'{n} tiene mar', f'no, {n} no tiene costa, es un pais sin salida al mar'))
    # comparaciones por area
    con_area = [(nombre_es(c).lower(), int(c['area'])) for c in cs if c.get('area')]
    con_area = [(n, a) for n, a in con_area if a > 0 and n]
    random.shuffle(con_area)
    N = 0
    L = len(con_area)
    for i in range(L):
        for j in range(i + 1, L):
            n1, a1 = con_area[i]; n2, a2 = con_area[j]
            grande, pequeno = (n1, n2) if a1 > a2 else (n2, n1)
            pares.append(reg(f'cual es mas grande, {n1} o {n2}',
                             f'{grande.capitalize()} es mas grande que {pequeno}'))
            pares.append(reg(f'es {n1} mas grande que {n2}',
                             f'si, {n1} es mas grande que {n2}' if a1 > a2 else f'no, {n2} es mas grande que {n1}'))
            N += 1
    return pares

# ---------------- curados ----------------
TEMPL_CAMPO = [
    ('que es {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('{f} de {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('cual es el {f} de {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('dime el {f} de {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('hablame de {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('que sabes de {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('por que es importante {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('explica que es {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('que significa {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('cuentame sobre {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('define {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
    ('sabes que es {s}', lambda s, f, v: f'{s.capitalize()} {v}'),
]
QUienes = {'dios de','cargo','aporte','hazaña','inventor','descubridor','fundador','fundacion','pionero','inventores','pioneros'}

def gen_curados(tabla, extra_ph=1):
    pares = []
    for s, f, v in tabla:
        for qf, fn in TEMPL_CAMPO:
            q = qf.format(s=s, f=f)
            pares.append(reg(q, fn(s, f, v)))
        if f in QUienes:
            for qf in ['quien fue {s}', 'quien es {s}', 'quien era {s}']:
                pares.append(reg(qf.format(s=s), f'{s.capitalize()} {v}'))
    return pares

# ---------------- matematicas ----------------
def gen_mate():
    pares = []
    for _ in range(50000):
        a, b = random.randint(2, 500), random.randint(2, 500)
        r = num2es(a+b)
        pares.append(reg(f'cuanto es {num2es(a)} mas {num2es(b)}', f'{num2es(a)} mas {num2es(b)} es igual a {r}'))
        pares.append(reg(f'suma {num2es(a)} y {num2es(b)}', f'sumar {num2es(a)} y {num2es(b)} da {r}'))
        pares.append(reg(f'cuanto da {num2es(a)} sumado con {num2es(b)}', f'sumando {num2es(a)} con {num2es(b)} el resultado es {r}'))
    for _ in range(50000):
        a = random.randint(30, 900); b = random.randint(2, a - 1)
        r = num2es(a-b)
        pares.append(reg(f'cuanto es {num2es(a)} menos {num2es(b)}', f'{num2es(a)} menos {num2es(b)} es igual a {r}'))
        pares.append(reg(f'resta {num2es(b)} de {num2es(a)}', f'restar {num2es(b)} de {num2es(a)} da {r}'))
    for _ in range(20000):
        a = random.randint(2, 50); b = random.randint(2, 50)
        r = num2es(a*b)
        pares.append(reg(f'cuanto es {num2es(a)} por {num2es(b)}', f'{num2es(a)} por {num2es(b)} es igual a {r}'))
        pares.append(reg(f'multiplica {num2es(a)} por {num2es(b)}', f'multiplicar {num2es(a)} por {num2es(b)} da {r}'))
    for _ in range(15000):
        b = random.randint(2, 30); c = random.randint(2, 40)
        a = b * c
        r = num2es(c)
        pares.append(reg(f'cuanto es {num2es(a)} dividido entre {num2es(b)}',
                         f'{num2es(a)} dividido entre {num2es(b)} es igual a {r}'))
        pares.append(reg(f'divide {num2es(a)} entre {num2es(b)}',
                         f'dividir {num2es(a)} entre {num2es(b)} da {r}'))
    for _ in range(25000):
        a, b = random.randint(1, 1000), random.randint(1, 1000)
        if a == b: continue
        pares.append(reg(f'que numero es mayor, {num2es(a)} o {num2es(b)}',
                         f'{num2es(max(a,b))} es mayor que {num2es(min(a,b))}'))
        pares.append(reg(f'que numero es menor, {num2es(a)} o {num2es(b)}',
                         f'{num2es(min(a,b))} es menor que {num2es(max(a,b))}'))
    return pares

# ---------------- conversiones ----------------
CONV = [('kilometro','metro',1000),('metro','centimetro',100),('centimetro','milimetro',10),
        ('kilogramo','gramo',1000),('gramo','miligramo',1000),('tonelada','kilogramo',1000),
        ('litro','mililitro',1000),('hora','minuto',60),('minuto','segundo',60),
        ('dia','hora',24),('semana','dia',7),('año','dia',365),('decada','año',10),
        ('siglo','año',100),('milenio','año',1000),('quilate','miligramo',200)]

def gen_conversiones():
    pares = []
    for de, a, f in CONV:
        for n in [1,2,3,4,5,6,7,8,9,10,12,15,20,25,30,40,50,60,75,80,90,100,120,150,200,250,300,400,500,750,1000,2000]:
            pares.append(reg(f'cuantos {a}s son {num2es(n)} {de}s' if n > 1 else f'cuantos {a}s son 1 {de}',
                             f'{num2es(n)} {de}{"s" if n>1 else ""} son {num2es(n*f)} {a}s'))
            pares.append(reg(f'convierte {num2es(n)} {de}s a {a}s',
                             f'{num2es(n)} {de}{"s" if n>1 else ""} equivalen a {num2es(n*f)} {a}s'))
    return pares

# ---------------- comparaciones varias ----------------
PLANETAS_TAM = [('jupiter',1),('saturno',2),('urano',3),('neptuno',4),('la tierra',5),('venus',6),('marte',7),('mercurio',8)]
def gen_comparaciones():
    pares = []
    for i in range(len(PLANETAS_TAM)):
        for j in range(i+1, len(PLANETAS_TAM)):
            n1, r1 = PLANETAS_TAM[i]; n2, r2 = PLANETAS_TAM[j]
            grande = n1 if r1 < r2 else n2
            pares.append(reg(f'cual es mas grande, {n1} o {n2}', f'{grande.capitalize()} es mas grande'))
            pares.append(reg(f'es {n1} mas grande que {n2}',
                             f'si, {n1} es mas grande que {n2}' if grande == n1 else f'no, {n2} es mas grande que {n1}'))
    for sub, val in SUPERLATIVOS:
        pares.append(reg(sub, val))
    # animales: comparaciones simples
    grandes = [('la ballena azul','el elefante'),('el elefante','el caballo'),('el caballo','el perro'),
               ('el perro','el gato'),('el tiburon','el salmon'),('el aguila','el colibri'),
               ('el cocodrilo','la iguana'),('el gorila','el mono'),('el avestruz','el pinguino'),
               ('el oso panda','el koala')]
    for g, p in grandes:
        pares.append(reg(f'cual es mas grande, {g} o {p}', f'{g.capitalize()} es mas grande que {p}'))
        pares.append(reg(f'es {g} mas grande que {p}', f'si, {g} es mas grande que {p}'))
        pares.append(reg(f'es {p} mas grande que {g}', f'no, {g} es mas grande que {p}'))
    return pares

# ---------------- elementos ----------------
def gen_elementos():
    pares = []
    for nom, sim, num in ELEMENTOS:
        pares.append(reg(f'cual es el simbolo del {nom}', f'el simbolo del {nom} es {sim}'))
        pares.append(reg(f'que elemento es {sim}', f'{sim} es el simbolo del {nom}'))
        pares.append(reg(f'cual es el numero atomico del {nom}', f'el {nom} tiene numero atomico {num}'))
        pares.append(reg(f'que elemento tiene numero atomico {num}', f'el elemento con numero atomico {num} es el {nom}'))
    return pares

def romano(n):
    vals = [(1000,'M'),(900,'CM'),(500,'D'),(400,'CD'),(100,'C'),(90,'XC'),(50,'L'),(40,'XL'),
            (10,'X'),(9,'IX'),(5,'V'),(4,'IV'),(1,'I')]
    out = ''
    for v, s in vals:
        while n >= v: out += s; n -= v
    return out

def gen_numeros():
    pares = []
    for _ in range(55000):
        n = random.randint(1, 99999)
        pares.append(reg(f'como se escribe {n} en palabras', f'{n} se escribe {num2es(n)}'))
    for _ in range(40000):
        n = random.randint(1, 9999)
        pares.append(reg(f'que numero es {num2es(n)}', f'{num2es(n).capitalize()} es el numero {n}'))
    for n in range(1, 501):
        pares.append(reg(f'como se escribe {n} en numeros romanos', f'{n} en numeros romanos es {romano(n)}'))
        pares.append(reg(f'que numero es {romano(n)} en romanos', f'{romano(n)} es el numero {n}'))
    for p in [5,10,15,20,25,50,75,80,90]:
        for n in range(2, 501):
            v = n * p // 100
            if n * p % 100: continue
            pares.append(reg(f'cuanto es el {p} por ciento de {n}', f'el {p} por ciento de {n} es {v}'))
    for mes, d in [('enero',31),('febrero',28),('marzo',31),('abril',30),('mayo',31),('junio',30),
                   ('julio',31),('agosto',31),('septiembre',30),('octubre',31),('noviembre',30),('diciembre',31)]:
        pares.append(reg(f'cuantos dias tiene {mes}', f'{mes.capitalize()} tiene {d} dias'))
    orden = ['lunes','martes','miercoles','jueves','viernes','sabado','domingo']
    for i, d in enumerate(orden):
        pares.append(reg(f'que dia sigue a {d}', f'despues de {d} viene {orden[(i+1)%7]}'))
        pares.append(reg(f'que dia viene antes de {d}', f'antes de {d} viene {orden[(i-1)%7]}'))
    return pares

def gen_traducciones_paises():
    pares = []
    cs = json.load(open('/workspace/IA_A/datos/countries.json'))
    cs = [c for c in cs if c.get('status') == 'officially-assigned']
    idi = {'spa':'espanol','por':'portugues','fra':'frances','deu':'aleman','ita':'italiano'}
    for c in cs:
        n = nombre_es(c).lower()
        if not n: continue
        tr = c.get('translations', {})
        for k, nom_i in idi.items():
            t = tr.get(k, {}).get('common')
            if t:
                pares.append(reg(f'como se dice {n} en {nom_i}', f'{n.capitalize()} en {nom_i} se dice {t}'))
                pares.append(reg(f'que es {t} en {nom_i}', f'{t} es como se dice {n} en {nom_i}'))
    # idioma -> paises
    por_idioma = {}
    for c in cs:
        n = nombre_es(c).lower()
        for l in c.get('languages', {}).values():
            por_idioma.setdefault(l.lower(), []).append(n)
    for l, paises in sorted(por_idioma.items()):
        if len(paises) < 2 or len(l) < 4: continue
        pares.append(reg(f'que paises hablan {l}', f'entre los paises que hablan {l} estan {", ".join(paises[:6])}'))
    return pares

def main():
    pares = []
    pares += gen_paises()
    print('paises:', len(pares))
    n0 = len(pares)
    for tabla in (ESPACIO, HISTORIA, MITOLOGIA, RELIGIONES, RAZAS, ANIMALES,
                  CLASIFICACIONES, AGENCIAS, EMPRESAS, IA):
        pares += gen_curados(tabla)
    print('curados:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_mate()
    print('mate:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_conversiones()
    print('conversiones:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_comparaciones()
    print('comparaciones:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_elementos()
    print('elementos:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_numeros()
    print('numeros:', len(pares) - n0)
    n0 = len(pares)
    pares += gen_traducciones_paises()
    print('traducciones:', len(pares) - n0)
    # dedup
    vistos = set(); out = []
    for r in pares:
        clave = re.sub(r'\s+', ' ', r['q'].strip().lower())
        if clave in vistos or not r['a']: continue
        vistos.add(clave)
        a = re.sub(r'\s+', ' ', r['a'].strip())
        out.append({'q': clave, 'a': a})
    os.makedirs('/workspace/datasets', exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    print('TOTAL corpus_v5:', len(out))

if __name__ == '__main__':
    main()
