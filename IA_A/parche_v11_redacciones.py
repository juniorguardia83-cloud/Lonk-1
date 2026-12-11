# -*- coding: utf-8 -*-
# parche_v11_redacciones.py — IA_A 11 Kila
# 1) Corrige las 4 respuestas de apodos de continentes (razones equivocadas)
# 2) Anade redacciones naturales que faltaban: tipos de carros, tipos de
#    transporte, apodos de continentes (resumen), prensa por pais, regiones.
# 3) Todo deduplicado contra el corpus existente (normalizado sin acentos).
import json, re, gzip, unicodedata, collections, os

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA = os.path.join(AQUI, "dialogos.json")
RUTA_GZ = RUTA + ".gz"

def norm(s):
    s = s.lower().strip()
    s = ''.join(c for c in unicodedata.normalize('NFD', s) if unicodedata.category(c) != 'Mn')
    s = re.sub(r'[¿?¡!.,;:()"\']', '', s)
    return re.sub(r'\s+', ' ', s)

src = os.path.join(AQUI, "dialogos.json")
if not os.path.exists(src):
    print("descomprimiendo dialogos.json.gz ...")
    src_datos = gzip.open(RUTA_GZ, encoding="utf-8").read()
    dd = json.loads(src_datos)
else:
    dd = json.load(open(src, encoding="utf-8"))

claves_q = {norm(p["q"]) for p in dd}
pares_existentes = set()
for p in dd:
    for a in p["a"]:
        pares_existentes.add((norm(p["q"]), norm(a)))
print("corpus actual:", len(dd), "pares,", sum(len(p['a']) for p in dd), "ejemplos")

nuevos = []          # lista de (q, [variantes])

def add(q, variantes):
    qn = norm(q)
    if qn in claves_q:
        return False
    vs = [v for v in variantes if (qn, norm(v)) not in pares_existentes]
    if not vs:
        return False
    claves_q.add(qn)
    for v in vs:
        pares_existentes.add((qn, norm(v)))
    nuevos.append({"q": q, "a": vs})
    return True

# ---------- 1) corregir apodos con razones equivocadas ----------
CORRECCIONES = {
    "viejo continente": "porque para los europeos era el continente conocido desde la antiguedad y alli se asento gran parte de la civilizacion occidental.",
    "nuevo mundo": "porque para los europeos del siglo xv fue un continente desconocido hasta las expediciones de colon.",
    "continente blanco": "porque casi toda su superficie esta cubierta de hielo y nieve durante todo el ano.",
    "cuna de la humanidad": "porque alli aparecieron los primeros humanos y se hallan los restos humanos mas antiguos conocidos.",
}
corregidas = 0
for p in dd:
    m = re.search(r'le dicen (el|la) ([^ ]+ [^ ]+?) a ([a-zá-úñ]+)$', p["q"], re.I)
    if m and p["q"].lower().startswith("por qué le dicen"):
        apodo = norm(m.group(2))
        if apodo in CORRECCIONES:
            resto = []
            for a in p["a"]:
                partes = a.split(". ", 1)
                if len(partes) == 2:
                    resto.append(CORRECCIONES[apodo].capitalize() + " " + partes[1])
                else:
                    resto.append(CORRECCIONES[apodo].capitalize())
            p["a"] = resto
            corregidas += 1
print("apodos corregidos:", corregidas)

# ---------- 2) apodos que faltaban + resumen ----------
add("por qué le dicen el continente más grande a asia",
    ["porque es el más extenso y el más poblado: allí vive más de la mitad de las personas del planeta."])
add("por qué le dicen el continente isla a oceanía",
    ["porque es un conjunto de miles de islas alrededor de australia, su gran país-continente."])
add("por qué le dicen latinoamérica a américa latina",
    ["porque allí se hablan sobre todo español y portugués, lenguas que nacieron del latín."])
add("qué apodos tienen los continentes",
    ["europa es el viejo continente, américa el nuevo mundo, áfrica la cuna de la humanidad, asia el continente más grande, oceanía el continente isla y la antártida el continente blanco.",
     "los apodos más famosos son: viejo continente (europa), nuevo mundo (américa), cuna de la humanidad (áfrica), continente isla (oceanía) y continente blanco (antártida)."])
add("qué es el subcontinente indio",
    ["es la zona sur de asia donde están india, pakistán, bangladés, nepal, bután y sri lanka."])

# ---------- 3) tipos de carros ----------
LISTA_CARROS = ("hay de muchos tipos: el sedán para la familia, el hatchback compacto, el suv "
                "alto y espacioso, el crossover, la pickup para cargar, el coupé deportivo, "
                "el cabriolet descapotable, el monovolumen, el familiar, el todoterreno y el "
                "eléctrico. ¿cuál te llama la atención?")
add("qué tipos de carros hay", [LISTA_CARROS,
    "los más comunes son sedán, hatchback, suv, pickup, coupé, cabriolet, monovolumen, todoterreno y eléctrico. cada uno sirve para algo distinto."])
add("cuáles son los tipos de carros", [LISTA_CARROS])
add("qué tipos de autos hay", [LISTA_CARROS])
add("qué clases de carros existen", [LISTA_CARROS])

# ---------- 4) tipos de transporte ----------
LISTA_TRANS = ("hay muchos: a pie, bicicleta, patineta, patinete eléctrico, motocicleta, "
               "coche o carro, bus, tren, metro, taxi, avión, barco y hasta camello en el "
               "desierto. ¿cuál usas más seguido?")
add("qué tipos de transporte hay", [LISTA_TRANS,
    "los principales son: a pie, bici, moto, carro, bus, tren, metro, avión y barco."])
add("cuáles son los medios de transporte", [LISTA_TRANS])
add("qué medios de transporte conoces", [LISTA_TRANS])
add("qué clases de transporte existen", [LISTA_TRANS])

# ---------- 5) prensa: redacciones nuevas por pais ----------
paises_prensa = collections.OrderedDict()
for p in dd:
    m = re.match(r'qué periódicos hay en (.+)$', p["q"], re.I)
    if m and p["a"] and len(m.group(1)) < 40:
        paises_prensa[norm(m.group(1))] = (m.group(1), p["a"])
print("paises con prensa en corpus:", len(paises_prensa))
for _, (pais, respuestas) in paises_prensa.items():
    add("qué periódicos se leen en " + pais, respuestas[:2])
    add("qué diarios se leen en " + pais, respuestas[:2])

# ---------- 6) regiones: redacciones nuevas por pais ----------
paises_region = collections.OrderedDict()
for p in dd:
    m = re.match(r'qué regiones tiene (.+)$', p["q"], re.I)
    if m and p["a"] and len(m.group(1)) < 40:
        paises_region[norm(m.group(1))] = (m.group(1), p["a"])
print("paises con regiones en corpus:", len(paises_region))
for _, (pais, respuestas) in paises_region.items():
    add("cuáles son las regiones de " + pais, respuestas[:2])
    add("nombra regiones de " + pais, respuestas[:2])

# ---------- guardar ----------
dd.extend(nuevos)
json.dump(dd, open(RUTA, "w", encoding="utf-8"), ensure_ascii=False)
with gzip.open(RUTA_GZ, "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(dd, f, ensure_ascii=False)
print("añadidos:", len(nuevos), "pares nuevos")
print("corpus final:", len(dd), "pares,", sum(len(p['a']) for p in dd), "ejemplos")
# verificacion final de duplicados
c = collections.Counter(norm(p["q"]) for p in dd)
print("preguntas duplicadas normalizadas:", sum(1 for v in c.values() if v > 1))
par = collections.Counter((norm(p["q"]), norm(a)) for p in dd for a in p["a"])
print("pares q+a duplicados exactos:", sum(1 for v in par.values() if v > 1))
