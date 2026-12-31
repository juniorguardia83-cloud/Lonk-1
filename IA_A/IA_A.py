# IA_A 11.2 Kila: transformer moderno (estilo LLaMA/Gemma) con tokenizador BPE propio.
# Arquitectura: RMSNorm pre-norm, RoPE (posiciones rotatorias), SwiGLU y GQA
# (atencion agrupada), ~96 millones de parametros. Solo necesita numpy para
# responder; se entrena con train/train_iaa_112.py y se cuantiza a int8.
# Novedades 11.2 Kila: pesos cuantizados a int8, deliberacion
# (piensa en candidatos antes de responder), identidad nueva y más de 1.6 millones
# de ejemplos, tokenizador BPE ampliado, modo RAM bajo (IA_A_RAM=bajo) y
# memoria personal de la conversacion, continuidad de dialogo (pools de
# chistes/datos/adivinanzas/temas) y sugerencias de temas para conversar horas.
import os, sys, re, json, math, random
from collections import deque, Counter
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
MAXQ, MAXA = 32, 90
MAXGEN = 64          # tope de tokens al generar (respuestas mas cortas = mas rapidas)
VERSION = "11.2 kila"
RAM_BAJO = os.environ.get("IA_A_RAM", "").lower() in ("bajo", "low", "1", "si", "yes")

# ---- atajos de chat y errores comunes ----
ATAJOS = {"k": "que", "q": "que", "qes": "que es", "ke": "que", "kiero": "quiero", "qiero": "quiero",
          "xq": "porque", "pq": "porque", "xke": "porque", "porfa": "favor", "xfa": "favor", "porfis": "favor",
          "komo": "como", "komos": "como", "kien": "quien", "kieno": "quien", "kieres": "quieres",
          "ola": "hola", "ola2": "hola", "holaa": "hola", "holaaa": "hola", "wenas": "buenas",
          "tb": "tambien", "tmb": "tambien", "tbn": "tambien", "dnd": "donde", "dndes": "donde",
          "bn": "bien", "aki": "aqui", "toy": "estoy", "tas": "estas", "tq": "te quiero",
          "cel": "celular", "celu": "celular", "compu": "computadora", "pc": "computadora",
          "csd": "cuanto es", "cts": "cuanto es", "cs": "cuanto es", "kts": "cuantos",
          "xplicame": "explicame", "explika": "explica", "dimee": "dime", "dimelo": "dime",
          "grax": "gracias", "gracias2": "gracias", "chau": "chao", "chaoo": "chao",
          "peis": "pais", "paices": "paises", "paise": "pais", "hstoria": "historia",
          "kual": "cual", "kales": "cuales", "kando": "cuando", "kanto": "cuanto", "kwando": "cuando",
          "aser": "hacer", "azer": "hacer", "sabes2": "sabes",
          "dnde": "donde", "adonde": "donde", "keda": "queda", "quede": "queda", "kedan": "quedan",
          "cuanta": "cuanto", "cuantia": "cuanto", "sienpre": "siempre", "simpre": "siempre",
          "qhe": "que hacer", "qhx": "que hacer", "jaja": "ja", "jeje": "ja", "jajaja": "ja",
          "mm": "m", "uhm": "m", "mmm": "m", "loquito": "loco",
          "qonda": "que onda", "qhaces": "que haces", "qtl": "que tal", "bno": "bueno",
          "nde": "donde", "keria": "queria", "keremos": "queremos", "savess": "sabes",
          "savex": "sabes", "vdd": "verdad", "xd": "ja", "xdxd": "ja", "np": "no pasa nada",
          "tqm": "te quiero mucho", "tmbn": "tambien", "asii": "asi", "asim": "asi",
          "xa": "para", "x": "por", "weno": "bueno", "wenoo": "bueno", "holi": "hola",
          "holis": "hola", "chaito": "chao", "chauu": "chao", "graxx": "gracias", "perdonn": "perdon"}

def sin_acentos(t):
    for a, b in zip("áéíóúü", "aeiouu"): t = t.replace(a, b)
    return t

def qtok(t): return re.findall(r"[a-z0-9ñ_']+", sin_acentos(t.lower()))
def atok(t): return re.findall(r"\w+(?:'\w+)?|[^\w\s]", t)

# clave fonetica simple: junta palabras que suenan igual en espanol
def fono(w):
    w = sin_acentos(w.lower())
    w = w.replace("h", "").replace("b", "v").replace("z", "s").replace("ll", "y")
    w = w.replace("k", "q").replace("qu", "q")
    w = re.sub(r"c(?=[ei])", "s", w)
    w = re.sub(r"g(?=[ei])", "j", w)
    w = re.sub(r"[cqx]", "q", w)
    return w

class BPE:
    """tokenizador por subpalabras"""
    def __init__(self, merges, vocab):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.vocab = vocab
        self.id = {t: i for i, t in enumerate(vocab)}
        self.cache = {}

    def partir(self, w):
        r = self.cache.get(w)
        if r is None:
            s = ["▁" + w[0]] + list(w[1:])
            while len(s) > 1:
                k, i = min((self.rank.get((s[i], s[i + 1]), 10**9), i) for i in range(len(s) - 1))
                if k == 10**9: break
                s[i:i + 2] = [s[i] + s[i + 1]]
            r = self.cache[w] = s
        return r

    def codificar(self, palabras):
        return [self.id.get(t, 3) for w in palabras for t in self.partir(w)]  # 0 pad, 1 inicio, 2 fin, 3 desconocido

    def texto(self, ids):
        return "".join(self.vocab[i] for i in ids if i > 3).replace("▁", " ").strip()

CAP_FIJO = {"ia": "IA", "ia_a": "IA_A", "python": "Python", "termux": "Termux", "numpy": "NumPy",
            "github": "GitHub", "android": "Android", "wifi": "WiFi", "html": "HTML", "css": "CSS",
            "sql": "SQL", "pc": "PC", "ia_a_10_kila": "IA_A 10 Kila", "ia_a_11_kila": "IA_A 11 kila", "ia_a_11_1_kila": "IA_A 11.1 kila", "ia_a_11_2_kila": "IA_A 11.2 kila", "kila": "Kila",
            "europa": "Europa", "asia": "Asia", "áfrica": "África", "africa": "África",
            "américa": "América", "america": "América", "oceania": "Oceanía", "oceanía": "Oceanía",
            "mesoamérica": "Mesoamérica", "mesoamerica": "Mesoamérica", "moto": "Motorola",
            "período": "período", "periodo": "periodo", "super": "super", "plan": "plan",
            "corona": "corona", "nacional": "nacional", "latina": "latina", "maya": "maya"}

_c = {}

class Wq8:
    """Matriz int8 en RAM; se dequantiza solo al usarse (modo RAM bajo)."""
    _lruc = []
    _max = 2

    def __init__(self, q, s):
        self._q = q
        self._s = s

    @property
    def shape(self):
        return self._q.shape

    @property
    def ndim(self):
        return self._q.ndim

    @property
    def size(self):
        return self._q.size

    @property
    def dtype(self):
        return np.float32

    @property
    def T(self):
        return np.asarray(self).T

    def __array__(self, dtype=None):
        for i, (w, arr) in enumerate(Wq8._lruc):
            if w is self:
                Wq8._lruc.pop(i)
                Wq8._lruc.append((self, arr))
                return arr if dtype is None else arr.astype(dtype)
        arr = self._q.astype(np.float32)
        arr *= (float(self._s) if self._s.ndim == 0 else self._s[:, None])
        Wq8._lruc.append((self, arr))
        if len(Wq8._lruc) > Wq8._max:
            Wq8._lruc.pop(0)
        return arr if dtype is None else arr.astype(dtype)

    def __getitem__(self, i):
        return np.asarray(self)[i]

def _dequantizar_npz(ruta):
    """Lee un npz int8/fp16 y devuelve pesos float32, liberando cada bloque al ir."""
    P = {}
    z = np.load(ruta)
    for k in z.files:
        if k.endswith("|q"):
            n = k[:-2]
            s = z[n + "|s"]
            arr = z[k].astype(np.float32)
            arr *= (float(s) if s.ndim == 0 else s[:, None])
            P[n] = arr
        elif k.endswith("|fp16"):
            P[k[:-5]] = z[k].astype(np.float32)
    z.close()
    return P

def cargar():
    if not _c:
        # pesos: prefiere la versión cuantizada a int8 (IA_A_int8.npz) si existe
        ruta_i8 = os.path.join(DIR, "IA_A_int8.npz")
        if os.path.exists(ruta_i8):
            if RAM_BAJO:
                zi = np.load(ruta_i8)
                P = {}
                for k in zi.files:
                    if k.endswith("|q"):
                        P[k[:-2]] = Wq8(zi[k], zi[k[:-2] + "|s"])
                    elif k.endswith("|fp16"):
                        P[k[:-5]] = zi[k].astype(np.float32)
                zi.close()
                _c["P"] = P
            else:
                _c["P"] = _dequantizar_npz(ruta_i8)
        else:
            _c["P"] = {k: v.astype(np.float32) for k, v in np.load(os.path.join(DIR, "IA_A.npz")).items()}
        m = json.load(open(os.path.join(DIR, "IA_A.json"), encoding="utf-8"))
        _c["cfg"] = m["cfg"]
        _c["tq"] = BPE(*m["q"]); _c["ta"] = BPE(*m["a"])
        _c["palabras"] = set(m["palabras"])
        _c["gate"] = m.get("gate", 0.35)
        caps = dict(CAP_FIJO)
        caps.update(m.get("mayus", {}))
        _c["cap"] = caps
        # indice de correccion: clave fonetica -> palabras reales
        fon = {}
        for w in _c["palabras"]:
            fon.setdefault(fono(w), []).append(w)
        _c["fon"] = fon
        # indice de respuestas exactas (recuperacion sobre lo aprendido)
        dic = {}
        ART = {"el", "la", "los", "las", "un", "una", "unos", "unas", "del", "al"}
        ruta_d = os.path.join(DIR, "dialogos.json")
        ruta_gz = os.path.join(DIR, "dialogos.json.gz")
        if not os.path.exists(ruta_d) and os.path.exists(ruta_gz):
            import gzip
            ruta_d = ruta_gz
        if os.path.exists(ruta_d):
            try:
                if ruta_d.endswith(".gz"):
                    with gzip.open(ruta_d, "rt", encoding="utf-8") as _abrir_d:
                        _datos_d = json.load(_abrir_d)
                else:
                    with open(ruta_d, encoding="utf-8") as _abrir_d:
                        _datos_d = json.load(_abrir_d)
                for p in _datos_d:
                    try:
                        clave = " ".join(qtok(p["q"]))
                        if clave and clave not in dic:
                            dic[clave] = p["a"] if isinstance(p["a"], list) else [p["a"]]
                        sin = " ".join(w for w in clave.split() if w not in ART)
                        if sin and sin != clave and sin not in dic:
                            dic[sin] = dic[clave]
                    except Exception:
                        continue
            except Exception:
                pass
        ruta_x = os.path.join(DIR, "extra_v7.json.gz")
        for nombre_extra in ("extra_v7.json.gz", "extra_v8.json.gz", "extra_v9.json.gz"):
            ruta_x = os.path.join(DIR, nombre_extra)
            if not os.path.exists(ruta_x):
                continue
            try:
                import gzip
                with gzip.open(ruta_x, "rt", encoding="utf-8") as _fx:
                    _datos_x = json.load(_fx)
                for p in _datos_x:
                    try:
                        clave = p["q"]
                        if clave and clave not in dic:
                            dic[clave] = p["a"] if isinstance(p["a"], list) else [p["a"]]
                    except Exception:
                        continue
            except Exception:
                pass
        _c["dict"] = dic
        # pools de continuidad (chistes, datos, adivinanzas, temas sugeridos)
        pools = {"chistes": [], "datos": [], "adivinanzas": [], "temas": []}
        ruta_p = os.path.join(DIR, "pools.json")
        if os.path.exists(ruta_p):
            try: pools.update(json.load(open(ruta_p, encoding="utf-8")))
            except Exception: pass
        _c["pools"] = pools
    return _c

# ======================= red neuronal (numpy, igual que en entrenar.py) =======================
def _rms(P, n, x):
    v = (x * x).mean(-1, keepdims=True)
    return x / np.sqrt(v + 1e-5) * P[n + ".weight"]

def _lin(P, n, x): return x @ P[n + ".weight"].T + P[n + ".bias"]

def _rope_tab(T, dh):
    f = 1.0 / (10000.0 ** (np.arange(0, dh, 2, np.float32) / dh))
    a = np.arange(T, dtype=np.float32)[:, None] * f[None, :]
    return np.cos(a), np.sin(a)

def _rope(x, cos, sin):
    d2 = cos.shape[-1]
    x1, x2 = x[..., :d2], x[..., d2:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

def _att(P, n, x, mem, cf, cos, sin, causal=False, rope=True):
    H, KV, dh = cf["h"], cf["kv_h"], cf["d"] // cf["h"]
    q = _lin(P, n + ".q", x).reshape(x.shape[0], H, dh).transpose(1, 0, 2)
    k, v = np.split(_lin(P, n + ".kv", mem), 2, -1)
    S = k.shape[0]
    k = k.reshape(S, KV, dh).transpose(1, 0, 2)
    v = v.reshape(S, KV, dh).transpose(1, 0, 2)
    if rope:
        q = _rope(q, cos, sin)
        k = _rope(k, cos[:S] if cos.shape[0] >= S else cos, sin[:S] if sin.shape[0] >= S else sin)
    g = H // KV
    k = np.repeat(k, g, axis=0); v = np.repeat(v, g, axis=0)
    z = q @ k.transpose(0, 2, 1) / math.sqrt(dh)
    if causal: z = z + np.triu(np.full((q.shape[1], S), -1e9, np.float32), 1)
    z = np.exp(z - z.max(-1, keepdims=True)); z /= z.sum(-1, keepdims=True)
    y = (z @ v).transpose(1, 0, 2).reshape(q.shape[1], H * dh)
    return _lin(P, n + ".o", y)

def _ff(P, n, x):
    a = _lin(P, n + ".gate", x); u = _lin(P, n + ".up", x)
    s = u * (a / (1 + np.exp(-a)))            # silu(a) * up
    return _lin(P, n + ".down", s)

def codificar(ids):
    c = cargar(); P, cf = c["P"], c["cfg"]
    x = P["eq.weight"][ids]
    cos, sin = _rope_tab(len(ids), cf["d"] // cf["h"])
    for i in range(cf["capas"]):
        n = f"enc.{i}"
        y = _rms(P, n + ".n1", x)
        x = x + _att(P, n + ".sa", y, y, cf, cos, sin)
        x = x + _ff(P, n + ".ff", _rms(P, n + ".n2", x))
    return _rms(P, "nq", x)

def decodificar(mem, ids):
    c = cargar(); P, cf = c["P"], c["cfg"]
    x = P["ea.weight"][ids]
    cos, sin = _rope_tab(len(ids), cf["d"] // cf["h"])
    for i in range(cf["capas"]):
        n = f"dec.{i}"
        y = _rms(P, n + ".n1", x)
        x = x + _att(P, n + ".sa", y, y, cf, cos, sin, causal=True)
        x = x + _att(P, n + ".ca", _rms(P, n + ".n2", x), mem, cf, cos, sin, rope=False)
        x = x + _ff(P, n + ".ff", _rms(P, n + ".n3", x))
    return _rms(P, "na", x)[-1] @ P["ea.weight"].T

# ======================= correccion de ortografia =======================
def lev(a, b):
    p = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        n = [i]
        for j, cb in enumerate(b, 1): n.append(min(p[j] + 1, n[-1] + 1, p[j - 1] + (ca != cb)))
        p = n
    return p[-1]

def corregir(words):
    c = cargar(); voc = c["palabras"]; fon = c["fon"]
    out = []
    for w in words:
        w = ATAJOS.get(w, w)
        if w not in voc:
            if len(w) >= 4 and not w.isdigit():
                w2 = _candidato(w, voc, fon)
                if w2: w = w2
        out.append(w)
    return out

def _candidato(w, voc, fon):
    fw = fono(w)
    cands = list(fon.get(fw, []))
    if len(cands) < 4 and len(fw) >= 5:
        for ch in "aeiou":
            for k in range(len(fw)):
                nb = fw[:k] + ch + fw[k + 1:]
                if nb in fon: cands += fon[nb]
    cands = [x for x in cands if x != w and abs(len(x) - len(w)) <= 2]
    if cands:
        return min(cands, key=lambda x: (lev(fw, fono(x)), abs(len(x) - len(w)), x))
    if len(w) >= 5:
        mejor, dmin = None, 3
        for x in voc:
            if x[0] != w[0] or abs(len(x) - len(w)) > 1: continue
            d = lev(w, x)
            if d < dmin: mejor, dmin = x, d
        if mejor: return mejor
    return None

# ======================= herramientas exactas (no son la red) =======================
def calcular(texto):
    t = sin_acentos(texto.lower())
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:%|por ciento|porciento)\s*(?:de|del?)\s*(\d+(?:[.,]\d+)?)", t)
    if m:
        a = float(m.group(1).replace(",", ".")); b = float(m.group(2).replace(",", "."))
        r = round(a / 100 * b, 4)
        return f"El {a:g} por ciento de {b:g} es {int(r) if r == int(r) else r}."
    m = re.search(r"raiz cuadrada de (\d+(?:[.,]\d+)?)", t)
    if m and re.search(r"cuant|calcul|result|raiz", t):
        a = float(m.group(1).replace(",", ".")); r = round(math.sqrt(a), 4)
        return f"La raíz cuadrada de {a:g} es {int(r) if r == int(r) else r}."
    t = t.replace("elevado a", "^").replace(" al cubo", "^3").replace(" al cuadrado", "^2")
    for a, b in (("multiplicado por", "*"), ("dividido entre", "/"), ("dividido por", "/"), (" dividido ", " / "),
                 (" mas ", " + "), (" menos ", " - "), (" por ", " * "), (" x ", " * "), (" entre ", " / ")):
        t = t.replace(a, b)
    m = re.search(r"(?<![\w.])(\d+(?:\.\d+)?(?:\s*[-+*/^]\s*\d+(?:\.\d+)?)+)(?![\w])", t)
    if not m or not (re.search(r"cuant|calcul|suma|resta|result|multipli|divid|elevad|cubo|cuadrado", t) or re.fullmatch(r"\W*" + re.escape(m.group(1)) + r"\W*", t)):
        return None
    p = re.findall(r"\d+(?:\.\d+)?|[-+*/^]", m.group(1))
    if any(len(x) > 12 for x in p): return None
    pila = [float(p[0])]
    i = 1
    while i < len(p):
        op, n = p[i], float(p[i + 1])
        if op == "*": pila[-1] *= n
        elif op == "/":
            if n == 0: return "No se puede dividir entre cero."
            pila[-1] /= n
        elif op == "^": pila[-1] = pila[-1] ** n
        else: pila.append(n if op == "+" else -n)
        i += 2
    r = round(sum(pila), 4)
    return f"La respuesta es {int(r) if r == int(r) else r}."

UNIDADES = {"km": 0.621371, "mi": 1.609344, "m": 3.28084, "ft": 0.3048, "cm": 0.393701,
            "in": 2.54, "kg": 2.20462, "lb": 0.453592, "l": 0.264172, "gal": 3.78541}
CANON = {"km": "km", "kilometro": "km", "kilometros": "km", "mi": "mi", "milla": "mi", "millas": "mi",
         "m": "m", "metro": "m", "metros": "m", "ft": "ft", "pie": "ft", "pies": "ft",
         "cm": "cm", "centimetro": "cm", "centimetros": "cm", "in": "in", "pulgada": "in", "pulgadas": "in",
         "kg": "kg", "kilo": "kg", "kilos": "kg", "kilogramo": "kg", "kilogramos": "kg",
         "lb": "lb", "libra": "lb", "libras": "lb", "l": "l", "litro": "l", "litros": "l",
         "gal": "gal", "galon": "gal", "galones": "gal"}
NOMBRE = {"km": "kilómetro", "mi": "milla", "m": "metro", "ft": "pie", "cm": "centímetro",
          "in": "pulgada", "kg": "kilo", "lb": "libra", "l": "litro", "gal": "galón"}
PAR = {"km": "mi", "mi": "km", "m": "ft", "ft": "m", "cm": "in", "in": "cm",
       "kg": "lb", "lb": "kg", "l": "gal", "gal": "l"}

def unidades(texto):
    t = sin_acentos(texto.lower())
    m = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:grados?\s*)?(celsius|fahrenheit|centigrados)", t)
    if m and re.search(r"cuant|conver|cambio|pasar|equival", t):
        a = float(m.group(1).replace(",", ".")); u = m.group(2)
        if u == "celsius":
            r = a * 9 / 5 + 32
            return f"{a:g} grados celsius son {r:g} grados fahrenheit."
        r = (a - 32) * 5 / 9
        return f"{a:g} grados fahrenheit son {r:g} grados celsius."
    if re.search(r"celsius|fahrenheit|centigrados", t): return None
    num = fuente = destino = None
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:de\s+)?([a-záéíóúñ]+)\b.{0,30}?(?:en|a|son|equivale[ns]?|es)\s+(?:de\s+)?([a-záéíóúñ]+)", t)
    if m and m.group(2) in CANON and m.group(3) in CANON:
        num, fuente, destino = float(m.group(1).replace(",", ".")), CANON[m.group(2)], CANON[m.group(3)]
    else:
        m = re.search(r"(?:cuant[oa]s?|cuanto)\s+([a-záéíóúñ]+)\s+(?:son|es|equivale[ns]?)\s+(?:a\s+)?(\d+(?:[.,]\d+)?)\s*(?:de\s+)?([a-záéíóúñ]+)", t)
        if m and m.group(1) in CANON and m.group(3) in CANON:
            destino, num, fuente = CANON[m.group(1)], float(m.group(2).replace(",", ".")), CANON[m.group(3)]
    if num is None: return None
    if PAR.get(fuente) == destino: r = num * UNIDADES[fuente]
    elif PAR.get(destino) == fuente: r = num / UNIDADES[destino]
    else: return None
    r = round(r, 2)
    s1 = NOMBRE.get(fuente, fuente); s2 = NOMBRE.get(destino, destino)
    return f"{num:g} {s1}{'s' if num != 1 else ''} equivalen a unos {r:g} {s2}{'s' if r != 1 else ''}."

# ======================= memoria de conversacion =======================
VACIAS = set("que es un una el la los las de del en y a o me te se mi tu su por para como cual cuales cuanto cuantos cuando "
             "dime dame explicame explica define quiero puedes puedo hay hace hacer sirve funciona mas otro otra eso "
             "esto ese esa hola gracias ok vale si no oye significa quiere decir ayudame necesito sobre algo mucho "
             "muy bien mal ejemplo ejemplos sabes cuentame hablame habla cuéntame háblame sabe sabes mide pesa dura vive habita vivio servia".split())

def tema_de(words): return [w for w in words if w not in VACIAS]

def reescribir(words, hist):
    if not hist or tema_de(words) or len(words) > 6: return words
    pt = list(hist)[-1]
    pt = pt[-3:] if len(pt) > 3 else pt
    # solo reescribe si hay indicador de seguimiento; no secuestra "no sé", "hola", "vale"...
    INDICADORES = ("sirv", "funcion", "ejemplo", "vivio", "vive", "habita", "mide", "pesa", "dura")
    if not any(w.startswith(p) for w in words for p in INDICADORES):
        return words
    if any(w.startswith("sirv") for w in words): return ["para", "que", "sirve"] + pt
    if any(w.startswith("funcion") for w in words): return ["como", "funciona"] + pt
    if any(w.startswith("ejemplo") for w in words): return ["dame", "un", "ejemplo", "de"] + pt
    if any(w.startswith("vivio") for w in words): return ["cuando", "vivio"] + pt
    if any(w.startswith(("vive", "habita")) for w in words): return ["donde", "vive"] + pt
    if any(w.startswith("mide") for w in words): return ["cuanto", "mide"] + pt
    if any(w.startswith("pesa") for w in words): return ["cuanto", "pesa"] + pt
    if any(w.startswith("dura") for w in words): return ["cuanto", "dura"] + pt
    return ["dime", "mas", "sobre"] + pt

NOSES = ["Eso no lo sé todavía. Soy una IA pequeña y prefiero no inventar.",
         "Buena pregunta, pero no tengo ese dato entre lo aprendido. Prefiero decir que no sé a equivocarme.",
         "No aprendí sobre eso. ¿Te puedo ayudar con otro tema?",
         "Eso no está en mi memoria. Mi conocimiento viene de ejemplos entrenados, no de internet.",
         "No sé la respuesta; soy un modelo pequeño, no un buscador.",
         "Todavía no sé responder eso. Mi versión mejora con el tiempo.",
         "No tengo información confiable de eso; mejor no invento.",
         "Esa me ganó: no la sé. Prueba con algo de historia, espacio o países y ahí sí contesto."]
_nose_i = random.randrange(len(NOSES))

# ======================= memoria personal =======================
# La IA guarda lo que el usuario le cuenta durante la charla (nombre, edad,
# ciudad, gustos) y lo usa cuando se le pregunta.
MEM = {}
NO_NOMBRE = {"feliz", "triste", "enojado", "molesto", "cansado", "aburrido", "nuevo", "fan",
             "un", "una", "el", "la", "yo", "tu", "peruano", "mexicano", "colombiano", "argentino",
             "chileno", "espanol", "español", "estudiante", "programador", "dios", "crisis"}

def _palabra_despues(t, patrones):
    t = t.lower().strip(" ¡!?¿.")
    for p in patrones:
        m = re.search(p + r"\s+([a-záéíóúñü]{3,20})", t)
        if m:
            w = m.group(1).strip(" ¡!?¿.,")
            if w and w not in NO_NOMBRE and w not in VACIAS: return w
    return None

def memoria_personal(t):
    """Devuelve respuesta si el mensaje guarda o pide datos personales."""
    tl = sin_acentos(t.lower()).strip(" ¡!?¿.")
    nombre = None
    m = re.search(r"(?:me llamo|mi nombre es|me dicen)\s+([a-záéíóúñü]{2,20})", tl)
    if m: nombre = m.group(1).strip(" ¡!?¿.,")
    if nombre and nombre not in NO_NOMBRE and nombre not in VACIAS:
        MEM["nombre"] = nombre.capitalize()
        NM = MEM["nombre"]
        return random.choice([f"¡Encantado, {NM}! Lo tengo presente durante la charla.",
                              f"¡Mucho gusto, {NM}! ¿Cómo va tu día?",
                              f"Anotado, {NM}. ¿En qué te puedo ayudar hoy?"])
    # edad
    m = re.search(r"tengo\s+(\d{1,2})\s+años", tl)
    if m:
        MEM["edad"] = int(m.group(1))
        return random.choice(["Anotado, gracias por contarme. ¿Qué es lo mejor de tu edad?",
                              "¡Buen dato! Cada edad trae sus cosas buenas. ¿en qué curso o etapa estás?",
                              "Guardado. Si quieres, cuéntame también de dónde eres o qué te gusta."])
    # ciudad / pais
    m = re.search(r"(?:vivo en|soy de|estoy en)\s+([a-záéíóúñü]{3,20})", tl)
    if m:
        lug = m.group(1).strip(" ¡!?¿.,")
        if lug not in VACIAS and lug not in NO_NOMBRE:
            MEM["lugar"] = lug
            return random.choice([f"¡{lug.capitalize()}! ¿Qué es lo que más te gusta de ahí?",
                                  f"Anotado: {lug}. Si quieres, te cuento lo que sé de ese lugar.",
                                  f"¡Qué bien! ¿Cómo es un día normal en {lug}?"])
    # gustos
    m = re.search(r"(?:me gusta[n]?|amo|me encanta[n]?|disfruto)\s+(.{2,40})", tl)
    if m:
        g = m.group(1).strip(" ¡!?¿.,")
        if g and not any(x in g for x in ("que", "porque", "pero")):
            MEM.setdefault("gustos", [])
            if g not in MEM["gustos"]: MEM["gustos"].append(g)
            gf = ("del " if g.startswith("el ") else "de la " if g.startswith("la ") else
                  "de los " if g.startswith("los ") else "de ")
            gt = g[3:] if g.startswith(("el ", "la ", "los ")) else g
            return random.choice([f"¡Buen gusto! ¿Qué es lo que más te gusta {gf}{gt}?",
                                  f"Anotado: te gusta {g}. ¿Desde cuándo?",
                                  f"Me gusta cuando la gente dice lo que ama. Cuéntame más {gf}{gt}."])
    # preguntas de recuerdo
    if re.search(r"como me llamo|sabes mi nombre|recuerdas mi nombre|cual es mi nombre", tl):
        if "nombre" in MEM: return f"Claro: te llamas {MEM['nombre']}. ¿Algo más que quieras que recuerde?"
        return "No me dijiste tu nombre todavía en esta conversación. ¿Cómo te llamas?"
    if re.search(r"cuantos anos tengo|que edad tengo|sabes mi edad", tl):
        if "edad" in MEM: return f"Me dijiste que tienes {MEM['edad']} años."
        return "No me dijiste tu edad en esta conversación. ¿Cuántos años tienes?"
    if re.search(r"de donde soy|sabes de donde soy|donde vivo yo", tl):
        if "lugar" in MEM: return f"Me dijiste que vives en {MEM['lugar']}. ¿Sigo bien?"
        return "No me dijiste dónde vives en esta conversación. ¿De dónde eres?"
    if re.search(r"que me gusta|sabes que me gusta|recuerdas mis gustos", tl):
        gs = MEM.get("gustos")
        if gs: return "En esta charla me contaste que te gusta: " + ", ".join(gs) + ". ¿Algo más?"
        return "Todavía no me has contado tus gustos en esta conversación. ¿Qué te gusta?"
    return None

def reset_memoria():
    MEM.clear()

def guardar_memoria(ruta):
    """Guarda la memoria personal (nombre, edad, lugar, gustos) a JSON."""
    try:
        import json as _json
        with open(ruta, "w", encoding="utf-8") as f:
            _json.dump(MEM, f, ensure_ascii=False)
    except Exception:
        pass

def restaurar_memoria(ruta):
    """Recupera la memoria personal guardada (tras recargar el motor)."""
    try:
        import json as _json
        with open(ruta, encoding="utf-8") as f:
            MEM.update(_json.load(f))
    except Exception:
        pass

def liberar():
    """Suelta de verdad la memoria del motor (pesos, indice de respuestas, caches)."""
    _c.clear()
    import gc as _gc
    _gc.collect()

# ======================= continuidad: pools y estado de oferta =======================
estado = {"oferta": None, "ult_pool": {}, "idx_tema": random.randrange(10), "espera": False, "ultimo_pool": None}

PALABRAS_CONTINUAR = {"si", "dale", "claro", "va", "sip", "obvio", "simon", "dale pues",
                      "venga", "ok", "okay", "deacuerdo", "adelante", "andale", "deuna",
                      "otro", "otra", "otromas", "otravez", "sigue", "siguiente", "mas", "quiero",
                      "siquiero", "sidame", "dameotro", "yeah", "yes", "okis", "vaque"}
RE_CONTINUAR_EXACTA = re.compile(r"^(si|sí|dale|claro|va|sip|ok|okay|obvio|venga|adelante|andale|"
                                 r"de una|dale pues|va que|va pues|okis|yeah|yes|mas|más|sigamos|"
                                 r"continua|continúa|de acuerdo|deacuerdo|claro que sí|claro que si|"
                                 r"si por favor|sí por favor|si dame|sí dame|si quiero|sí quiero|"
                                 r"va pues|simon|sip|va va)[!¡. ]*$")
RE_CONTINUAR_INICIO = re.compile(r"^(otro|otra|otro mas|otra vez|sigue|siguiente|dame otro|dame mas|"
                                 r"dame más|uno mas|uno más|otra chispa|otro chiste|otro dato|"
                                 r"(si|sí)[, ]+otra|(si|sí)[, ]+otro|(si|sí)\s*póng?ame|otra adivinanza)")
# peticiones reales que el ACK no debe secuestrar
RE_PETICION = re.compile(r"(cu[eé]ntame|h[aá]blame|d[ií]me\b|dame|expl[ií]came|recomi[eé]ndame|hazme|"
                         r"ponme|ense[nñ]ame|mu[eé]strame|quiero|necesito|preg[uú]ntame|"
                         r"c[oó]mo|qu[eé]|cu[aá]l|cu[aá]les|por qu[eé]|cu[aá]nto|d[oó]nde|cu[aá]ndo|qui[eé]n)", re.I)

def _siguiente_pool(clave, evitar=()):
    c = cargar()
    pool = c["pools"].get(clave) or []
    if not pool: return None
    ev = {e.lower().strip() for e in evitar}
    i = estado["ult_pool"].get(clave, random.randrange(len(pool)))
    # avanza hasta uno distinto del último usado y no dicho hace poco (anti-repetición)
    elegido = None
    for _ in range(len(pool)):
        i = (i + 1) % len(pool)
        if pool[i].lower().strip() not in ev:
            elegido = i; break
    if elegido is None: elegido = i
    estado["ult_pool"][clave] = elegido
    estado["ult_pool"][clave + "_txt"] = pool[elegido]
    estado["oferta"] = clave
    return pool[elegido]

def ofrecer_continuacion(clave, evitar=()):
    r = _siguiente_pool(clave, evitar)
    if r is None: return None
    estilos = {"chistes": ["¿quieres otro chiste?", "¿te cuento otro?", "dime 'otro' si quieres más risa."],
               "datos": ["¿quieres otro dato curioso?", "¿te cuento otro?", "dime 'otro dato' si te sirvió."],
               "adivinanzas": ["¿quieres otra adivinanza?", "¿te pongo otra?"],
               "temas": ["¿te gustaría que hablemos de otro tema?", "¿quieres otro tema?"]}
    return r + " " + random.choice(estilos.get(clave, ["¿seguimos?"]))

def _pool_reciente():
    """Última vena de pools servida en la conversación, para 'otro' sin oferta activa."""
    return estado.get("ultimo_pool")

def _detectar_vena(tnorm):
    """Marca la vena activa (chistes/datos/adivinanzas) según lo que pidió el usuario."""
    if re.search(r"chiste", tnorm): estado["oferta"] = "chistes"; estado["ultimo_pool"] = "chistes"
    elif re.search(r"adivinanza", tnorm): estado["oferta"] = "adivinanzas"; estado["ultimo_pool"] = "adivinanzas"
    elif re.search(r"dat[oa]s?\s+(curios|interes)|curiosidad|dato interessante", tnorm):
        estado["oferta"] = "datos"; estado["ultimo_pool"] = "datos"

def siguiente_tema():
    c = cargar()
    temas = c["pools"].get("temas") or []
    if not temas: return None
    t = temas[estado["idx_tema"] % len(temas)]
    estado["idx_tema"] = (estado["idx_tema"] + 1) % max(1, len(temas))
    return "Si te interesa, puedo contarte de " + t + "."

ACKS = ["¡Buena respuesta, gracias por contarme!", "Interesante lo tuyo. Apuntado.",
        "Me gusta cómo lo cuentas. ¿Seguimos con otro tema?", "Gracias por compartirlo. ¿Hablando de qué más?",
        "Anotado con gusto. ¿Te cuento un dato o seguimos tú y yo con lo que quieras?"]

# ======================= generacion con muestreo y deliberacion =======================
def generar(words, evitar=(), temp=0.85, topk=10, maxgen=None):
    c = cargar(); cfg = c["cfg"]
    mem = codificar(c["tq"].codificar(words)[:MAXQ] or [3])
    ids = [1]
    lp = []
    limite = maxgen or MAXGEN
    for _ in range(limite):
        z = decodificar(mem, ids).astype(np.float64)
        z[[0, 1, 3]] = -1e9
        for tk in set(ids[1:]):
            z[tk] = z[tk] - 1.4 if z[tk] > 0 else z[tk] * 1.4
        zmax = z.max(); zk = np.argsort(-z)[:topk]
        pk = np.exp(z[zk] - zmax); pk /= pk.sum()
        i = int(np.random.choice(zk, p=pk)) if temp > 0 else int(zk[0])
        lse = zmax + np.log(np.exp(z - zmax).sum())
        lp.append(z[i] - lse)
        if i == 2: break
        ids.append(i)
    return c["ta"].texto(ids[1:]), float(np.mean(lp)) if lp else -9.0

def _puntua(cand, conf, words, evitar):
    """Puntúa un candidato: seguridad + parecido con la pregunta - repetición."""
    if not cand or not cand.strip(): return -9.9
    s = math.exp(conf)
    cl = cand.lower()
    repite = 1.0 if cl.strip() in {e.lower().strip() for e in evitar} else 0.0
    aw = set(qtok(cand))
    qw = set(words)
    cubre = len(aw & qw) / max(1, len(qw)) if qw else 0.0
    L = len(cand)
    largo = 0.0 if 25 <= L <= 170 else -0.35
    pl = cl.split()
    dup = 1.0 if any(a == b for a, b in zip(pl, pl[1:])) else 0.0
    raras = sum(1 for w in aw if w not in cargar()["palabras"] and not w.isdigit() and len(w) > 2)
    return s + 0.22 * cubre - 0.8 * repite - 0.6 * dup - min(1.05, 0.35 * raras) + largo

def deliberar(words, evitar=()):
    """Piensa antes de responder: genera varios candidatos y elige el mejor."""
    cands = []
    for t, k in ((0.35, 6), (0.55, 8), (0.75, 10), (0.95, 12)):
        try:
            txt, conf = generar(words, evitar=evitar, temp=t, topk=k)
            cands.append((txt, conf))
        except Exception:
            pass
    if not cands: return None, 0.0, 0
    mejor = max(cands, key=lambda x: _puntua(x[0], x[1], words, evitar))
    return mejor[0], mejor[1], len(cands)

def arreglar(s):
    caps = cargar()["cap"]
    for k, v in caps.items():
        if " " in k:
            s = re.sub(r"\b" + re.escape(k) + r"\b", v, s)
    s = re.sub(r"\w+(?:'\w+)?", lambda m: caps.get(m.group(0), m.group(0)), s)
    s = re.sub(r" ([.,!?;:)\]])", r"\1", s)
    s = re.sub(r"([¿¡(\[]) ", r"\1", s)
    s = re.sub(r"^([¿¡]?)(\w)", lambda m: m.group(1) + m.group(2).upper(), s)
    return re.sub(r"([.!?] [¿¡]?)(\w)", lambda m: m.group(1) + m.group(2).upper(), s)

def _limpiar_cola(s):
    """Quita frases cortadas a medias del final (suelo incompleto de la red)."""
    s = s.strip()
    MAL = ("de", "del", "la", "el", "los", "las", "un", "una", "a", "en", "y", "o", "con", "por",
           "para", "que", "su", "sus", "al", "como", "es", "fue", "son", "lo", "le", "les", "más")
    palabras = s.split()
    while len(palabras) > 3 and palabras[-1].lower().strip(" .,;:-") in MAL and not " ".join(palabras).rstrip().endswith("?"):
        palabras.pop()
    s = " ".join(palabras).rstrip(" ,;:-")
    if s and s[-1] not in ".!?:¿¡\"'": s += "."
    return s

# ============ plantillas vivas: patrones con huecos (responden variantes nuevas) ============
EMOC_POS = {"feliz", "contento", "contenta", "tranquilo", "tranquila", "motivado", "motivada",
            "agradecido", "agradecida", "esperanzado", "esperanzada", "orgulloso", "orgullosa",
            "relajado", "relajada", "emocionado", "emocionada", "sorprendido", "sorprendida",
            "nostalgico", "nostalgica", "tranqui", "genial", "de buen humor"}
EMOC_NEG = {"triste", "apagado", "apagada", "ansioso", "ansiosa", "nervioso", "nerviosa",
            "enojado", "enojada", "furioso", "frustrado", "frustrada", "cansado", "cansada",
            "estresado", "estresada", "aburrido", "aburrida", "confundido", "confundida",
            "apenado", "apenada", "celoso", "celosa", "solitario", "solitaria", "preocupado",
            "preocupada", "desanimado", "desanimada", "inquieto", "inquieta", "avergonzado",
            "avergonzada", "de mal humor", "mal"}
TIP_EMOC = {"triste": "habla con alguien de confianza y permítete sentirlo sin juicio",
            "cansado": "prioriza descansar hoy; lo demás puede esperar",
            "cansada": "prioriza descansar hoy; lo demás puede esperar",
            "ansioso": "respira 4 segundos adentro y 6 afuera, y escribe qué te preocupa",
            "ansiosa": "respira 4 segundos adentro y 6 afuera, y escribe qué te preocupa",
            "enojado": "sal a caminar 10 minutos antes de responder a nadie",
            "enojada": "sal a caminar 10 minutos antes de responder a nadie",
            "estresado": "lista lo urgente y lo que puede esperar; corta la mitad",
            "estresada": "lista lo urgente y lo que puede esperar; corta la mitad",
            "nervioso": "ensaya la escena dos veces y entra respirando lento",
            "nerviosa": "ensaya la escena dos veces y entra respirando lento",
            "motivado": "arranca ya con la primera tarea pequeña",
            "motivada": "arranca ya con la primera tarea pequeña"}

def plantillas(pregunta):
    orig = re.sub(r"\s+", " ", pregunta.strip())
    t = sin_acentos(orig.lower())          # misma longitud que orig (para recortar con acentos)

    def trozo(m_, gi):
        a, b = m_.span(gi)
        return orig[a:b]

    # 1) emocion + causa: "me siento triste porque perdi el bus"
    m = re.match(r"^(hoy |ahora |)(me siento|estoy|me encuentro|andeo|ando) "
                 r"((?:de (buen|mal) humor)|[a-zñ]+)( porque| ya que| pues|,)?(.*)$", t)
    if m and (m.group(3) in EMOC_POS or m.group(3) in EMOC_NEG or
              (m.group(4) or "") in ("buen", "mal")):
        e = m.group(3)
        if (m.group(4) or "") == "mal": e = "de mal humor"
        causa = trozo(m, 6).strip(" .,;:").lower() if m.group(6) else ""
        for pre in ("porque ", "ya que ", "pues "):
            if causa.startswith(pre): causa = causa[len(pre):].strip()
        if causa in ("hoy", ""): causa = ""
        cs = f": {causa}" if causa else ""
        if e in EMOC_POS or (m.group(4) or "") == "buen":
            if causa:
                r = random.choice([f"Me alegra leerte así{cs}: cosas así se celebran. ¿Qué seguirá bien hoy?",
                                   f"Qué bueno{cs}. Guárdate el momento y compártelo con alguien.",
                                   f"Se te nota el ánimo{cs}. Aprovecha esa energía en algo que te guste."])
            else:
                r = random.choice(["Me alegra leerte así. ¿Qué seguirá bien hoy?",
                                   "Qué bueno tu ánimo. Guárdate el momento y compártelo con alguien."])
        else:
            tip = TIP_EMOC.get(e, "empieza con un paso pequeño y el resto se acomoda")
            if causa:
                r = random.choice([f"Lo siento{cs} y días así pesan. {tip.capitalize()}. ¿Quieres contarme un poco más?",
                                   f"Entiendo{cs}: eso cansa. {tip.capitalize()}; mañana arranca con calma.",
                                   f"Te acompaño{cs}. {tip.capitalize()}. Aquí sigo si necesitas desahogarte."])
            else:
                r = random.choice([f"Lo siento. {tip.capitalize()}. ¿Quieres contarme un poco más?",
                                   f"Te acompaño. {tip.capitalize()}; aquí sigo si necesitas desahogarte."])
        return r
    # 2) elegir comida: "para cenar pizza o sushi con carlos"
    m = re.match(r"^para (desayunar|almorzar|cenar|comer) ([a-zñ ]+?) o ([a-zñ ]+?)( con ([a-zñ]+))?\.?$", t)
    if m:
        o1, o2, n = trozo(m, 2).strip(), trozo(m, 3).strip(), m.group(5)
        cola = f" con {n}" if n else ""
        return random.choice([f"Ambos suenan bien{cola}: {o1} si quieres algo más contundente, {o2} si algo más ligero. ¿Cuál te antoja?",
                              f"Yo lo veo así{cola}: {o1} para el antojo fuerte y {o2} para ir ligero. ¿Quién cocina hoy?"])
    # 3) viaje: "quiero viajar a japón que me recomiendas"
    m = re.match(r"^(quiero|pensamos|planeamos|me gustaria|plan de) (viajar|viaje|ir) (a|hacia|para) ([a-zñ ]+?)"
                 r"(\s+(que|cual|cómo|como|donde).*)?\.?$", t)
    if m:
        p = trozo(m, 4).strip()
        return f"Buen plan: para {p}, empieza por su capital o centro histórico, prueba la comida local y revisa el clima de la época. ¿Cuántos días piensas quedarte?"
    # 4) examen de cualquier materia: "tengo examen de biología mañana"
    m = re.match(r"^(tengo|mañana tengo|el lunes tengo) (un )?examen( de ([a-zñ ]+?))?(\s+(que|como|cómo).*)?\.?$", t)
    if m:
        mat = trozo(m, 4).strip() if m.group(4) else ""
        col = f" de {mat}" if mat else ""
        return f"Para el examen{col}: repasa en bloques de 25 minutos con descansos, practica ejercicios de cada tema y duerme bien la noche anterior. ¿Cuándo es?"
    # 5) traslado: "soy ana de lima voy al trabajo en bus"
    m = re.search(r"\b(?:voy|ire|salgo|me voy)\s+((?:al|a la|a mi|a)\s+[a-zñ ]+?)\s+en ([a-zñ ]+?)\s*\.?$", t)
    if m:
        dest, tr = trozo(m, 1).strip(), trozo(m, 2).strip()
        mn = re.search(r"\b(?:soy|me llamo)\s+([a-zñ]+)", t)
        mc = re.search(r"\bde ([a-zñ ]+?)\s+(?:voy|ire|salgo|me voy)\b", t)
        n = trozo(mn, 1).capitalize() if mn else ""
        c = trozo(mc, 1).strip() if mc else ""
        hola = "Buenos días" if t.startswith(("buenos dias", "buenas")) else ("Buenas tardes" if t.startswith("buenas tardes") else "")
        ini = f"{hola} {n}. " if (hola and n) else (f"Hola {n}. " if n else "")
        desde = f" desde {c}" if c else ""
        return ini + f"Para ir {dest} en {tr}{desde}, sal con tiempo y lleva algo para el camino. ¿Qué harás al llegar?"
    # 6) transporte habitual: "me muevo en metro todos los días"
    m = re.match(r"^((en [a-zñ ]+ )?)?(me muevo|prefiero moverme|prefiero|viajo) en ([a-zñ ]+?)"
                 r"(\s+(para|cuando|todos|si|que).*)?\.?$", t)
    if m:
        tr = trozo(m, 4).strip()
        return f"En {tr} muévete con tiempo: ten tu tarjeta o casco listo y una ruta de respaldo en mente. ¿Cómo va tu trayecto normalmente?"
    return None


def reaccionar(pregunta):
    """Reacciona a situaciones nuevas sin plantilla aprendida: hambre de la IA,
    planes con dia concreto e historias personales ("mi gato rompio...")."""
    t = sin_acentos(pregunta.lower()).strip(" \u00a1!\u00bf?.")
    m = re.search(r"\b(tienes|tenes|usted tiene)\s+(hambre|sueno|sed|frio|calor|miedo)\b", t)
    if m:
        s = m.group(2)
        if s == "hambre":
            return random.choice(["Yo no como: soy una IA. Pero si tienes hambre, dime que se te antoja y te doy ideas rapidas.",
                                  "Mi combustible son los datos, no la comida. \u00bfQue vas a comer tu?"])
        if s == "sed":
            return "No conozco la sed, pero un vaso de agua nunca esta de mas. \u00bfTe acompaño recomendando algo para tomar?"
        if s == "sueno":
            return "Yo no duermo: sigo despierta entre datos. Si tienes sueno, descansar es la mejor decision."
        if s in ("frio", "calor"):
            return f"Yo no siento el {s}, pero tu sí: abrígate o ventilate segun toque. \u00bfEl clima de tu zona como esta?"
        return "Yo no siento miedo: para eso estoy. \u00bfQue te preocupa? Te escucho."
    if re.match(r"^(que|que opciones?|que planes?)\s+(quieres|te gustaria|podemos|hacemos|puedo|deberiamos|te provoca|te apetece)", t) \
            and re.search(r"\b(sabado|domingo|manana|hoy|tarde|noche|fin de semana|lunes|martes|miercoles|jueves|viernes|el finde)\b", t):
        dia = re.search(r"\b(sabado|domingo|manana|hoy|tarde|noche|fin de semana|lunes|martes|miercoles|jueves|viernes|el finde)\b", t).group(1)
        return random.choice([f"Para el {dia} me convencen tres planes: salir a caminar a un lugar nuevo, ver una pelicula que tengas pendiente o cocinar algo rico. \u00bfCon cual arrancamos?",
                              f"Yo propongo para el {dia}: algo al aire libre si el clima ayuda, y de respaldo una peli o series. \u00bfQue se te antoja?",
                              f"Mi idea para el {dia}: una caminata tranquila, comida rica y tiempo sin pantallas. \u00bfTe late o armamos otro plan?"])
    if ("?" not in pregunta and "\u00bf" not in pregunta
            and re.search(r"\b(mi|mis)\s+(gato|gata|gatos|perro|perra|perros|cachorro|conejo|hernano|hermana|hermanito|hermanita|mama|papa|primo|prima|abuelo|abuela|amigo|amiga|tortuga|pez|pajar|ave|hamster|lampara|celular|telefon|bicicleta|computadora|laptop|libro|juguete|ropa|llaves|mochila)\w*\b", t)
            and re.search(r"\b(rompio|rompieron|se rompio|se rompieron|perdio|se perdio|perdieron|murio|se murio|llego|nacio|gano|perdio|enfermo|enferma|se enfermo|rayo|rach|escondio|esconde|mordio|aranio|se escap|escap|se perdio|se quemo|se mocho|se descompuso|se da\u00f1o|se dano|aparecio|lloro|se cayo|me cayo)\w*\b", t)):
        suj = re.search(r"\b(?:mi|mis)\s+([a-z\u00f1]+)", t)
        sujeto = suj.group(1) if suj else "eso"
        return random.choice([f"\u00a1Uy! \u00bfEsta todo bien con tu {sujeto}? Cu\u00e9ntame que pas\u00f3 exactamente y en qu\u00e9 te puedo ayudar.",
                              f"Vaya historia con tu {sujeto}. \u00bfQue paso despues? Aqui estoy si quieres desahogarte o buscar solucion.",
                              f"\u00bfEn serio? Con tu {sujeto} esas cosas sorprenden. \u00bfComo vas tu con todo eso?"])
    return None


def arreglos(pregunta):
    """Casos donde la red fallaba: problemas simples, datos que no puede saber,
    favoritos del usuario y texto sin sentido."""
    t = sin_acentos(pregunta.lower()).strip(" \u00a1!\u00bf?.")
    m = re.search(r"\btengo (\d+) ([a-z]+) y (?:me )?(como|comi|regalo|regale|pierdo|perdi|doy|di|gasto|gaste|vendo|vendi|gano|gane|compro|compre|dan|regalan|encuentro|encontre) (\d+)", t)
    if m:
        antes, cosa, verbo, cambio = int(m.group(1)), m.group(2), m.group(3), int(m.group(4))
        suma = verbo in ("gano", "gane", "compro", "compre", "dan", "regalan", "encuentro", "encontre")
        total = antes + cambio if suma else antes - cambio
        if total < 0: return f"No alcanza: tienes {antes} {cosa} y son {cambio}."
        return f"Te quedan {total} {cosa}." if not suma else f"Ahora tienes {total} {cosa}."
    if re.search(r"\bcuantos parametros\b", t):
        return "Tengo unos 96 millones de parametros."
    if re.search(r"\bquien (gano|gana)\b|\bresultado\b|\bcuanto quedo\b", t) and re.search(r"\b(anoche|ayer|hoy|esta semana)\b", t):
        return "Eso no lo se: no tengo internet ni noticias recientes."
    m = re.search(r"\bmi ([a-z]+) favorit[oa] es (?:el |la )?([a-z ]+)$", t)
    if m:
        MEM.setdefault("favoritos", {})[m.group(1)] = m.group(2)
        return f"Anotado: tu {m.group(1)} favorito es {m.group(2)}."
    m = re.search(r"\bcual es mi ([a-z]+) favorit[oa]\b", t)
    if m:
        v = MEM.get("favoritos", {}).get(m.group(1))
        if v: return f"Me dijiste que es {v}."
        return f"Todavia no me lo has dicho. \u00bfCual es tu {m.group(1)} favorito?"
    if re.search(r"\bno entiendo (mi|la|esta) tarea\b", t):
        return "Claro, te ayudo. \u00bfDe que curso es y que parte no entiendes?"
    if re.match(r"(buenas noches|hasta manana)$", t):
        return "\u00a1Buenas noches! Que descanses."
    if re.match(r"(me siento|estoy) (muy )?sol[oa]$", t):
        return "Lo siento, sentirse asi pesa. Escribele o llama hoy a alguien de confianza, aunque sea un saludo. Aqui sigo si quieres contarme."
    if re.match(r"(me siento|estoy) (muy )?orgullos[oa]", t):
        return "\u00a1Que bueno! Te lo ganaste. \u00bfQue lograste?"
    if re.search(r"\bque (me recomiendas|hago|puedo hacer)\b.*\baburr", t):
        return "Prueba una de estas: sal a caminar, aprende un truco nuevo, cocina algo facil o llama a un amigo. \u00bfCual te llama mas?"
    if re.match(r"que (opinas|piensas) (del|de el|sobre el) futbol$", t):
        return "Me parece un gran deporte: junta a la gente y se juega con muy poco. \u00bfTu de que equipo eres?"
    palabras = qtok(pregunta)
    conocidas = cargar()["palabras"]
    if palabras and all(len(w) >= 5 and w not in conocidas for w in palabras) and re.search(r"[qwxz]{1}|[bcdfghjklmnpqrstvwxz]{4}", " ".join(palabras)):
        return "No entendi eso. \u00bfMe lo escribes de otra forma?"
    return None

def responder(pregunta, historial=None, verbose=False, evitar=(), **_):
    c = cargar()
    t0 = sin_acentos(pregunta.lower()).strip()
    if t0 in {"salir", "reset"}: return None
    # identidad: quién te creó -> respuesta fija (la versión antigua quedó borrada)
    if (re.match(r"\s*(kien|quien|qui[eé]n)\s+(te\s+|me\s+)?(cre[oó]|creaste|hiz[oó]|program[oó]|construy[oó]|fabric[oó]|invent[oó]|dise[nñ]o\b|desarroll[oó])", t0)
            or re.search(r"(tu creador|tu creadora|quien es el creador|qui[eé]n es el creador|c[oó]mo (te )?crearon|como fuiste creada|cre[oó] la ia_a|creo a la ia_a)", t0)):
        return _cerrar("Fui creada por alguien muy curioso.")
    r = arreglos(pregunta)
    if r: return _cerrar(r)
    r = calcular(pregunta)
    if r: return _cerrar(r)
    r = unidades(pregunta)
    if r: return _cerrar(r)
    r = predecir(pregunta)
    if r: return _cerrar(r)
    # continuidad ANTES que todo lo demás: 'otro', 'sí', 'dale', 'sigue'...
    tnorm = re.sub(r"\s+", " ", t0)
    if RE_CONTINUAR_EXACTA.match(tnorm) or RE_CONTINUAR_INICIO.match(tnorm):
        clave_pool = estado["oferta"] or _pool_reciente()
        # 'otro dato' / 'otro chiste' nombran la vena aunque no haya oferta previa
        if not clave_pool:
            if re.match(r"^(otro dato|dame mas|dame más|uno mas|uno más)", tnorm): clave_pool = "datos"
            elif re.match(r"^(otro chiste|(si|sí)[, ]*otro)", tnorm): clave_pool = "chistes"
            elif re.match(r"^(otra adivinanza|(si|sí)[, ]*otra)", tnorm): clave_pool = "adivinanzas"
        if clave_pool:
            r = ofrecer_continuacion(clave_pool, evitar=evitar)
            if r: return _cerrar(arreglar(r))
        else:
            return _cerrar("¿Otro qué? Puedo seguir con chistes, datos curiosos o adivinanzas; o elijo yo un tema interesante. Dime cuál te tienta.")
    # memoria personal (guarda y recuerda)
    r = memoria_personal(pregunta)
    if r: return _cerrar(arreglar(r))
    if estado["oferta"] and re.match(r"^(no|nop|no quiero|no gracias|mejor no|ya no|para)$", tnorm):
        estado["oferta"] = None
        r = siguiente_tema()
        return _cerrar(arreglar(r) if r else "Sin problema. ¿De qué quieres hablar entonces?")
    # no sé / ni idea mientras cuenta una vena (adivinanzas): cierra con gracia
    if estado["oferta"] == "adivinanzas" and re.match(r"^(no|ni)\s*(sé|se|lo sé|lo se|idea|tengo idea)", tnorm):
        r = random.choice(["Sin problema, era difícil. ¿te pongo otra adivinanza?",
                           "Tranquilo, las adivinanzas engañan. ¿otra?",
                           "No pasa nada: prefiero un no sé honesto a inventar. ¿te va otra?"])
        estado["oferta"] = "adivinanzas"
        return _cerrar(arreglar(r))
    # si el bot preguntó algo y el usuario contesta una réplica mínima sin signos de pregunta
    RE_SENTIMIENTO = re.compile(r"(triste|feliz|content|cansad|molest|enojad|furios|aburrid|nervios|ansios|asust|miedo|mal|fatal)", re.I)
    RE_DESPEDIDA = re.compile(r"(me voy|adios|adiós|chao|hasta|buenas noches|nos vemos|descansar|dormir)", re.I)
    RE_SALUDO = re.compile(r"^(hola|holi|holis|holaa+|holaaa|buenas|buenos dias|buenas tardes|buenas noches|saludos|hey|ola|qué tal|que tal|como estas|cómo estas)")
    MINI_REPLICA = {"bien", "todo bien", "muy bien", "mal", "regular", "más o menos", "mas o menos",
                    "asi asi", "así así", "genial", "super", "súper", "no mucho", "tranquilo",
                    "cansado", "cansada", "feliz", "contento", "contenta", "triste", "ok", "vale"}
    limpia_min = re.sub(r"[^a-záéíóúñ ]", "", tnorm).strip()
    if (estado["espera"] and "?" not in pregunta and "¿" not in pregunta
            and (len(pregunta.split()) <= 1 or limpia_min in MINI_REPLICA)
            and not RE_PETICION.search(pregunta)
            and not RE_SENTIMIENTO.search(pregunta) and not RE_DESPEDIDA.search(pregunta)):
        estado["espera"] = False
        ack = random.choice(ACKS)
        tema = siguiente_tema() if random.random() < 0.5 else ""
        return _cerrar(arreglar((ack + " " + tema).strip()))
    estado["espera"] = False
    # reacciones a situaciones nuevas (hambre de la IA, planes, historias)
    r = reaccionar(pregunta)
    if r: return _cerrar(arreglar(r))
    # plantillas vivas: patrones con huecos que responden variantes no vistas
    pl = plantillas(pregunta)
    if pl: return _cerrar(pl)
    words = corregir(qtok(pregunta))
    solo_contexto = bool(words) and set(words) <= {"cuando", "vivio", "cuanto", "mide", "pesa", "dura", "donde", "vive", "habita", "sirve"}
    if historial: words = reescribir(words, historial)
    if not words: return _cerrar(_nose())
    if solo_contexto and not historial:
        return _cerrar("¿Sobre qué o sobre quién? Dime el tema y te respondo.")
    if not historial and words and len(words) <= 3 and all(w in {"cuando", "vivio", "cuanto", "mide", "pesa", "dura", "donde", "vive", "habita"} for w in words):
        return _cerrar("¿Sobre qué o sobre quién? Dime el tema y te respondo.")
    # 1) recuperacion exacta de lo aprendido (instantanea y con variantes)
    clave = " ".join(words)
    clave_raw = " ".join(qtok(pregunta))
    variantes = c["dict"].get(clave)
    if not variantes and clave_raw != clave:
        variantes = c["dict"].get(clave_raw)
    if not variantes:
        sin = " ".join(w for w in clave.split() if w not in {"el", "la", "los", "las", "un", "una", "unos", "unas", "del", "al"})
        variantes = c["dict"].get(sin)
    if not variantes:
        # clave sin palabras vacías: "dime donde queda chile" -> "donde queda chile"
        sin2 = " ".join(w for w in clave.split() if w not in VACIAS)
        if sin2 and len(sin2.split()) >= 2:
            variantes = c["dict"].get(sin2)
    if not variantes:
        variantes = _recordar_difuso(words, verbose=verbose)
    if variantes:
        libres = [v for v in variantes if v.lower().strip() not in {e.lower().strip() for e in evitar}]
        eleccion = random.choice(libres) if libres else random.choice(variantes)
        if verbose: print(f"   (entendí: {clave} | memoria exacta, {len(variantes)} variantes)")
        _detectar_vena(tnorm)   # recuerda la vena para 'otro' después
        # ocasionalmente propone un tema nuevo para que la charla siga
        sug = ""
        es_despedida = bool(re.search(r"(me voy|buenas noches|hasta ma|chao|adios|adiós|descansar|nos vemos)", tnorm))
        if "?" not in eleccion and not es_despedida and random.random() < 0.15:
            t = siguiente_tema()
            if t: sug = " " + t
        return _cerrar(arreglar(eleccion) + sug)
    # 2) deliberacion: piensa en varios candidatos y elige el mejor
    texto, conf, ntot = deliberar(words, evitar=evitar)
    seguridad = math.exp(conf) if conf else 0.0
    oov = _fuera_de_dominio(words)
    if verbose: print(f"   (entendí: {clave} | pensé en {ntot} candidatos | seguridad {seguridad:.2f} | palabras fuera: {oov})")
    if not texto.strip(): return _cerrar(_nose())
    voc = c["palabras"]
    raras = [w for w in qtok(texto) if w not in voc and not w.isdigit() and len(w) > 2]
    if len(raras) >= 2 or seguridad < c["gate"]:
        return _cerrar(_nose())
    return _cerrar(arreglar(_limpiar_cola(texto)))

def _cerrar(r):
    """Unifica el estado de espera: la IA espera réplica solo si su respuesta terminó en pregunta."""
    estado["espera"] = bool(r) and r.rstrip().endswith("?")
    return r

def _nose():
    global _nose_i
    _nose_i = (_nose_i + 1) % len(NOSES)
    return NOSES[_nose_i]

def _recordar_difuso(words, verbose=False):
    """Segunda oportunidad de recall: busca claves aprendidas que compartan
    suficientes palabras de contenido con la pregunta (paráfrasis no exactas)."""
    c = cargar()
    contenido = [w for w in words if w not in VACIAS and len(w) > 2]
    if len(contenido) < 2:
        return None
    idx = c.get("dif")
    if idx is None:
        idx = {}
        for clave in c["dict"].keys():
            ks = clave.split()
            if len(ks) > 8:
                continue
            for w in set(ks):
                if len(w) > 2:
                    lst = idx.get(w)
                    if lst is None:
                        idx[w] = [clave]
                    elif len(lst) < 2000:
                        lst.append(clave)
        c["dif"] = idx
    votos = Counter()
    for w in set(contenido):
        for clave in idx.get(w, ()):
            votos[clave] += 1
    mejor, nota = None, 0.0
    for clave, n in votos.items():
        if n < 2 or n != len(contenido):
            continue
        valor = n / len(clave.split())
        if valor > nota:
            mejor, nota = clave, valor
    if not mejor:
        return None
    if verbose:
        print(f"   (recall difuso: {mejor})")
    return c["dict"].get(mejor)

def _fuera_de_dominio(words):
    """Cuenta palabras clave que no están en el vocabulario aprendido."""
    voc = cargar()["palabras"]
    return sum(1 for w in words if w not in voc and not w.isdigit() and len(w) > 2)

FUTURO = re.compile(r"\b(va a (?:ganar|ser|pasar|salir|firmar)|ganara|va a salir|sera el|sera la|quien va a|quien ganara|se puede predecir|cuando sera)\b")

def predecir(texto):
    t = sin_acentos(texto.lower())
    if FUTURO.search(t):
        return "Eso no lo puedo predecir: soy una IA pequeña y el futuro no está en mis datos. Sobre lo que ya pasó, ahí sí te puedo ayudar."
    return None

if __name__ == "__main__":
    if sys.argv[1:2] == ["decir"]:
        print(responder(" ".join(sys.argv[2:]), verbose=True))
    else:
        print(f"IA_A {VERSION} lista ('reset' borra la memoria, 'salir' termina)")
        hist = deque(maxlen=4)
        ultimas = deque(maxlen=10)
        while True:
            try: t = input("tu> ").strip()
            except EOFError: break
            if t.lower() == "salir": break
            if t.lower() == "reset": hist.clear(); ultimas.clear(); estado["oferta"] = None; reset_memoria(); print("(memoria reiniciada)"); continue
            if not t: continue
            r = responder(t, verbose=True, historial=list(hist), evitar=tuple(ultimas))
            if r is None: break
            print("IA_A>", r)
            tm = tema_de(corregir(qtok(t)))
            if tm: hist.append(tm)
            ultimas.append(r.lower().strip())
