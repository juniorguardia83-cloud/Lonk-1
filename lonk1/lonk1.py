# -*- coding: utf-8 -*-
"""
Lonk 1 - el coordinador del equipo.
Recibe un texto, decide a qué modelo corresponde y lo manda:
  - IA_A 11.2 kila : diálogos, charla, emociones, planes, herramienta exacta (mate)
  - IA_B 5.2 kion  : conocimiento general del mundo (espacio, historia, mitología,
                     religión, países, animales, empresas, agencias, IA, mate grande)
No los une ni los fusiona: los hace trabajar en equipo, cada uno en lo suyo.
Solo hay UN modelo en memoria a la vez: al cambiar, el otro se libera de verdad.
La memoria personal de la charla (nombre, edad, lugar, gustos) sobrevive a los cambios.
"""
import os, re, sys, json, gc, argparse

AQUI = os.path.dirname(os.path.abspath(__file__))
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass
# IA_A en modo RAM bajo por defecto, para no pasar el tope (IA_A_RAM=normal lo desactiva)
os.environ.setdefault('IA_A_RAM', 'bajo')
MEMORIA_SESION = os.path.join(AQUI, 'memoria_sesion.json')

def _ruta_motor(nombre):
    """IA_A e IA_B viven junto a lonk1/ (repo) o dentro de lonk1/ (portátil)."""
    local = os.path.join(AQUI, nombre)
    return local if os.path.isdir(local) else os.path.normpath(os.path.join(AQUI, '..', nombre))

# ---------------- enrutador ----------------
RELLENOS = r"(?:(?:oye|dime|mira|a ver|perd[oó]n|hey|ey|disculpa|buenas|hola|por favor|necesito|quiero saber|sabes|podr[ií]as|me puedes decir|tu que sabes de|seg[uú]n t[uú])\s+)*"

PATRONES_CONOCIMIENTO = [
    r'^\s*' + RELLENOS + r'(que|cu[aá]l(?:es)?|qui[eé]n(?:es)?|cu[aá]nto(?:s|a|as)?|d[oó]nde|cu[aá]ndo|c[oó]mo se dice|en que (a[nñ]o|siglo|continente|parte)|define|explica(?:me)? (?:que|qu[eé])|sabes (?:que|qu[eé]) es|que (?:significa|quiere decir)|por (?:que|qu[eé])|hablame de|cuentame (?:de|sobre|que)|hblame)\b',
    r'\b(planeta|estrella|galaxia|universo|sistema solar|cometa|asteroide|agujero negro|luna de|'
    r'fotos[ií]ntesis|[aá]tomo|celula|gravedad|evoluci[oó]n|adn|dna|qu[ií]mica|biolog[ií]a|f[ií]sica|astronom[ií]a|geograf[ií]a|volc[aá]n|terremoto|ecosistema|dinosaurio|algoritmo|internet|'
    r'mitolog[ií]a|dios(es)? de|religi[oó]n|biblia|cor[aá]n|buda|hind[uú]|'
    r'pa[ií]s(?:es)?|capital|continente|oc[eé]ano|frontera|moneda|idioma|bandera|'
    r'guerra|imperio|historia|civilizaci[oó]n|invento|descubri[oó]|revoluci[oó]n|independencia|vikingos|farao[nó]n|'
    r'empresa|fund(o|aron)|agencia|nasa|onu|unesco|fmi|ceo|'
    r'elemento|s[ií]mbolo|n[uú]mero at[oó]mico|por ciento|porciento|ra[ií]z cuadrada|'
    r'mam[ií]fero|ave |reptil|anfibio|insecto|crust[aá]ceo|molusco|raza de|especie|vertebrado|'
    r'reino de la naturaleza|clasificaci[oó]n|transformer|red neuronal|inteligencia artificial|machine learning|ia generativa)\b',
]
PATRONES_DIALOGO = [
    r'\b(qu[eé] (opinas|piensas|me recomiendas|me aconsejas)|recomi[eé]ndame|aconsejame|ay[uú]dame|me ayudas)\b',
    r'\b(mi|mis) (\w+ )?favorit[oa]s?\b|\bmi (tarea|trabajo|examen|profesora?)\b',
    r'\btengo \d+ \w+ y\b',
    r'^\s*(hola|holi|holis|holaa+|buenas|buenos d[ií]as|buenas tardes|buenas noches|hey|ey|que tal|que onda|como estas|c[oó]mo est[aá]s|como te va|que haces|charlamos|hablamos|que tal tu d[ií]a)\b',
    r'\b(me llamo|mi nombre es|me dicen|soy \w+ y|tengo \d+ a[nñ]os|vivo en|soy de|mi (hermano|hermana|mam[aá]|pap[aá]|t[ií]o|t[ií]a|primo|prima|abuelo|abuela|gato|gata|perro|perra|mascota|conejo)|mi cumplea[nñ]os|me siento|me duele|me gusta|me encanta|amo)\b',
    r'\b(estoy|me siento|me encuentro) ?(triste|feliz|content[oa]|cansad[oa]|enojad[oa]|nervios[oa]|emocionad[oa]|estresad[oa]|aburrid[oa]|mal|fatal|genial|de (buen|mal) humor)\b',
    r'\b(tienes|tenes|ten[eé]is)\s+(hambre|sue[nñ]o|sed|fr[ií]o|calor|miedo)\b',
    r'\b(como te fue|c[oó]mo te fue|como amaneciste|como va todo|como te sientes|como estuvo tu d[ií]a|que hiciste hoy)\b',
    r'\b(que quieres|que hacemos|que te gustaria|que podriamos|que planes?|que se te antoja)\b.*\b(s[aá]bado|domingo|ma[nñ]ana|hoy|tarde|noche|fin de semana|el finde|lunes|martes|mi[eé]rcoles|jueves|viernes)\b',
    r'^(gracias|adi[oó]s|chao|chau|hasta luego|te quiero|eres genial|qui[eé]n eres|c[oó]mo te llamas|que eres|c[uú]entame un chiste|dame un dato|una adivinanza)\b',
    r'\b(vamos a|ire a|voy a la|voy al|planeo|planeamos|el fin de semana|el s[aá]bado|el domingo|salgamos|me invitaron)\b',
]
PATRONES_MATE = re.compile(
    r'(cuanto es|cuanto da|calcula|suma|resta|multiplica|divide|resultado de)?\s*'
    r'(-?\d+([.,]\d+)?)\s*(\+|mas|-|menos|\*|x|por|/|entre|dividido)\s*(-?\d+([.,]\d+)?)', re.I)
MATE_PALABRAS = re.compile(
    r'\b(cuanto es|cuanto da|suma|resta|multiplica|divide|resultado de)\b.*\b'
    r'(cero|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|quince|'
    r'dieciseis|diecisiete|dieciocho|diecinueve|veinte|treinta|cuarenta|cincuenta|sesenta|setenta|'
    r'ochenta|noventa|ciento|doscientos|trescientos|cuatrocientos|quinientos|seiscientos|setecientos|'
    r'ochocientos|novecientos|mil)\b.*\b(mas|menos|por|entre)\b', re.I)

def clasificar(texto):
    t = texto.strip().lower()
    m_pct = re.search(r'(\d+(?:[.,]\d+)?)\s*(?:%|por ciento|porciento)\s*(?:de|del)\s*(\d+(?:[.,]\d+)?)', t)
    if m_pct:
        return 'ia_a', 'herramienta matemática exacta'
    m = PATRONES_MATE.search(t)
    if m and ('cuanto' in t or 'calcula' in t or 'suma' in t or 'resta' in t
              or 'multiplica' in t or 'divide' in t or t.startswith(m.group(0).strip())):
        return 'ia_a', 'herramienta matemática exacta'
    if MATE_PALABRAS.search(t):
        return 'ia_a', 'herramienta matemática exacta'
    if re.search(r'\b(hablame|cuentame|explicame|dime|ensename)\s+(algo\s+)?(de|del|sobre|acerca de)\s+\w+', t) \
            and re.search(r'\b(rio|planeta|estrella|capital|pais|continente|oceano|mar|monta[nñ]a|elemento|[aá]tomo|dios|diosa|mitolog[ií]a|imperio|guerra|revoluci[oó]n|rey|reina|fara[oó]n|dinast[ií]a|universo|galaxia|dinosaurio|volc[aá]n|desierto|selva|espacio|qu[ií]mica)\b', t):
        return 'ia_b', 'es búsqueda de conocimiento'
    for p in PATRONES_DIALOGO:
        if re.search(p, t, re.I):
            return 'ia_a', 'es charla o vida personal'
    for p in PATRONES_CONOCIMIENTO:
        if re.search(p, t, re.I):
            return 'ia_b', 'es búsqueda de conocimiento'
    if t.rstrip().endswith('?') or t.rstrip().endswith('¿'):
        return 'ia_b', 'pregunta abierta -> conocimiento'
    return 'ia_a', 'conversación general'

# ---------------- carga exclusiva: un modelo a la vez ----------------
_ENG = {}
_ACTUAL = None

def _descargar_actual():
    """Suelta de verdad el motor en memoria: caches + módulo + gc."""
    global _ACTUAL
    for k in list(_ENG):
        eng = _ENG.pop(k)
        lib = getattr(eng, 'liberar', None)
        if lib:
            try: lib()
            except Exception: pass
        sys.modules.pop('IA_A', None)
        sys.modules.pop('IA_B', None)
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception:
        pass
    _ACTUAL = None

def _guardar_memoria():
    eng = _ENG.get('ia_a')
    if eng is not None and hasattr(eng, 'guardar_memoria'):
        try: eng.guardar_memoria(MEMORIA_SESION)
        except Exception: pass

def _cargar(modelo):
    """Carga el modelo pedido; si hay otro en RAM, lo libera primero (pico de RAM controlado)."""
    global _ACTUAL
    if _ACTUAL == modelo and modelo in _ENG:
        return _ENG[modelo]
    _guardar_memoria()
    _descargar_actual()
    sys.path.insert(0, _ruta_motor('IA_A' if modelo == 'ia_a' else 'IA_B'))
    eng = __import__('IA_A' if modelo == 'ia_a' else 'IA_B')
    _ENG[modelo] = eng
    if modelo == 'ia_a' and hasattr(eng, 'restaurar_memoria') and os.path.exists(MEMORIA_SESION):
        try: eng.restaurar_memoria(MEMORIA_SESION)
        except Exception: pass
    _ACTUAL = modelo
    return eng

def memoria_activa():
    return _ACTUAL

# ---------------- continuidad de tema ----------------
_TEMA = None
RE_TEMA = re.compile(r'^(?:oye |dime )?(?:h[aá]blame (?:de|sobre)|cu[eé]ntame (?:de|sobre)|qu[eé] es|qui[eé]n (?:es|fue))\s+(.+?)[?.! ]*$', re.I)
RE_CORTA = re.compile(r'^(?:y )?(cu[aá]nto (?:mide|pesa|vive|dura)|d[oó]nde vive|cu[aá]ndo (?:vivi[oó]|naci[oó]|muri[oó]))[?.! ]*$', re.I)

def con_contexto(texto):
    """Completa preguntas de seguimiento ("y su capital?") con el ultimo tema."""
    global _TEMA
    t = texto.strip()
    m = RE_TEMA.match(t)
    if m and not re.search(r'\bsu\b', m.group(1)):
        _TEMA = m.group(1)
        return texto
    if not _TEMA:
        return texto
    base = t.strip('¿?.! ')
    corta = RE_CORTA.match(base)
    if corta:
        return f'{corta.group(1)} {_TEMA}'
    sin_y = re.sub(r'^y\s+', '', base, flags=re.I)
    pos = re.search(r'\bsu (\w+)', sin_y, re.I)
    if pos:
        _p = pos.group(1).lower()
        _fem = {"capital", "ciudad", "region", "provincia", "poblacion", "superficie", "area", "altura", "longitud", "latitud", "moneda", "religion", "mitologia", "historia", "cultura", "economia", "geografia", "astronomia", "biologia", "quimica", "fisica", "atmosfera", "galaxia", "estrella", "planeta"}
        art = 'la' if (_p in _fem or _p.endswith(('a', 'ion', 'ión', 'dad'))) else 'el'
        return sin_y[:pos.start()] + f'{art} {pos.group(1)} de {_TEMA}' + sin_y[pos.end():]
    if sin_y != base and re.match(r'(por qu[eé]|c[oó]mo|cu[aá]ndo|d[oó]nde|para qu[eé])\b', sin_y, re.I):
        return f'{sin_y} {_TEMA}'
    return texto

def responder_1(texto, temp_b=0.5):
    """Responde solo con el texto (la interfaz no anuncia modelos)."""
    texto = con_contexto(texto)
    modelo, _ = clasificar(texto)
    eng = _cargar(modelo)
    if modelo == 'ia_a':
        r = eng.responder(texto)
        _guardar_memoria()
    else:
        r = eng.responder(texto, temp=temp_b)
    return r

def responder(texto, verbose=False, temp_b=0.5):
    """Responde y reporta qué modelo atendió (para pruebas)."""
    texto = con_contexto(texto)
    modelo, razon = clasificar(texto)
    eng = _cargar(modelo)
    if modelo == 'ia_a':
        r = eng.responder(texto)
        _guardar_memoria()
        nombre = 'IA_A 11.2 kila'
    else:
        r = eng.responder(texto, temp=temp_b)
        nombre = 'IA_B 5.2 kion'
    if verbose:
        print(f'  [lonk -> {nombre} porque {razon}]')
    return r, nombre, razon

def reset():
    """Borra la memoria personal guardada y la del motor activo."""
    global _TEMA
    _TEMA = None
    try: os.remove(MEMORIA_SESION)
    except OSError: pass
    eng = _ENG.get('ia_a')
    if eng is not None and hasattr(eng, 'reset_memoria'):
        try: eng.reset_memoria()
        except Exception: pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('modo', nargs='?', default='chat')
    ap.add_argument('texto', nargs='*')
    ap.add_argument('--temp-b', type=float, default=0.5)
    args = ap.parse_args()
    if args.modo == 'chat':
        from interfaz import chat
        chat()
    elif args.modo == 'decir':
        print(responder_1(' '.join(args.texto), temp_b=args.temp_b))
    elif args.modo == 'clasificar':
        for t in args.texto:
            m, razon = clasificar(t)
            print(f'{t!r} -> {m} ({razon})')
    else:
        print('modos: chat | decir "texto" | clasificar "texto"')

if __name__ == '__main__':
    main()
