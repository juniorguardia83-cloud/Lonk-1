# -*- coding: utf-8 -*-
"""
Comunidad 1 - Lonk-1 mejora solo con las conversaciones de la comunidad.

Flujo (todo opt-in, una sola pregunta y cero comandos despues):
  1. Al empezar el primer chat se pregunta UNA vez: "autorizar? (si/no)".
  2. Si autoriza, cada conversacion se guarda ANONIMIZABLE en local:
     lonk1/datos_comunidad/conversaciones.jsonl (los datos crudos nunca salen).
  3. Solo: cuando se juntan UMBRAL_AUTO dialogos nuevas, el chat dispara el
     envio AUTOMATICO. Dos caminos:
       - normal: abre tu navegador con el issue de GitHub ya rellenado
         (Termux usa termux-open-url). Tu unico paso es presionar Submit.
       - si exportas GITHUB_TOKEN (tu propio token con permiso de issues):
         crea los issues via API sin abrir nada. Cero interaccion.
  4. Apagarlo cuando quieras: /auto off (o `python interfaz.py auto off`).
     Borrar todo lo guardado: /borrar_datos.

Comandos (solo para control, NINGUNO es necesario para que funcione):
  /autorizar     activa el registro + envio automatico (opt-in)
  /auto on|off   enciende o apaga el envio automatico
  /datos         cuantas conversaciones hay guardadas y cuantas enviadas
  /enviar        fuerza el envio ahora mismo (sin esperar el umbral)
  /exportar      escribe un JSONL limpio para compartirlo a mano (PR, etc.)
  /borrar_datos  borra TODO el registro local sin preguntar nada
"""
import os, re, json, time, shutil, subprocess, urllib.parse, urllib.request, webbrowser

AQUI = os.path.dirname(os.path.abspath(__file__))
CARPETA = os.path.join(AQUI, 'datos_comunidad')
CONFIG = os.path.join(AQUI, 'comunidad_config.json')
LOG = os.path.join(CARPETA, 'conversaciones.jsonl')
NOMBRES_F = os.path.join(CARPETA, 'nombres_conocidos.json')

OWNER, REPO = 'juniorguardia83-cloud', 'Lonk-1'
URL_ISSUE = f'https://github.com/{OWNER}/{REPO}/issues/new'
CUERPO_MAX = 4500          # limite seguro de URL para cualquier navegador
MAX_POR_ENVIO = 60         # tope de conversaciones por issue
UMBRAL_AUTO = 10           # dialogos nuevas acumuladas antes del envio automatico

DEFAULT = {'autorizado': False, 'preguntado': False, 'enviadas': 0, 'auto': True}

def _cfg():
    try:
        with open(CONFIG, encoding='utf-8') as f:
            d = json.load(f)
    except Exception:
        d = {}
    c = dict(DEFAULT)
    c.update({k: v for k, v in d.items() if k in DEFAULT})
    return c

def _guardar_cfg(c):
    tmp = CONFIG + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(c, f)
    os.replace(tmp, CONFIG)

# ---------------- consentimiento ----------------
def autorizar():
    c = _cfg()
    c['autorizado'] = True
    c['preguntado'] = True
    _guardar_cfg(c)

def rechazar():
    c = _cfg()
    c['autorizado'] = False
    c['preguntado'] = True
    _guardar_cfg(c)

def pendiente_pregunta():
    """True solo si nunca se le pregunto al usuario (para el prompt inicial)."""
    return not _cfg()['preguntado']

def autorizado():
    return _cfg()['autorizado']

def auto_on():
    c = _cfg(); c['auto'] = True; _guardar_cfg(c)

def auto_off():
    """Apaga SOLO el envio automatico; el registro local sigue si estaba activo."""
    c = _cfg(); c['auto'] = False; _guardar_cfg(c)

def auto_texto():
    c = _cfg()
    return 'encendido' if c.get('auto', True) else 'apagado (/auto on para encender)'

# ---------------- registro local ----------------
def registrar(pregunta, respuesta, modelo=''):
    """Guarda una conversacion en local SI el usuario autorizo. Nunca falla el chat."""
    try:
        if not autorizado():
            return
        p = (pregunta or '').strip()
        r = (respuesta or '').strip()
        if not p or not r or p.startswith('/'):
            return
        os.makedirs(CARPETA, exist_ok=True)
        fila = {'fecha': time.strftime('%Y-%m-%d %H:%M'), 'modelo': modelo,
                'pregunta': p[:300], 'respuesta': r[:600]}
        nueva = json.dumps(fila, ensure_ascii=False) + '\n'
        existentes = set()
        if os.path.exists(LOG):
            with open(LOG, encoding='utf-8') as f:
                existentes = set(ln.strip() for ln in f)
        if nueva.strip() in existentes:
            return
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(nueva)
    except Exception:
        pass  # el registro jamas debe romper el chat

def contar():
    if not os.path.exists(LOG):
        return 0
    with open(LOG, encoding='utf-8') as f:
        return sum(1 for ln in f if ln.strip())

def borrar_datos():
    try:
        os.remove(LOG)
        try:
            os.remove(NOMBRES_F)
        except OSError:
            pass
        os.rmdir(CARPETA)
    except OSError:
        pass

# ---------------- anonimizacion ----------------
RE_CORREO = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+', re.I)
RE_URL = re.compile(r'(https?://|www\.)\S+', re.I)
RE_TEL = re.compile(r'(\+?51[\s-]?)?9\d{8}\b|\b0?9\d{2}[\s-]\d{3}[\s-]\d{3}\b')
RE_NOMBRE = re.compile(r'\b(me llamo|mi nombre es|me dicen|soy)\s+([a-záéíóúñü]{2,20})\b', re.I)
RE_LUGAR = re.compile(r'\b(vivo en|soy de|estoy en|vivo al)\s+([a-záéíóúñü]{3,25})\b', re.I)
RE_EDAD = re.compile(r'\btengo\s+(\d{1,2})\s+años\b', re.I)
NO_LUGAR = {'casa', 'cama', 'clase', 'colegio', 'el', 'la', 'un', 'una', 'mi', 'trabajo', 'cero', 'duda'}

def anonimizar(t, _mapa=None):
    t = RE_CORREO.sub('[correo]', t)
    t = RE_URL.sub('[url]', t)
    t = RE_TEL.sub('[telefono]', t)
    t = RE_EDAD.sub('tengo [edad] años', t)
    def _nom(m):
        w = m.group(2).lower()
        if w in ('un', 'una', 'el', 'la', 'muy', 'tu', 'grande', 'nuevo'):
            return m.group(0)
        if _mapa is not None:
            _mapa[w] = '[nombre]'
        return m.group(1) + ' [nombre]'
    t = RE_NOMBRE.sub(_nom, t)
    def _lug(m):
        if m.group(2).lower() in NO_LUGAR:
            return m.group(0)
        if _mapa is not None:
            _mapa[m.group(2).lower()] = '[lugar]'
        return m.group(1) + ' [lugar]'
    t = RE_LUGAR.sub(_lug, t)
    return t

def anonimizar_par(pregunta, respuesta):
    """Anonimiza el par completo: lo que el usuario dijo en su pregunta
    (nombre, lugar) se limpia TAMBIEN de la respuesta del modelo.
    Devuelve (pregunta_limpia, respuesta_limpia, nombres_hallados)."""
    mapa = {}
    p = anonimizar(pregunta, mapa)
    r = anonimizar(respuesta)
    for original, cambio in mapa.items():
        pat = re.compile(r'\b' + re.escape(original) + r'\b', re.I)
        r = pat.sub(cambio, r)
    return p, r, set(mapa)

# ---- nombres ya vistos en sesiones anteriores (para limpiar SIEMPRE) ----
def _nombres():
    try:
        with open(NOMBRES_F, encoding='utf-8') as f:
            return set(json.load(f))
    except Exception:
        return set()

def _guardar_nombres(nuevos):
    try:
        os.makedirs(CARPETA, exist_ok=True)
        with open(NOMBRES_F, 'w', encoding='utf-8') as f:
            json.dump(sorted(_nombres() | set(nuevos)), f)
    except Exception:
        pass

def _limpiar_nombres(t, conocidos):
    for n in conocidos:
        t = re.sub(r'\b' + re.escape(n) + r'\b', '[nombre]', t, flags=re.I)
    return t

def _cargar_pendientes(desde):
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding='utf-8') as f:
        lineas = [ln.strip() for ln in f if ln.strip()]
    return lineas[desde:desde + MAX_POR_ENVIO]

def _cuerpo(filas):
    conocidos = _nombres()
    nuevos = set()
    pares = []
    for ln in filas:
        try:
            d = json.loads(ln)
        except Exception:
            continue
        p, r, hallados = anonimizar_par(d.get('pregunta', ''), d.get('respuesta', ''))
        nuevos |= hallados
        conocidos |= hallados          # un nombre dicho antes se limpia en TODAS las filas
        p = _limpiar_nombres(p, conocidos)
        r = _limpiar_nombres(r, conocidos)
        pares.append(f'- P: {p}\n  R: {r}')
    if nuevos:
        _guardar_nombres(nuevos)
    cuerpo = ('Conversaciones anonimizadas para mejorar Lonk-1 '
              f'(generadas por comunidad.py, {len(pares)} dialogos):\n\n' + '\n'.join(pares))
    return cuerpo

def _url_issue(titulo, cuerpo):
    return URL_ISSUE + '?' + urllib.parse.urlencode(
        {'title': titulo, 'body': cuerpo}, quote_via=urllib.parse.quote, safe='')

def _partir(filas):
    """Divide lo pendiente en trozos (titulo, cuerpo) que caben en una URL."""
    cuerpo = _cuerpo(filas)
    trozos = []
    while cuerpo:
        trozos.append(cuerpo[:CUERPO_MAX])
        cuerpo = cuerpo[CUERPO_MAX:]
    n = len(trozos)
    out = []
    for i, trozo in enumerate(trozos):
        titulo = f'Datos de comunidad Lonk-1 ({len(filas)} conversaciones)'
        if n > 1:
            titulo += f' - parte {i + 1}/{n}'
        out.append((titulo, trozo))
    return out

def abrir_url(u):
    """Abre el navegador: primero Termux (termux-open-url), luego lo estandar."""
    exe = shutil.which('termux-open-url')
    if exe:
        try:
            subprocess.Popen([exe, u], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception:
            pass
    try:
        return bool(webbrowser.open(u))
    except Exception:
        return False

def _enviar_api(titulo, cuerpo, token):
    """Crea un issue via API con el token del propio usuario (GITHUB_TOKEN).
    El token NUNCA se imprime ni se guarda."""
    datos = json.dumps({'title': titulo, 'body': cuerpo}).encode('utf-8')
    req = urllib.request.Request(
        f'https://api.github.com/repos/{OWNER}/{REPO}/issues',
        data=datos, method='POST',
        headers={'Accept': 'application/vnd.github+json',
                 'Authorization': 'Bearer ' + token,
                 'Content-Type': 'application/json',
                 'User-Agent': 'lonk1-comunidad'})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status in (200, 201)

def enviar(abrir=True):
    """Anonimiza lo pendiente y lo manda al repo.
    Con GITHUB_TOKEN: via API, automatico total (sin navegador).
    Sin token: abre el issue pre-llenado; el usuario solo presiona Submit.
    Devuelve texto de estado o lista de URLs."""
    c = _cfg()
    desde = int(c.get('enviadas', 0))
    total = contar()
    if total <= desde:
        return 'No hay conversaciones nuevas que enviar (/datos para ver el estado).'
    filas = _cargar_pendientes(desde)
    if not filas:
        return 'No hay conversaciones nuevas que enviar.'
    partes = _partir(filas)
    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    if token:
        ok = 0
        for titulo, cuerpo in partes:
            try:
                if _enviar_api(titulo, cuerpo, token):
                    ok += 1
            except Exception:
                pass
        if ok == len(partes):
            c['enviadas'] = desde + len(filas)
            _guardar_cfg(c)
            return (f'envio automatico listo: {len(filas)} conversaciones en '
                    f'{ok} issue(s) creados en el repo. /datos para el estado.')
        return ('no se pudo enviar via API (token invalido o sin internet); '
                'no se perdio nada: quedan guardadas y se reintenta luego.')
    urls = [_url_issue(t, b) for t, b in partes]
    if abrir:
        for u in urls:
            abrir_url(u)
    c['enviadas'] = desde + len(filas)
    _guardar_cfg(c)
    return urls

_ultimo_auto = 0.0

def quiza_enviar():
    """Se llama despues de cada conversacion registrada. Si el usuario autorizo,
    tiene el auto encendido y ya hay UMBRAL_AUTO dialogos nuevas, dispara el
    envio solo (API con token, o navegador con el issue pre-llenado).
    Nunca lanza excepciones ni bloquea el chat."""
    global _ultimo_auto
    try:
        c = _cfg()
        if not (c.get('autorizado') and c.get('auto', True)):
            return None
        pendientes = contar() - int(c.get('enviadas', 0))
        if pendientes < UMBRAL_AUTO:
            return None
        if time.time() - _ultimo_auto < 600:  # no insistir 2 veces en 10 min
            return None
        _ultimo_auto = time.time()
        return enviar(abrir=True)
    except Exception:
        return None

def exportar(ruta=None):
    """Escribe un JSONL anonimizado (para compartir a mano via PR)."""
    if not os.path.exists(LOG):
        return None, 0
    ruta = ruta or os.path.join(CARPETA, 'para_compartir.jsonl')
    n = 0
    conocidos = _nombres()
    nuevos = set()
    with open(LOG, encoding='utf-8') as f, open(ruta, 'w', encoding='utf-8') as g:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                d = json.loads(ln)
            except Exception:
                continue
            p, r, hallados = anonimizar_par(d.get('pregunta', ''), d.get('respuesta', ''))
            nuevos |= hallados
            conocidos |= hallados
            d['pregunta'] = _limpiar_nombres(p, conocidos)
            d['respuesta'] = _limpiar_nombres(r, conocidos)
            g.write(json.dumps(d, ensure_ascii=False) + '\n')
            n += 1
    if nuevos:
        _guardar_nombres(nuevos)
    return ruta, n

def estado_texto():
    c = _cfg()
    total = contar()
    nuevo = max(0, total - int(c.get('enviadas', 0)))
    permiso = 'autorizado' if c['autorizado'] else 'NO autorizado (/autorizar para activar)'
    return f'registro: {permiso} | guardadas: {total} | sin enviar: {nuevo}'
