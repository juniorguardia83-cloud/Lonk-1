# -*- coding: utf-8 -*-
"""
Charlas autorizadas para entrenamiento futuro.
- Al iniciar la sesion se pregunta si/no. Solo con "si" se guarda la charla.
- Antes de guardar se borran DNI, direcciones y numeros de tarjeta.
- La subida al repo usa el token de la variable de entorno GITHUB_TOKEN.
  El token NUNCA se escribe en archivos ni en el codigo.
"""
import os, re, json, base64, datetime, urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
RUTA_CHARLAS = os.path.join(AQUI, 'charlas_autorizadas.jsonl')

REPO = os.environ.get('LONK_REPO', 'juniorguardia83-cloud/Lonk-1')
RAMA = os.environ.get('LONK_RAMAS', 'vibe/lonk1-e53559')
DESTINO = 'datasets/charlas'

# ---------------- filtros de datos sensibles ----------------
_RE_DNI = re.compile(r'\b\d{8}[A-HJ-NP-TV-Z]\b', re.I)
_RE_NIE = re.compile(r'\b[XYZ]\d{7}[A-HJ-NP-TV-Z]\b', re.I)
_RE_TARJETA = re.compile(r'\b(?:\d[ -]?){12,18}\d\b')
_RE_DIR = re.compile(
    r'\b(calle|c/|avenida|avda|av\.|plaza|carrera|paseo|camino|jiron|jr\.)\s'
    r'[^,;.]{0,40}?\s(n[ºo.]?\s*\d+|\d{1,5})\b', re.I)
_CENSURA = '[dato protegido]'

def limpiar(texto):
    if not texto:
        return texto
    t = _RE_DNI.sub(_CENSURA, texto)
    t = _RE_NIE.sub(_CENSURA, t)
    t = _RE_TARJETA.sub(_CENSURA, t)
    t = _RE_DIR.sub(_CENSURA, t)
    return t

# ---------------- consentimiento ----------------
def preguntar_consentimiento():
    print()
    print('  ¿Autorizas que lo que hables en esta sesion se guarde y se suba')
    print('  al repo para entrenar a Lonk 1 en el futuro?')
    print('  Siempre se borran DNI, direcciones y numeros de tarjeta.')
    try:
        r = input('  autorizar (si/no) > ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        r = 'no'
    return r in ('si', 'sí', 's', 'yes', 'y')

# ---------------- guardado local ----------------
def guardar(pregunta, respuesta):
    registro = {
        'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
        'pregunta': limpiar(pregunta),
        'respuesta': limpiar(respuesta),
    }
    with open(RUTA_CHARLAS, 'a', encoding='utf-8') as f:
        f.write(json.dumps(registro, ensure_ascii=False) + '\n')

def pendientes():
    if not os.path.exists(RUTA_CHARLAS):
        return 0
    n = 0
    with open(RUTA_CHARLAS, encoding='utf-8') as f:
        for linea in f:
            if linea.strip():
                n += 1
    return n

# ---------------- subida al repo ----------------
def subir():
    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('LONK_TOKEN')
    if not token:
        return False, 'falta la variable de entorno GITHUB_TOKEN (nunca se pide ni se guarda en archivos)'
    n = pendientes()
    if n == 0:
        return False, 'no hay charlas autorizadas pendientes'
    with open(RUTA_CHARLAS, encoding='utf-8') as f:
        contenido = f.read()
    marca = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    ruta = f'{DESTINO}/charlas_{marca}.jsonl'
    url = f'https://api.github.com/repos/{REPO}/contents/{ruta}'
    cuerpo = json.dumps({
        'message': 'charlas autorizadas para entrenamiento futuro (datos sensibles filtrados)',
        'content': base64.b64encode(contenido.encode('utf-8')).decode('ascii'),
        'branch': RAMA,
    }).encode('utf-8')
    req = urllib.request.Request(url, data=cuerpo, method='PUT', headers={
        'Authorization': f'Bearer {token}',
        'Accept': 'application/vnd.github+json',
        'User-Agent': 'lonk1-subida-charlas',
    })
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception as e:
        return False, f'error al subir: {e}'
    with open(RUTA_CHARLAS, 'w', encoding='utf-8') as f:
        pass
    return True, f'{n} charlas subidas a {REPO} en {ruta} (rama {RAMA})'

def cerrar(autorizada):
    """Intento de subida al terminar la sesion; si no hay token, avisa como subir."""
    if not autorizada:
        return
    if pendientes() == 0:
        return
    ok, msg = subir()
    if ok:
        print('  ' + msg)
    else:
        print('  charlas guardadas en local, sin subir: ' + msg)
        print('  para subirlas despues: exporta GITHUB_TOKEN y ejecuta "python interfaz.py subir"')
