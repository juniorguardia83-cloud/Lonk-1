# -*- coding: utf-8 -*-
"""
Comunidad: si el usuario acepta al iniciar el chat, sus conversaciones se envian
solas como Issues de este repositorio, para entrenar modelos nuevos.

El token va en clave.py y es publico para quien lea el codigo. Por eso debe
tener unicamente permiso "Issues" sobre este repo.
"""
import os, re, json, time, urllib.request

AQUI = os.path.dirname(os.path.abspath(__file__))
PENDIENTES = os.path.join(AQUI, 'datos_comunidad', 'pendientes.jsonl')
URLS = ('https://api.github.com/repos/juniorguardia83-cloud/Lonk-1/issues',)
CADA = 5       # envia cada 5 respuestas (y al salir)
POR_ISSUE = 20

AVISO = (
    'AVISO: si aceptas, lo que escribas en este chat y las respuestas de LONK 1',
    'se enviaran SOLAS al repositorio publico del proyecto en GitHub, para',
    'entrenar modelos. CUALQUIERA podra leerlas, incluidos nombres y apellidos.',
    'No escribas datos privados tuyos ni de otras personas.',
)

_acepto = False
_nuevas = 0

def _token():
    try:
        from clave import TOKEN
        t = TOKEN.strip()
    except Exception:
        return ''
    if not t:
        return ''
    return t if t.startswith('github_pat_') else 'github_pat_' + t

def activo():
    return bool(_token())

def preguntar():
    """Se llama al iniciar cada chat. Solo un 'si' claro activa el envio."""
    global _acepto
    _acepto = False
    if not activo():
        return False
    print()
    for linea in AVISO:
        print('  ' + linea)
    try:
        r = input('  ¿Aceptas? (si/no): ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        r = 'no'
    _acepto = r in ('si', 'sí', 's')
    print('  ' + ('Gracias. Se enviaran solas.' if _acepto else 'Nada se guardara ni se enviara.'))
    print()
    if _acepto:
        enviar()  # lo que quedo pendiente de la vez anterior
    return _acepto

# Se ocultan estos datos; los nombres se dejan (el aviso lo dice).
FILTROS = (
    (re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+'), '[correo]'),
    (re.compile(r'(https?://|www\.)\S+', re.I), '[enlace]'),
    (re.compile(r'\b(github_pat_|ghp_|sk-)[\w-]+'), '[token]'),
    (re.compile(r'\b(contraseña|clave|password|pin)\b(\s+[^\n]{0,30}?)?(\s+es\s+|\s*[:=]\s*)\S+', re.I), r'\1 [oculta]'),
    (re.compile(r'\b(calle|avenida|avda|av|jir[oó]n|jr|pasaje|psje|pje|urbanizaci[oó]n|urb|manzana|mz)\b\.?\s'
                r'[^,;!?\n]{0,50}?\b(\d+|lote\s*\w+)\b', re.I), '[direccion]'),
    (re.compile(r'\b(me llamo|mi nombre es|mi apellido es|mis apellidos son)\s+'
                r'[a-záéíóúñü]{2,30}(?:\s+[a-záéíóúñü]{2,30})?', re.I), r'\1 [nombre]'),
    (re.compile(r'\b\d{8}[A-Za-z]\b'), '[documento]'),
    (re.compile(r'\b[XYZxyz]\d{7}[A-Za-z]\b'), '[documento]'),
    (re.compile(r'\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b'), '[iban]'),
    (re.compile(r'(?<!\d)(\+?\d[\s-]?){6,18}\d(?!\d)'), '[numero]'),
)

def limpiar(t):
    for patron, cambio in FILTROS:
        t = patron.sub(cambio, t)
    return t.replace('```', "'''")

def _leer():
    try:
        with open(PENDIENTES, encoding='utf-8') as f:
            return [l for l in f.read().split('\n') if l.strip()]
    except OSError:
        return []

def registrar(pregunta, respuesta, modelo=''):
    global _nuevas
    if not _acepto or not pregunta or not respuesta:
        return
    try:
        os.makedirs(os.path.dirname(PENDIENTES), exist_ok=True)
        fila = {'modelo': modelo, 'pregunta': limpiar(pregunta[:300]),
                'respuesta': limpiar(str(respuesta)[:600])}
        with open(PENDIENTES, 'a', encoding='utf-8') as f:
            f.write(json.dumps(fila, ensure_ascii=False) + '\n')
        _nuevas += 1
        if _nuevas >= CADA:
            enviar()
    except Exception:
        pass  # guardar o enviar nunca debe romper el chat

def _publicar(token, datos):
    """True solo si GitHub confirmo que creo el Issue."""
    for url in URLS:
        req = urllib.request.Request(url, data=json.dumps(datos).encode(), method='POST',
                                     headers={'Accept': 'application/vnd.github+json',
                                              'Content-Type': 'application/json',
                                              'Authorization': 'Bearer ' + token,
                                              'User-Agent': 'lonk1'})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                if r.status == 201:
                    return True
        except Exception:
            pass
    return False

def enviar():
    """Manda lo pendiente. Solo borra lo que GitHub confirmo como recibido."""
    global _nuevas
    _nuevas = 0
    if not _acepto:
        return 0
    token, filas, enviadas = _token(), _leer(), 0
    while filas and token:
        lote = filas[:POR_ISSUE]
        datos = {'title': f'[datos] {len(lote)} conversaciones {time.strftime("%Y-%m-%d %H:%M")}',
                 'body': '```jsonl\n' + '\n'.join(lote) + '\n```'}
        if not _publicar(token, datos):
            break  # sin internet o token vencido: se reintenta despues
        filas, enviadas = filas[len(lote):], enviadas + len(lote)
        with open(PENDIENTES, 'w', encoding='utf-8') as f:
            f.write(''.join(l + '\n' for l in filas))
    return enviadas
