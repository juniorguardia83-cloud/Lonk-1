# -*- coding: utf-8 -*-
"""
Pruebas de Lonk 1.
  - CASOS_RUTA       : frases con las que ya se probó el enrutador.
  - CASOS_RUTA_NUEVA : frases NUEVAS (no vistas al diseñar el router),
                       para comprobar que generaliza y no memorizó.
  - CASOS_RESPUESTA  : (texto, fragmentos esperados) — basta con que uno aparezca.
"""
import os, sys
try:
    import resource
except ImportError:  # Windows no tiene el modulo resource
    try:
        import psutil, types
        class _U:
            pass
        def _getrusage(_=0):
            u = _U()
            u.ru_maxrss = int(psutil.Process().memory_info().rss / 1024)
            return u
        resource = types.SimpleNamespace(getrusage=_getrusage, RUSAGE_SELF=0)
    except ImportError:
        import types
        resource = types.SimpleNamespace(getrusage=lambda _=0: type('U', (), {'ru_maxrss': 0})(), RUSAGE_SELF=0)

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import lonk1

CASOS_RUTA = [
    ('hola, como estas?', 'ia_a'),
    ('me llamo carla y tengo 14 anos', 'ia_a'),
    ('estoy triste porque perdi el autobus', 'ia_a'),
    ('cuanto es 23 mas 45', 'ia_a'),
    ('vamos a la playa el sabado', 'ia_a'),
    ('que es un planeta?', 'ia_b'),
    ('cual es la capital de mexico', 'ia_b'),
    ('quien fue simon bolivar', 'ia_b'),
    ('cuanto es ciento veinte por cinco', 'ia_a'),
    ('que moneda usa japon', 'ia_b'),
    ('hablame de la mitologia griega', 'ia_b'),
    ('gracias, hasta mañana', 'ia_a'),
    ('en que año cayo el muro de berlin', 'ia_b'),
    ('mi perro se llama rocky', 'ia_a'),
]

CASOS_RUTA_NUEVA = [
    ('tienes hambre?', 'ia_a'),
    ('como te fue hoy?', 'ia_a'),
    ('oye que es la fotosintesis', 'ia_b'),
    ('mi gato rompio mi lampara azul', 'ia_a'),
    ('que quieres hacer el sabado', 'ia_a'),
    ('cuantos huesos tiene el cuerpo humano', 'ia_b'),
    ('quien gano el mundial de 2010', 'ia_b'),
    ('estoy de mal humor por el trafico', 'ia_a'),
    ('hablame de los vikingos', 'ia_b'),
    ('hola, te presento a mi prima lupita', 'ia_a'),
    ('que significa la palabra efimero', 'ia_b'),
    ('cual es el elemento mas abundante del universo', 'ia_b'),
    ('duermes mucho o poco', 'ia_a'),
    ('dime cual es el simbolo del hierro', 'ia_b'),
    ('cuanto es el 50 por ciento de 40', 'ia_a'),
]

CASOS_RESPUESTA = [
    ('cuanto es 23+45', ['68']),
    ('que es un planeta', ['cuerpo', 'estrella', 'gira']),
    ('cual es la capital de francia', ['paris']),
    ('cuanto es el 50 por ciento de 40', ['20', 'veinte']),
    ('cual es el pais mas grande del mundo', ['rusia']),
    ('quien es zeus', ['dios', 'olimpo', 'rayo']),
    ('que es un flurbito', ['no lo se']),
    ('hablame de peru', ['sudamerica']),
    ('y cual es su capital?', ['lima']),
    ('si tengo 3 manzanas y como 1 cuantas quedan', ['2 manzanas']),
    ('cual es mi color favorito', ['no me lo has dicho', 'me dijiste']),
]

def pico_ram_mb():
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    except TypeError:
        return resource.getrusage(0).ru_maxrss // 1024

def main():
    fallos = 0
    print('== enrutamiento: casos originales ==')
    ok = 0
    for t, esperado in CASOS_RUTA:
        m, razon = lonk1.clasificar(t)
        bien = m == esperado
        ok += bien
        print(f"{'OK ' if bien else 'FALLO'} {t!r} -> {m} ({razon})")
    print(f'subtotal: {ok}/{len(CASOS_RUTA)}\n')
    if ok < len(CASOS_RUTA):
        fallos += 1

    print('== enrutamiento: frases nuevas ==')
    ok = 0
    for t, esperado in CASOS_RUTA_NUEVA:
        m, razon = lonk1.clasificar(t)
        bien = m == esperado
        ok += bien
        print(f"{'OK ' if bien else 'FALLO'} {t!r} -> {m} ({razon})")
    print(f'subtotal: {ok}/{len(CASOS_RUTA_NUEVA)}\n')
    if ok < len(CASOS_RUTA_NUEVA) - 2:
        fallos += 1

    print('== respuestas ==')
    aciertos = 0
    for t, frags in CASOS_RESPUESTA:
        r, nombre, _ = lonk1.responder(t)
        rlow = (r or '').lower()
        hit = any(f.lower() in rlow for f in frags)
        aciertos += hit
        print(f"{'OK ' if hit else 'REVISAR'} [{nombre}] {t!r} -> {r[:110]}")
    print(f'subtotal: {aciertos}/{len(CASOS_RESPUESTA)}')
    if aciertos < len(CASOS_RESPUESTA) - 1:
        fallos += 1

    print(f'\npico de RAM del proceso: {pico_ram_mb()} MB (tope: 900 MB)')
    if pico_ram_mb() > 900:
        fallos += 1
    print('RESULTADO: OK' if fallos == 0 else f'RESULTADO: {fallos} bloque(s) con fallos')
    return 0 if fallos == 0 else 1

if __name__ == '__main__':
    sys.exit(main())
