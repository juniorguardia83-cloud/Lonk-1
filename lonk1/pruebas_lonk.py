# -*- coding: utf-8 -*-
"""Pruebas de Lonk 1: enrutamiento correcto y respuestas de ambos modelos."""
import os, sys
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

CASOS_RESPUESTA = [
    ('cuanto es 23+45', ['68'], 'ia_a'),
    ('que es un planeta', ['cuerpo', 'estrella', 'gira'], 'ia_b'),
    ('cual es la capital de francia', ['paris'], 'ia_b'),
    ('cuanto es el 50 por ciento de 40', ['20', 'veinte'], 'ia_b'),
    ('cual es el pais mas grande del mundo', ['rusia'], 'ia_b'),
    ('quien es zeus', ['dios', 'olimpo', 'rayo'], 'ia_b'),
]

def main():
    ok = 0
    print('== enrutamiento ==')
    for t, esperado in CASOS_RUTA:
        m, razon = lonk1.clasificar(t)
        marca = 'OK ' if m == esperado else 'FALLO'
        ok += (m == esperado)
        print(f'{marca} {t!r} -> {m} ({razon})')
    print(f'enrutamiento: {ok}/{len(CASOS_RUTA)}\n')
    print('== respuestas ==')
    aciertos = 0
    for t, fragments, modelo in CASOS_RESPUESTA:
        r, nombre, _ = lonk1.responder(t)
        rlow = r.lower()
        hit = any(f.lower() in rlow for f in fragments)
        marca = 'OK ' if hit else 'REVISAR'
        aciertos += hit
        print(f'{marca} [{nombre}] {t!r} -> {r[:110]}')
    print(f'respuestas: {aciertos}/{len(CASOS_RESPUESTA)}')
    return 0 if ok == len(CASOS_RUTA) else 1

if __name__ == '__main__':
    sys.exit(main())
