# -*- coding: utf-8 -*-
"""
Lonk 1 - el coordinador del equipo.
Recibe un texto, decide a que modelo corresponde y lo manda:
  - IA_A 11.1 kila : dialogos, charla, emociones, planes, herramientas exactas (mate)
  - IA_B 5.1 kion  : conocimiento general del mundo (espacio, historia, mitologia,
                     religion, paises, animales, empresas, agencias, IA, mate grande)
No los une ni los fusiona: los hace trabajar en equipo, cada uno en lo suyo.
"""
import os, re, sys, argparse

AQUI = os.path.dirname(os.path.abspath(__file__))

PATRONES_CONOCIMIENTO = [
    r'^(que|cual|cuales|quien|quienes|cuanto|cuantos|cuanta|cuantas|donde|cuando|como se dice|'
    r'en que año|en que ano|en que siglo|en que continente|hablame de|cuentame sobre|hblame|'
    r'define|explica que|sabes que es|que significa|por que|porque)\b',
    r'\b(planeta|estrella|galaxia|universo|sistema solar|cometa|asteroide|agujero negro|luna de|'
    r'mitologia|dios(es)? de|religion|biblia|coran|buda| hindu|'
    r'pais|capital|continente|oceano|frontera|moneda|idioma|'
    r'guerra|imperio|historia|civilizacion|invento|descubrio|revolucion|independencia|'
    r'empresa|fund(o|aron)|agencia|nasa|onu|unesco|fmi|'
    r'elemento|simbolo|numero atomico|por ciento|porciento|raiz|'
    r'mamifero|ave |reptil|anfibio|insecto|crustaceo|molusco|raza de|especie|'
    r'reino de la naturaleza|clasificacion|transformer|red neuronal|inteligencia artificial|machine learning)\b',
]
PATRONES_DIALOGO = [
    r'^(hola|holi|holis|buenas|buenos dias|buenas tardes|buenas noches|hey|ey|que tal|que onda|como estas|como estas\?|como te va|que haces|charlamos|hablamos)\b',
    r'\b(me llamo|mi nombre es|soy \w+ y|tengo \d+ anos|tengo \w+ anos|vivo en|mi (hermano|hermana|mama|papa|tio|tia|primo|prima|abuelo|abuela|perro|gato|mascota)|mi cumpleanos|me siento|estoy (triste|feliz|content|cansad|enojad|nervios|emocion)|me gusta|me encanta|me duele)\b',
    r'^(gracias|adios|chao|chau|hasta luego|te quiero|eres genial|quien eres|como te llamas|que eres)\b',
    r'\b(vamos a|ire a|voy a la|voy al|planeo|planeamos|el fin de semana|el sabado|el domingo|salgamos)\b',
]
PATRONES_MATE = re.compile(
    r'(cuanto es|cuanto da|calcula|suma|resta|multiplica|divide|resultado de)?\s*'
    r'(-?\d+([.,]\d+)?)\s*(\+|mas|-|menos|\*|x|por|/|entre|dividido)\s*(-?\d+([.,]\d+)?)', re.I)

def clasificar(texto):
    t = texto.strip().lower()
    m = PATRONES_MATE.search(t)
    if m and ('cuanto' in t or 'calcula' in t or 'suma' in t or 'resta' in t
              or 'multiplica' in t or 'divide' in t or t.startswith(m.group(0).strip())):
        return 'ia_a', 'herramienta matematica exacta de IA_A'
    for p in PATRONES_DIALOGO:
        if re.search(p, t):
            return 'ia_a', 'es charla o vida personal'
    for p in PATRONES_CONOCIMIENTO:
        if re.search(p, t):
            return 'ia_b', 'es busqueda de conocimiento'
    if t.endswith('?'):
        return 'ia_b', 'pregunta abierta -> conocimiento'
    return 'ia_a', 'conversacion general'

_ENG = {}
def responder(texto, verbose=False, temp_b=0.6):
    modelo, razon = clasificar(texto)
    if modelo == 'ia_a':
        if 'ia_a' not in _ENG:
            sys.path.insert(0, os.path.join(AQUI, 'IA_A'))
            import IA_A as ia_a
            _ENG['ia_a'] = ia_a
        eng = _ENG['ia_a']
        r = eng.responder(texto)
        nombre = 'IA_A 11.1 kila'
    else:
        if 'ia_b' not in _ENG:
            sys.path.insert(0, os.path.join(AQUI, 'IA_B'))
            import IA_B as ia_b
            _ENG['ia_b'] = ia_b
        eng = _ENG['ia_b']
        r = eng.responder(texto, temp=temp_b)
        nombre = 'IA_B 5.1 kion'
    if verbose:
        print(f'  [lonk -> {nombre} porque {razon}]')
    return r, nombre, razon

def chat():
    print('=' * 56)
    print('  LONK 1 · coordinador del equipo')
    print('  IA_A 11.1 kila (dialogos)  +  IA_B 5.1 kion (conocimiento)')
    print('=' * 56)
    print("Escribe 'salir' para terminar · 'reset' limpia la memoria de IA_A\n")
    while True:
        try:
            t = input('tu> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not t:
            continue
        if t.lower() in ('salir', 'exit', 'quit'):
            break
        if t.lower() == 'reset':
            if 'ia_a' in _ENG:
                _ENG['ia_a'].reset_memoria()
            print('(memoria de IA_A limpia)\n')
            continue
        r, nombre, _ = responder(t, verbose=True)
        print(f'lonk ({nombre})> {r}\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('modo', nargs='?', default='chat')
    ap.add_argument('texto', nargs='*')
    ap.add_argument('--temp-b', type=float, default=0.6)
    args = ap.parse_args()
    if args.modo == 'chat':
        chat()
    elif args.modo == 'decir':
        t = ' '.join(args.texto)
        r, nombre, _ = responder(t, verbose=True, temp_b=args.temp_b)
        print(f'[{nombre}] {r}')
    elif args.modo == 'clasificar':
        for t in args.texto:
            m, razon = clasificar(t)
            print(f'{t!r} -> {m} ({razon})')
    else:
        print('modos: chat | decir "texto" | clasificar "texto"')

if __name__ == '__main__':
    main()
