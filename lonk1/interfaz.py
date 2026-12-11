# -*- coding: utf-8 -*-
"""
Lonk 1 - interfaz de terminal (ANSI puro, sin dependencias).
Funciona en cualquier terminal: Termux, bash, zsh, Windows Terminal...
Comandos interactivos: /ayuda /modelos /pruebas /clasificar /reset /salir
"""
import os, re, sys, time, shutil, threading, itertools

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)

TTY = sys.stdout.isatty() and os.environ.get('TERM', '') != 'dumb' and not os.environ.get('NO_COLOR')
if os.environ.get('FORCE_COLOR'):
    TTY = True

def c(code, s):
    return f'\033[{code}m{s}\033[0m' if TTY else str(s)

CYAN, VERDE, AMAR, MAGENTA, ROJO, GRIS = '96', '92', '93', '95', '91', '90'

def grad(lineas, ini=51, fin=213):
    out = []
    n = max(1, len(lineas) - 1)
    for i, ln in enumerate(lineas):
        col = int(ini + (fin - ini) * i / n)
        out.append(c(f'{col};1', ln) if TTY else ln)
    return out

ARTE = r"""
 ██╗      ██████╗ ███╗   ██╗██╗  ██╗     ██████╗
 ██║     ██╔═══██╗████╗  ██║██║ ██╔╝    ██╔════╝
 ██║     ██║   ██║██╔██╗ ██║█████╔╝     ██║  ███╗
 ██║     ██║   ██║██║╚██╗██║██╔═██╗     ██║   ██║
 ███████╗╚██████╔╝██║ ╚████║██║  ██╗    ╚██████╔╝
 ╚══════╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝     ╚═════╝
""".strip('\n').split('\n')

INFO = [
    '  el coordinador de tu equipo de IA',
    '  IA_A 11.1 kila · diálogos y herramientas',
    '  IA_B 5.1 kion · conocimiento del mundo',
]

def banner():
    ancho = shutil.get_terminal_size((60, 20)).columns
    print()
    for ln in grad(ARTE):
        print('  ' + ln)
    for i, ln in enumerate(INFO):
        col = (CYAN, VERDE, MAGENTA)[i]
        print('  ' + c(col, ln))
    linea = '─' * min(ancho - 4, 62)
    print('  ' + (c(GRIS, linea) if TTY else linea))
    print('  ' + c(GRIS, "/ayuda comandos · /pruebas batería · /salir terminar"))
    print()

class Spinner:
    FR = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'
    def __init__(self, msg='pensando'):
        self.msg, self.stop, self.hilo = msg, threading.Event(), None
    def _girar(self):
        for f in itertools.cycle(self.FR):
            if self.stop.is_set(): break
            if TTY:
                sys.stdout.write(f'\r  {c(MAGENTA, f)} {c(GRIS, self.msg + "…")} ')
                sys.stdout.flush()
            time.sleep(0.09)
        if TTY:
            sys.stdout.write('\r' + ' ' * (len(self.msg) + 8) + '\r')
            sys.stdout.flush()
    def __enter__(self):
        if TTY:
            self.hilo = threading.Thread(target=self._girar, daemon=True)
            self.hilo.start()
        return self
    def __exit__(self, *a):
        self.stop.set()
        if self.hilo: self.hilo.join()

_ENG = {}
def responder(texto, temp_b=0.6):
    import lonk1
    modelo, razon = lonk1.clasificar(texto)
    if modelo == 'ia_a':
        if 'ia_a' not in _ENG:
            sys.path.insert(0, os.path.join(AQUI, 'IA_A'))
            import IA_A
            _ENG['ia_a'] = IA_A
        eng, nombre = _ENG['ia_a'], 'IA_A 11.1 kila'
        col = CYAN
    else:
        if 'ia_b' not in _ENG:
            sys.path.insert(0, os.path.join(AQUI, 'IA_B'))
            import IA_B
            _ENG['ia_b'] = IA_B
        eng, nombre = _ENG['ia_b'], 'IA_B 5.1 kion'
        col = MAGENTA
    with Spinner('lonk consulta a ' + nombre):
        t0 = time.time()
        r = eng.responder(texto, temp=temp_b) if modelo == 'ia_b' else eng.responder(texto)
        dt = time.time() - t0
    return r, nombre, col, razon, dt

def modelos():
    print()
    print('  ' + c('1;96', 'Lonk 1') + c(GRIS, ' — hace trabajar en equipo a:'))
    print('  ' + c(CYAN, '● IA_A 11.1 kila') + c(GRIS, '   transformer 60.2M · diálogos, memoria, mate exacta'))
    print('  ' + c(MAGENTA, '● IA_B 5.1 kion') + c(GRIS, '   transformer 30.7M · espacio, historia, países, ciencia'))
    print()

def ayudas():
    print()
    for cmd, txt in [('/ayuda', 'muestra esta ayuda'), ('/modelos', 'ficha del equipo'),
                     ('/pruebas', 'corre la batería de pruebas'), ('/clasificar <texto>', 'dice a qué modelo iría'),
                     ('/reset', 'limpia la memoria personal de IA_A'), ('/salir', 'termina')]:
        print('  ' + c(AMAR, f'{cmd:<22}') + c(GRIS, txt))
    print('  ' + c(GRIS, 'cualquier otro texto se convierte en chat con el equipo'))
    print()

def pruebas():
    import lonk1
    from pruebas_lonk import CASOS_RUTA, CASOS_RESPUESTA
    print()
    print('  ' + c('1;93', '── batería de pruebas ──'))
    ok = 0
    for t, esperado in CASOS_RUTA:
        m, razon = lonk1.clasificar(t)
        bien = m == esperado
        ok += bien
        marca = c(VERDE, '✓') if bien else c(ROJO, '✗')
        esper = c(CYAN, 'ia_a') if esperado == 'ia_a' else c(MAGENTA, 'ia_b')
        print(f'  {marca} {t[:44]!r:46} -> {esper}')
    print(f'  enrutamiento: {c(VERDE if ok == len(CASOS_RUTA) else AMAR, f"{ok}/{len(CASOS_RUTA)}")}')
    ac = 0
    for t, frags, mod in CASOS_RESPUESTA:
        r, nombre, col, _, _ = responder(t)
        rlow = (r or '').lower()
        hit = any(f.lower() in rlow for f in frags)
        ac += hit
        marca = c(VERDE, '✓') if hit else c(AMAR, '?')
        print(f'  {marca} [{nombre}] {t[:40]}')
        print(f'    {c(GRIS, "→")} {str(r)[:100]}')
    print(f'  respuestas: {c(VERDE if ac == len(CASOS_RESPUESTA) else AMAR, f"{ac}/{len(CASOS_RESPUESTA)}")}')
    print()

def chat():
    banner()
    while True:
        try:
            t = input(c(CYAN, '  tú') + c(GRIS, ' › ') if TTY else 'tu> ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not t: continue
        bajo = t.lower()
        if bajo in ('/salir', 'salir', 'exit', 'quit'): break
        if bajo == '/ayuda': ayudas(); continue
        if bajo == '/modelos': modelos(); continue
        if bajo == '/pruebas': pruebas(); continue
        if bajo.startswith('/clasificar'):
            import lonk1
            q = t[len('/clasificar'):].strip()
            if q:
                m, razon = lonk1.clasificar(q)
                col = CYAN if m == 'ia_a' else MAGENTA
                print(f'  {c(GRIS, "→")} {c(col, m)} {c(GRIS, "(" + razon + ")")}')
            print()
            continue
        if bajo == '/reset':
            if 'ia_a' in _ENG:
                _ENG['ia_a'].reset_memoria()
            print('  ' + c(GRIS, '(memoria de IA_A limpia)')); print(); continue
        r, nombre, col, razon, dt = responder(t)
        print(f'  {c(col, "● " + nombre)} {c(GRIS, f"· {razon} · {dt:.1f}s")}')
        print(f'  {r}')
        print()

def main():
    args = sys.argv[1:]
    if not args or args[0] == 'chat':
        chat()
    elif args[0] == 'decir':
        t = ' '.join(args[1:])
        r, nombre, col, razon, _ = responder(t)
        print(f'{c(col, nombre)}: {r}')
    elif args[0] == 'pruebas':
        banner()
        pruebas()
    elif args[0] == 'clasificar':
        import lonk1
        for t in args[1:]:
            m, razon = lonk1.clasificar(t)
            print(f'{t!r} -> {m} ({razon})')
    else:
        print('modos: chat | decir "texto" | pruebas | clasificar "texto"')

if __name__ == '__main__':
    main()
