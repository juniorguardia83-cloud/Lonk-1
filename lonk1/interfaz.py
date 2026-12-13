# -*- coding: utf-8 -*-
"""
Lonk 1 - interfaz de terminal (ANSI puro, sin dependencias).
Funciona en cualquier terminal: Termux, bash, zsh, Windows Terminal...
Comandos interactivos: /ayuda /pruebas /clasificar /reset /actualizar /salir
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
 ██╗      ██████╗ ███╗   ██╗██╗  ██╗
 ██║     ██╔═══██╗████╗  ██║██║ ██╔╝
 ██║     ██║   ██║██╔██╗ ██║█████╔╝
 ██║     ██║   ██║██║╚██╗██║██╔═██╗
 ███████╗╚██████╔╝██║ ╚████║██║  ██╗
 ╚══════╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝
""".strip('\n').split('\n')

UNO = r"""
 ██╗
███║
╚██║
 ██║
 ██║
 ╚═╝
""".strip('\n').split('\n')

DELFIN = r"""
             ████╗
             ╚█████╗
          ████████████╗
       █████████████████╗
     ████████████████████╗
    ██████████████████•████╗
   ████████████████████████║
   ██████║══════██████████████╗
  █████║═╝      █████║════████║
  ████║╝        ╚═███║    ╚═══╝
  ███║╝           ╚██║
  ███║             ╚═╝
███████╗
███║███║
██║╝╚██║
╚═╝  ╚═╝
""".strip('\n').split('\n')

INFO = [
    '  tu equipo de IA en un solo chat',
    '  escribe y lonk decide quién te responde',
]

def banner():
    ancho = shutil.get_terminal_size((60, 20)).columns
    print()
    largo = max(map(len, ARTE))
    ancho_delfin = max(map(len, DELFIN))
    nombre = [ln.ljust(largo) for ln in ARTE] + [' ' + ln.center(largo - 1) for ln in UNO]
    if ancho >= largo + ancho_delfin + 4:      # cabe: delfin al lado
        alto = max(len(nombre), len(DELFIN))
        izq = nombre + [' ' * largo] * (alto - len(nombre))
        der = DELFIN + [''] * (alto - len(DELFIN))
        lineas = [a + '  ' + b for a, b in zip(izq, der)]
    else:                                       # pantalla angosta: delfin arriba
        margen = ' ' * ((largo - ancho_delfin) // 2)
        lineas = [margen + ln for ln in DELFIN] + nombre
    for ln in grad([x.rstrip() for x in lineas]):
        print('  ' + ln)
    for i, ln in enumerate(INFO):
        print('  ' + c(CYAN if i == 0 else GRIS, ln))
    linea = '─' * min(ancho - 4, 58)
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

def responder(texto, temp_b=0.5):
    import lonk1
    modelo, _ = lonk1.clasificar(texto)
    with Spinner('pensando'):
        t0 = time.time()
        r = lonk1.responder_1(texto, temp_b=temp_b)
        dt = time.time() - t0
    return r, dt

def ayudas():
    print()
    for cmd, txt in [('/ayuda', 'muestra esta ayuda'),
                     ('/pruebas', 'corre la batería de pruebas'), ('/clasificar <texto>', 'a dónde iría tu texto'),
                     ('/reset', 'borra lo que recuerde de la charla'),
                     ('/actualizar', 'busca una version nueva en el repo'),
                     ('/salir', 'termina')]:
        print('  ' + c(AMAR, f'{cmd:<22}') + c(GRIS, txt))
    print('  ' + c(GRIS, 'cualquier otro texto se convierte en chat'))
    print()

def pruebas():
    import lonk1
    from pruebas_lonk import CASOS_RUTA, CASOS_RUTA_NUEVA, CASOS_RESPUESTA
    print()
    print('  ' + c('1;93', '── batería de pruebas ──'))
    ok = 0
    for t, esperado in CASOS_RUTA + CASOS_RUTA_NUEVA:
        m, _ = lonk1.clasificar(t)
        bien = m == esperado
        ok += bien
        marca = c(VERDE, '✓') if bien else c(ROJO, '✗')
        esper = c(CYAN, 'charla') if esperado == 'ia_a' else c(MAGENTA, 'conocimiento')
        print(f'  {marca} {t[:44]!r:46} -> {esper}')
    total = len(CASOS_RUTA) + len(CASOS_RUTA_NUEVA)
    print(f'  enrutamiento: {c(VERDE if ok == total else AMAR, f"{ok}/{total}")}')
    ac = 0
    for t, frags in CASOS_RESPUESTA:
        with Spinner('probando'):
            r = lonk1.responder_1(t)
        rlow = (r or '').lower()
        hit = any(f.lower() in rlow for f in frags)
        ac += hit
        marca = c(VERDE, '✓') if hit else c(AMAR, '?')
        print(f'  {marca} {t[:44]}')
        print(f'    {c(GRIS, "→")} {str(r)[:100]}')
    print(f'  respuestas: {c(VERDE if ac == len(CASOS_RESPUESTA) else AMAR, f"{ac}/{len(CASOS_RESPUESTA)}")}')
    print()

def chat():
    import comunidad
    banner()
    comunidad.preguntar()
    while True:
        try:
            t = input(c(CYAN, '  tú') + c(GRIS, ' › ') if TTY else 'tu> ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not t: continue
        bajo = t.lower()
        if bajo in ('/salir', 'salir', 'exit', 'quit'): break
        if bajo == '/ayuda': ayudas(); continue
        if bajo == '/actualizar':
            from actualizar import actualizar
            if actualizar(): break
            print(); continue
        if bajo == '/pruebas': pruebas(); continue
        if bajo.startswith('/clasificar'):
            import lonk1
            q = t[len('/clasificar'):].strip()
            if q:
                m, razon = lonk1.clasificar(q)
                col = CYAN if m == 'ia_a' else MAGENTA
                print(f'  {c(GRIS, "→")} {c(col, "charla" if m == "ia_a" else "conocimiento")} {c(GRIS, "(" + razon + ")")}')
            print()
            continue
        if bajo == '/reset':
            import lonk1
            lonk1.reset()
            print('  ' + c(GRIS, '(memoria de la charla borrada)')); print(); continue
        r, dt = responder(t)
        print(f'  {c(CYAN, "LONK 1")}{c(GRIS, f" · {dt:.1f}s")}')
        print(f'  {r}')
        print()
        import lonk1
        comunidad.registrar(t, r, lonk1.clasificar(t)[0])
    comunidad.enviar()

def main():
    args = sys.argv[1:]
    if not args or args[0] == 'chat':
        chat()
    elif args[0] == 'decir':
        r, _ = responder(' '.join(args[1:]))
        print(f'{c(CYAN, "LONK 1")}: {r}')
    elif args[0] == 'actualizar':
        from actualizar import actualizar
        actualizar()
    elif args[0] == 'pruebas':
        banner()
        pruebas()
    elif args[0] == 'clasificar':
        import lonk1
        for t in args[1:]:
            m, razon = lonk1.clasificar(t)
            print(f'{t!r} -> {m} ({razon})')
    else:
        print('modos: chat | decir "texto" | actualizar | pruebas | clasificar "texto"')

if __name__ == '__main__':
    main()
