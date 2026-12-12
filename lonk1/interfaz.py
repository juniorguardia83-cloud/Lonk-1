# -*- coding: utf-8 -*-
"""
Lonk 1 - interfaz de terminal (ANSI puro, sin dependencias).
Funciona en cualquier terminal: Termux, bash, zsh, Windows Terminal...
Comandos interactivos: /ayuda /pruebas /clasificar /reset /autorizar /auto /enviar /datos /salir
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
 ██╗      ██████╗ ███╗   ██╗██╗  ██╗   ██╗
 ██║     ██╔═══██╗████╗  ██║██║ ██╔╝  ███║
 ██║     ██║   ██║██╔██╗ ██║█████╔╝  ╚██║
 ██║     ██║   ██║██║╚██╗██║██╔═██╗   ██║
 ███████╗╚██████╔╝██║ ╚████║██║  ██╗   ██║
 ╚══════╝ ╚═════╝ ╚═╝  ╚═══╝╚═╝  ╚═╝   ╚═╝
""".strip('\n').split('\n')

INFO = [
    '  tu equipo de IA en un solo chat',
    '  escribe y lonk decide quién te responde',
]

def banner():
    ancho = shutil.get_terminal_size((60, 20)).columns
    print()
    for ln in grad(ARTE):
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
    return r, dt, modelo

def ayudas():
    print()
    for cmd, txt in [('/ayuda', 'muestra esta ayuda'),
                     ('/pruebas', 'corre la batería de pruebas'), ('/clasificar <texto>', 'a dónde iría tu texto'),
                     ('/reset', 'borra lo que recuerde de la charla'),
                     ('/autorizar', 'activa el registro + envio automatico (opt-in)'),
                     ('/auto on|off', 'enciende o apaga el envio automatico al repo'),
                     ('/enviar', 'fuerza el envio ahora (suele dispararse solo)'),
                     ('/datos', 'estado del registro de conversaciones'), ('/salir', 'termina')]:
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

def _preguntar_comunidad():
    """Pregunta UNA sola vez al empezar el primer chat (solo con TTY).
    Si autoriza, todo lo demas ocurre solo: registro + envio automatico."""
    import comunidad
    if not comunidad.pendiente_pregunta() or not sys.stdin.isatty():
        return
    print('  ' + c(GRIS, '¿Quieres ayudar a mejorar LONK 1? Si autorizas, tus conversaciones se'))
    print('  ' + c(GRIS, 'guardan ANONIMIZADAS en este equipo y cada 10 dialogos nuevas el chat abre'))
    print('  ' + c(GRIS, 'solo un issue de GitHub ya rellenado para mandarlas al repo: tu unico paso'))
    print('  ' + c(GRIS, 'es presionar Submit. Nada viaja sin anonimizar y puedes apagarlo con /auto off.'))
    try:
        resp = input('  ' + c(AMAR, 'autorizar? (si/no): ') if TTY else 'autorizar? (si/no): ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        print(); resp = 'no'
    if resp in ('si', 'sí', 's', 'yes', 'y', 'dale', 'ok'):
        comunidad.autorizar()
        print('  ' + c(VERDE, 'listo: no tienes que hacer nada mas. El envio se dispara solo cada 10 dialogos.'))
    else:
        comunidad.rechazar()
        print('  ' + c(GRIS, 'tranquilo: nada se guarda ni se envia. Puedes activarlo luego con /autorizar.'))
    print()

def _aviso_auto(resultado):
    """Muestra el aviso cuando el envio automatico se disparo tras una respuesta."""
    if not resultado or isinstance(resultado, str):
        return
    print('  ' + c(VERDE, f'envio automatico: {len(resultado)} issue(s) listo(s) en tu navegador.'))
    print('  ' + c(GRIS, 'solo revisa y presiona Submit. /auto off si prefieres apagarlo.'))
    for u in resultado:
        print('  ' + c(GRIS, u))
    print()

def chat():
    banner()
    _preguntar_comunidad()
    while True:
        try:
            t = input(c(CYAN, '  tú') + c(GRIS, ' › ') if TTY else 'tu> ').strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not t: continue
        bajo = t.lower()
        if bajo in ('/salir', 'salir', 'exit', 'quit'): break
        if bajo == '/ayuda': ayudas(); continue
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
        if bajo == '/autorizar':
            import comunidad
            comunidad.autorizar()
            print('  ' + c(VERDE, 'registro + envio automatico activados. No tienes que hacer nada mas:'))
            print('  ' + c(GRIS, 'cada 10 dialogos nuevas se abre solo el issue listo para enviar.'))
            print('  ' + c(GRIS, '/auto off para apagar el envio automatico cuando quieras.')); print(); continue
        if bajo == '/auto off':
            import comunidad
            comunidad.auto_off()
            print('  ' + c(GRIS, 'envio automatico apagado (el registro local sigue). /auto on para encender.')); print(); continue
        if bajo == '/auto on':
            import comunidad
            comunidad.auto_on()
            print('  ' + c(VERDE, 'envio automatico encendido: se dispara solo cada 10 dialogos nuevas.')); print(); continue
        if bajo == '/enviar':
            import comunidad
            urls = comunidad.enviar(abrir=True)
            if isinstance(urls, str):
                print('  ' + c(GRIS, urls)); print(); continue
            print('  ' + c(VERDE, f'{len(urls)} issue(s) listo(s) en tu navegador: revisa y presiona Submit.'))
            for u in urls:
                print('  ' + c(GRIS, u))
            print('  ' + c(GRIS, '(si tu navegador no abrió, copia el enlace de arriba)')); print(); continue
        if bajo == '/datos':
            import comunidad
            print('  ' + c(GRIS, comunidad.estado_texto())); print(); continue
        if bajo == '/exportar':
            import comunidad
            ruta, n = comunidad.exportar()
            print('  ' + (c(VERDE, f'{n} conversaciones anonimizadas en {ruta}') if n else c(GRIS, 'no hay conversaciones guardadas todavía.'))); print(); continue
        if bajo == '/borrar_datos':
            import comunidad
            comunidad.borrar_datos()
            print('  ' + c(GRIS, '(registro local de conversaciones borrado)')); print(); continue
        r, dt, modelo = responder(t)
        try:
            import comunidad
            comunidad.registrar(t, r, modelo)
            resultado = comunidad.quiza_enviar()
        except Exception:
            resultado = None
        _aviso_auto(resultado)
        print(f'  {c(CYAN, "LONK 1")}{c(GRIS, f" · {dt:.1f}s")}')
        print(f'  {r}')
        print()

def main():
    args = sys.argv[1:]
    if not args or args[0] == 'chat':
        chat()
    elif args[0] == 'decir':
        r, _ = responder(' '.join(args[1:]))
        print(f'{c(CYAN, "LONK 1")}: {r}')
    elif args[0] == 'pruebas':
        banner()
        pruebas()
    elif args[0] == 'clasificar':
        import lonk1
        for t in args[1:]:
            m, razon = lonk1.clasificar(t)
            print(f'{t!r} -> {m} ({razon})')
    elif args[0] == 'autorizar':
        import comunidad
        comunidad.autorizar()
        print('registro + envio automatico activados: tus conversaciones se guardan')
        print('anonimizadas en este equipo y cada 10 dialogos nuevas se abre solo el')
        print('issue listo para enviar al repo. Tu unico paso: presionar Submit.')
    elif args[0] == 'auto':
        import comunidad
        if args[1:2] == ['off']:
            comunidad.auto_off(); print('envio automatico apagado.')
        else:
            comunidad.auto_on(); print('envio automatico encendido (se dispara solo cada 10 dialogos nuevas).')
    elif args[0] == 'enviar':
        import comunidad
        urls = comunidad.enviar(abrir=True)
        if isinstance(urls, str):
            print(urls); return
        print(f'{len(urls)} issue(s) listo(s) en tu navegador: revisa y presiona Submit.')
        for u in urls:
            print(u)
        print('(si el navegador no abrio, copia el enlace de arriba)')
    elif args[0] == 'datos':
        import comunidad
        print(comunidad.estado_texto())
    elif args[0] == 'exportar':
        import comunidad
        ruta, n = comunidad.exportar()
        print(f'{n} conversaciones anonimizadas en {ruta}' if n else 'no hay conversaciones guardadas.')
    else:
        print('modos: chat | decir "texto" | pruebas | clasificar "texto" | autorizar | auto on|off | enviar | datos | exportar')

if __name__ == '__main__':
    main()
