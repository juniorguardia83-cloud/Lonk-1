# -*- coding: utf-8 -*-
"""Lo ejecuta UNA vez el dueño del repo: prueba el token y genera clave.py."""
import getpass, os, comunidad

token = getpass.getpass('Pega tu token (no se vera al pegar) y pulsa Enter: ').strip()
if not token.startswith('github_pat_'):
    raise SystemExit('Ese no parece un token fine-grained (empieza con github_pat_).')

linea = f"DATO = '{comunidad.codificar(token)}'"
with open(os.path.join(comunidad.AQUI, 'clave.py'), 'w', encoding='utf-8') as f:
    f.write('# Token con permiso solo de Issues, codificado (no cifrado).\n' + linea + '\n')

comunidad._acepto = True
comunidad.PENDIENTES = os.path.join(comunidad.AQUI, 'datos_comunidad', 'prueba.jsonl')
comunidad._token = lambda: token
comunidad.registrar('prueba de conexion', 'ok', 'prueba')
ok = comunidad.enviar()
if os.path.exists(comunidad.PENDIENTES):
    os.remove(comunidad.PENDIENTES)
print('\nFUNCIONA: revisa la pestaña Issues de tu repo.' if ok else
      '\nNO se pudo enviar: revisa internet y el permiso Issues (Read and write).')
if ok:
    print('\nCopia esta linea en lonk1/clave.py en GitHub:\n\n' + linea + '\n')
