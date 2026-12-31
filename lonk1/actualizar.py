# -*- coding: utf-8 -*-
"""Busca cambios nuevos en el repo y, si el usuario quiere, los descarga."""
import os, subprocess

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _git(*args):
    r = subprocess.run(['git', '-C', RAIZ] + list(args), capture_output=True,
                       text=True, encoding='utf-8', errors='replace', timeout=600)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout).strip())
    return r.stdout.strip()

def actualizar():
    """Devuelve True si se descargo una version nueva."""
    if not os.path.isdir(os.path.join(RAIZ, '.git')):
        print('  Esta copia no se descargo con git: no se puede actualizar sola.')
        return False
    try:
        print('  Buscando actualizaciones...')
        _git('fetch', 'origin', _git('rev-parse', '--abbrev-ref', 'HEAD'))
        nuevos = _git('log', '--format=  - %s', 'HEAD..FETCH_HEAD')
        if not nuevos:
            print('  Ya tienes la ultima version.')
            return False
        print('  Hay novedades:')
        print('\n'.join(nuevos.split('\n')[:10]))
        if input('  ¿Actualizar ahora? (si/no): ').strip().lower() not in ('si', 'sí', 's'):
            return False
        _git('merge', '--ff-only', 'FETCH_HEAD')
        print('  Actualizado. Vuelve a abrir Lonk 1.')
        return True
    except (EOFError, KeyboardInterrupt):
        print()
    except Exception as e:
        print('  No se pudo actualizar (revisa tu internet o si cambiaste archivos):')
        print('  ' + str(e)[:300])
    return False
