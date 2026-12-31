# Clave de envio de la comunidad (solo permiso "Issues" de este repo).
# SEGURIDAD: el token YA NO se guarda en el repositorio.
# Se lee de la variable de entorno LONK1_GITHUB_TOKEN o, si existe, de
# lonk1/clave_local.py (archivo local ignorado por git, nunca se sube).
#
# Ejemplo en PowerShell:  $env:LONK1_GITHUB_TOKEN = "github_pat_..."
# Ejemplo en Termux:      export LONK1_GITHUB_TOKEN="github_pat_..."
import os

TOKEN = os.environ.get('LONK1_GITHUB_TOKEN', '').strip()

try:
    from clave_local import TOKEN as _TOKEN_LOCAL
    if not TOKEN:
        TOKEN = str(_TOKEN_LOCAL).strip()
except Exception:
    pass
