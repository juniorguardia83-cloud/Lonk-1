# Clave de envio de la comunidad (solo permiso "Issues" de este repo).
# Esta codificada para que no se lea a simple vista; NO es un cifrado.
# Para cambiarla:  python -c "import base64;print(base64.b64encode(input()[::-1].encode()).decode())"
# (pega el token sin el comienzo "github_pat_")
import base64

_C = 'clJES2plQ01ISVpYUjJWS3p2YmMyQ0dWcE9CRmhTcGdXUGdydUNwUlUzemd3bldBMUlidlRkTlUxWEJfMFh4bGNWUGlndVF4MEFZQkdMTEMxMQ=='
TOKEN = base64.b64decode(_C).decode()[::-1]
