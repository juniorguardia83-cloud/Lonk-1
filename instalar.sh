#!/usr/bin/env bash
# Instala lo que Lonk 1 necesita: git, python y numpy.
set -e
cd "$(dirname "$0")"

if command -v pkg >/dev/null 2>&1 && [ -n "$TERMUX_VERSION$PREFIX" ]; then
    echo "Termux: instalando git, python y numpy..."
    pkg update -y
    pkg install -y git python python-numpy
else
    command -v git >/dev/null 2>&1 || { echo "Falta git: instalalo y vuelve a ejecutar."; exit 1; }
    command -v python3 >/dev/null 2>&1 || { echo "Falta python3: instalalo y vuelve a ejecutar."; exit 1; }
    python3 -c 'import numpy' 2>/dev/null || python3 -m pip install numpy
fi

PY=$(command -v python3 || command -v python)
"$PY" -c 'import numpy' || { echo "No se pudo instalar numpy."; exit 1; }
echo
echo "Listo. Para abrir Lonk 1:"
echo "  cd \"$PWD/lonk1\" && python interfaz.py"
