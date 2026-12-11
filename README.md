# Lonk 1

**Lonk 1** es un coordinador que hace trabajar en equipo a dos modelos pequeños de IA,
sin fusionarlos: cada uno recibe el texto que le corresponde.

```
                          ┌────────────────────┐
      tu texto ──────►    │      LONK 1        │
                          │  (enrutador)       │
                          └─────┬──────┬───────┘
                     charla /   │      │  conocimiento
                     mate       ▼      ▼  del mundo
                    ┌──────────────┐  ┌──────────────┐
                    │ IA_A         │  │ IA_B         │
                    │ 11.1 kila    │  │ 5.1 kion     │
                    │ 60.2M params │  │ 30.7M params │
                    │ int8 (60 MB) │  │ float16 (59MB)│
                    └──────────────┘  └──────────────┘
```

| Modelo | Rol | Arquitectura | Parámetros | Peso |
|---|---|---|---|---|
| **IA_A 11.1 kila** | diálogos, memoria personal, emociones, matemática exacta | Transformer estilo LLaMA (RMSNorm, RoPE, SwiGLU, GQA 8q/4kv, 8+8 capas, d=512) | 60,235,776 | int8 ≈ 60 MB |
| **IA_B 5.1 kion** | conocimiento general: espacio, historia, mitología, religión, países, razas, animales, agencias, empresas, IA | Transformer NumPy puro con backprop manual (encoder 5 / decoder 7, D=320, H=4) | 30,719,542 | float16 ≈ 59 MB |

Ambos piensan con sus redes neuronales:

- **IA_A** es híbrida: red neuronal (deliberación con 3 candidatos) + recuperación
  exacta de 448k+ diálogos + plantillas vivas + herramienta matemática exacta.
- **IA_B** es 100 % red neuronal: no tiene memorias ni plantillas, genera con su transformer.

## Uso en cualquier terminal (Termux, bash, zsh…)

```bash
pip install numpy          # único requisito
cd lonk1
python interfaz.py         # chat bonito con banner, colores y spinner
```

Comandos dentro del chat: `/ayuda` `/modelos` `/pruebas` `/clasificar <texto>` `/reset` `/salir`.

Otros modos:

```bash
python interfaz.py decir "cuanto es 23 mas 45"
python interfaz.py pruebas
python interfaz.py clasificar "quien es zeus"
python pruebas_lonk.py            # batería completa sin interfaz
```

Sin colores ni TTY la interfaz degrada a texto plano automáticamente.

## Cómo fue entrenado (versión 11.1 / 5.1)

**IA_A 11.1 kila** (`train/train_ia_a.py`)
- Réplica exacta en PyTorch del motor NumPy (dif. máx ~1e-6), de-cuantizado desde int8.
- Corpus: 448,968 diálogos originales (reforzados) + 302,330 diálogos nuevos con
  nombres, género, ciudades, gustos, planes y emociones → ~700k ejemplos.
- 16,000 pasos, batch 16, AdamW wd 0.01, lr 8e-5 con warmup+cosine. Loss final 0.057.
- Re-cuantizado a int8 con el esquema original (escala por fila = max|w|/127).
- Los parámetros NO aumentan: se mantiene exactamente 60.2M.

**IA_B 5.1 kion** (`train/gen_corpus_v6.py` + entrenador propio `IA_B.py`)
- corpus_v5: 410,961 pares generados de fuentes libres (países de
  [mledoze/countries](https://github.com/mledoze/countries), tablas curadas de
  espacio, historia, mitología, religiones, razas, animales, clasificaciones,
  agencias, empresas, IA, elementos químicos) + matemáticas.
- Lección aprendida: pares únicos vistos una sola vez no se memorizan con 30M de
  parámetros. corpus_v6 reequilibra: conocimiento curado repetido, países
  esenciales, tablas de multiplicar y matemática de números pequeños.
- Entrenador NumPy original, vocabulario ampliado 18,295 → 20,342 palabras
  (tope 26,000), parámetros 29.4M → 30.7M (+4 %).

## Estructura

```
lonk1/     interfaz de terminal + enrutador + pruebas
IA_A/      motor, pesos int8, tokenizadores, diálogos
IA_B/      motor NumPy, pesos float16, vocabulario
train/     scripts de entrenamiento y generación de datos
datasets/  corpus de entrenamiento (v5, v6 y diálogos nuevos)
```

## Requisitos

- Python 3.8+ y NumPy. Sin GPU: todo corre en CPU, incluso en un teléfono.
- En Termux: `pkg install python && pip install numpy`.
