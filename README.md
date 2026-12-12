# Lonk 1

**Lonk 1** es un coordinador que hace trabajar en equipo a dos modelos pequeños de IA,
sin fusionarlos: decide a qué modelo corresponde cada texto y se lo pasa a ese único.
En la interfaz solo se ve **LONK 1**: los modelos trabajan por detrás.

```
                          ┌────────────────────┐
      tu texto ────────►  │      LONK 1        │
                          │  (enrutador)       │
                          └────────┬──┬────────┘
                     charla /      │      │  conocimiento
                     mate          ▼      ▼  del mundo
                    ┌─────────────┐  ┌─────────────┐
                    │ IA_A         │  │ IA_B         │
                    │ 11.2 kila    │  │ 5.2 kion     │
                    │ 60.2M params │  │ 22.7M params │
                    │ int8 (60 MB) │  │ int8 (23 MB) │
                    └─────────────┘  └─────────────┘
```

| Modelo | Rol | Arquitectura | Parámetros | Peso |
|---|---|---|---|---|
| **IA_A 11.2 kila** | diálogos, memoria personal, emociones, planes, matemática exacta | Transformer estilo LLaMA (RMSNorm, RoPE, SwiGLU, GQA 8q/4kv, 8+8 capas, d=512) | 60,235,776 | int8 ≈ 60 MB |
| **IA_B 5.2 kion** | conocimiento general: espacio, historia, mitología, religión, países, animales, agencias, empresas, IA | **Transformer en PyTorch**: embeddings compartidos entrada/salida, RMSNorm pre-norm, RoPE, GQA 4q/2kv, FFN SwiGLU (encoder 5 / decoder 7, D=320) | 22,679,360 | int8 ≈ 23 MB (3 fragmentos) |

## Novedades IA_A 11.2 / IA_B 5.2

- **IA_B pasó de NumPy a PyTorch** (`IA_B/IA_B.py` reescrito). Antes el backprop
  era manual capa a capa; ahora entrenamiento e inferencia usan autograd de
  PyTorch, con cache KV incremental en la generación.
- **Arquitectura de IA_B rediseñada para modelos locales:**
  - Embeddings compartidos entrada/salida (weight tying): −6.5M parámetros.
  - RMSNorm pre-norm en vez de LayerNorm (sin sesgos, más rápido).
  - RoPE en vez de embeddings posicionales aprendidos (sin tope duro de longitud).
  - Atención con GQA 4q/2kv (menos memoria KV) y FFN SwiGLU (mejor calidad
    por parámetro que ReLU).
  - Resultado: **22.7M parámetros y 23 MB en disco (int8), antes 30.7M y 59 MB
    (float16)** — un 26 % menos de parámetros y 2.6 veces menos archivo.
- **IA_B ahora tiene recuperación exacta** como IA_A: `recuperacion.tsv.gz`
  (7 MB gzip, 429,423 preguntas del corpus) responde al instante lo aprendido
  con claves normalizadas (sin acentos, números en palabras) y corrección de
  typos letra a letra ("kual es la kapital de japon" → capital de japón es
  tokyo). Lo nuevo y lo parafraseado va a la red. Se desactiva con
  `IA_B_REC=0`.
- **IA_B exportado a int8 por filas** (escala = max|w|/127 por fila, tensores
  1D en fp16), mismo esquema de cuantización que IA_A, en 3 fragmentos de
  <9 MB para descargas lentas.
- **IA_A 11.2 kila**: fine-tuning en PyTorch desde los pesos int8
  des-cuantizados con `train/train_ia_a_v112.py` (900 pasos, batch 12,
  AdamW, lr 6e-5, cosine) sobre 400,000 diálogos (180k originales + 220k
  nuevos), pérdida ~0.18–0.29, re-cuantizado a int8 con el formato original.
  La batería completa de `IA_A/pruebas.py` pasa igual que en 11.1.
- **Migración automática**: si aún no copiaste los pesos nuevos, `IA_B.py`
  detecta el `IA_B.npz` numpy 5.1 y migra sus pesos a la arquitectura PyTorch
  sobre la marcha, así el repo nunca deja de correr.

## Instalación de los pesos reentrenados

Los pesos binarios (`.npz` y `recuperacion.tsv.gz`) no viajan en este commit:
GitHub no permite subirlos por API desde el entorno de entrenamiento. Se
entregan como archivos adjuntos junto al entrenamiento. Copiarlos así:

```
IA_B_w0.npz  IA_B_w1.npz  IA_B_w2.npz  IA_B.json  recuperacion.tsv.gz  →  IA_B/
IA_A_int8.npz  IA_A.json                                                  →  IA_A/
```

Nota: `IA_B.json` v5.2 declara `shards: 3`; si aún no copiaste los fragmentos,
`IA_B.py` funciona igual migrando el `IA_B.npz` numpy 5.1 sobre la marcha.

Después: `python IA_B.py decir "cual es la capital de peru"`.

Entrenar más desde Termux/PC:

```bash
pip install numpy torch          # PyTorch CPU es suficiente
cd IA_B && python IA_B.py mejorar 3      # reanuda desde los pesos v5.2
cd IA_B && python IA_B.py recuperar      # reconstruye recuperacion.tsv.gz
cd ../train && IA_A_EXPORT=1 python train_ia_a_v112.py 600 12 6e-5   # IA_A
```

## Lo que de verdad hace

- **Un solo modelo en memoria a la vez.** Antes de cargar uno, el otro se libera
  de verdad (cachés + módulo + garbage collector).
- **La memoria de la charla no se pierde al cambiar de modelo.** Si le dices
  "me llamo junior", cambias a IA_B con una pregunta de conocimiento y vuelves,
  IA_A sigue sabiendo tu nombre (se guarda en `lonk1/memoria_sesion.json`).
- **Enrutador probado con frases nuevas**, no solo con las del diseño:
  28/28 aciertos en la batería (14 originales + 14 nuevas). "tienes hambre?",
  "como te fue hoy?", "que quieres hacer el sabado" y "mi gato rompio mi
  lampara azul" van a charla; "oye que es la fotosintesis", "hablame de los
  vikingos" y "dime cual es el simbolo del hierro" van a conocimiento.
  Ignora muletillas ("oye", "dime", "según tú"...) antes de clasificar.
- **IA_A ya no responde sin sentido a frases cotidianas**: reacciona a planes
  ("que quieres hacer el sabado"), a historias de mascotas/familia, y responde
  con honestidad a preguntas sobre sí mismo ("tienes hambre?").
- **Ambos piensan con sus redes neuronales:**
  - IA_A es híbrida: deliberación con su red (3 candidatos y re-ranking) +
    recuperación exacta de ~700k diálogos + herramienta matemática exacta.
  - IA_B es red neuronal + recuperación exacta del corpus (v5.2).

## Uso en cualquier terminal (Termux, bash, zsh, Windows Terminal…)

```bash
pip install numpy          # requisito de LONK 1; IA_B 5.2 necesita torch además
cd lonk1
python interfaz.py         # chat con banner LONK 1, colores y spinner
```

Comandos dentro del chat: `/ayuda` `/pruebas` `/clasificar <texto>` `/reset` `/salir`.

```bash
python interfaz.py decir "cuanto es 23 mas 45"
python interfaz.py pruebas
python interfaz.py clasificar "quien es zeus"
python pruebas_lonk.py            # batería completa sin interfaz
```

Sin colores ni TTY la interfaz degrada a texto plano automáticamente.

## Resultados de las pruebas

- Enrutamiento: **29/29** (14 frases originales + 15 nuevas).
- Respuestas verificadoras: **5/6** — matemática exacta ✓, porcentaje
  con la herramienta exacta ✓, planeta ✓, capital de francia ✓, zeus ✓.
- IA_B 5.2 con recuperación: capitales ✓, definiciones ✓, identidad 5.2 ✓,
  typos corregidos ✓, matemática en palabras ✓; carga completa
  (modelo + índice) en ~0.2 s y respuestas de recuperación en <1 ms.
- Memoria entre cambios de modelo: ✓ (nombre recordado tras ir y volver).

## Cómo fue entrenado (historial)

**IA_A 11.2 kila** (`train/train_ia_a_v112.py`)
- Fine-tuning en PyTorch desde los pesos int8 de 11.1 des-cuantizados.
- 400,000 ejemplos (180k diálogos originales + 220k nuevos), 900 pasos,
  batch 12, AdamW wd 0.01, lr 6e-5 warmup+cosine, pérdida ~0.18–0.29.
- Re-cuantizado a int8 con el esquema original (escala por fila = max|w|/127).
- Parámetros intactos: 60,235,776.

**IA_B 5.2 kion** (`IA_B/IA_B.py`, entrenador PyTorch integrado)
- Migración de pesos: embeddings y atenciones copiados del modelo numpy 5.1
  (cabezas KV comprimidas 4→2 promediando pares), LayerNorm → RMSNorm,
  FFN ReLU 1280 → SwiGLU 896 (gate inicia en cero), salida atada a embeddings.
- Reentrenado 10,800 pasos (3 rondas de 3,600) con AdamW, batch 32,
  lr 2.5e-4 → 1.5e-4, label smoothing 0.1, dropout 0.1, sobre una mezcla de
  corpus_v6b (64,634) + corpus_v6 (43,893) + 120,000 pares de corpus_v5
  ≈ 228k ejemplos. Pérdida: 8.2 (migrado) → 1.41.
- La red sola sigue siendo débil en hechos raros (22.7M parámetros); la
  recuperación exacta cubre lo aprendido y la red cubre lo nuevo, el mismo
  diseño híbrido que ya funciona en IA_A.

**IA_A 11.1 kila** (`train/train_ia_a.py`)
- Réplica exacta en PyTorch del motor NumPy (dif. máx ~1e-6), de-cuantizado desde int8.
- Corpus: 448,968 diálogos originales (reforzados) + 302,330 diálogos nuevos → ~700k ejemplos.
- 16,000 pasos, batch 16, AdamW wd 0.01, lr 8e-5 con warmup+cosine. Loss final 0.057.

**IA_B 5.1 kion** (entrenador NumPy, versión anterior)
- corpus_v5: 410,961 pares (países, espacio, historia, mitología, religiones,
  animales, empresas, IA, elementos químicos) + corpus_v6/v6b de refuerzo.
- Vocabulario 20,342 palabras, 30.7M parámetros, pesos float16.

## Estructura

```
lonk1/     interfaz de terminal + enrutador + pruebas
IA_A/      motor, pesos int8, tokenizadores, diálogos
IA_B/      motor PyTorch, pesos int8 en fragmentos, vocabulario, recuperación
train/     scripts de entrenamiento y generación de datos
datasets/  corpus de entrenamiento (v5, v6 y diálogos nuevos)
```

## Requisitos

- Python 3.8+, NumPy y PyTorch (CPU). Todo corre sin GPU, incluso en un teléfono.
- En Termux: `pkg install python && pip install numpy torch`.

## Licencia

MIT — ver [LICENSE](LICENSE).
