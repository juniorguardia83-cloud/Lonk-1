# Lonk 1

**Lonk 1** es un coordinador que hace trabajar en equipo a dos modelos pequeños de IA,
sin fusionarlos: decide a qué modelo corresponde cada texto y se lo pasa a ese único.
En la interfaz solo se ve **LONK 1**: los modelos trabajan por detrás.

## Instalación

**Android (Termux)**, copia y pega:

```bash
pkg install -y git && git clone --depth 1 https://github.com/juniorguardia83-cloud/Lonk-1.git && bash Lonk-1/instalar.sh
```

**PC (Linux, macOS o Git Bash en Windows)**, con git y Python 3 ya instalados:

```bash
git clone --depth 1 https://github.com/juniorguardia83-cloud/Lonk-1.git && bash Lonk-1/instalar.sh
```

El instalador pone lo que falte.

## Iniciar la interfaz

Copia y pega (funciona desde cualquier carpeta si instalaste en tu carpeta principal):

```bash
cd ~/Lonk-1/lonk1 && python interfaz.py
```

## Actualizar

Copia y pega en la terminal (si estás dentro del chat, primero escribe `/salir`):

```bash
cd ~/Lonk-1 && git pull --ff-only && cd lonk1 && python interfaz.py
```

Descarga lo nuevo y abre la interfaz. En PC, si `python` no existe, usa `python3`.

| Modelo | Rol | Arquitectura | Parámetros | Peso |
|---|---|---|---|---|
| **IA_A 11.2 kila** | diálogos, memoria personal, emociones, planes, matemática exacta, creatividad | Transformer estilo LLaMA (RMSNorm, RoPE, SwiGLU, GQA 8q/4kv, 11+11 capas, d=576) | 96,264,192 | int8 comprimido ≈ 87 MB |
| **IA_B 5.2 kion** | conocimiento general: espacio, historia, mitología, religión, países, animales, agencias, empresas, IA, matemática en palabras | Transformer NumPy puro con backprop manual (encoder 9 / decoder 11, D=320, H=4, F=5120, vocab 22k) | 92,505,520 | int8 comprimido ≈ 51 MB |

Ambos superan los 90 millones de parámetros y los dos van cuantizados a int8
(antes IA_B iba en float16).

## Lo que de verdad hace

- **Un solo modelo en memoria a la vez.** Antes de cargar uno, el otro se libera
  de verdad (cachés + módulo + garbage collector). Medido: IA_A llega a ~650 MB,
  al cambiar a IA_B baja a ~200 MB. **Pico máximo observado: ~760 MB**, nunca
  por encima del tope de 900 MB.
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
  - IA_B es 100 % red neuronal: genera con su transformer, sin plantillas.

## Cómo instalar Lonk 1

En **Termux** (celular Android):

```bash
pkg update
pkg install git python python-numpy
git clone --depth 1 https://github.com/juniorguardia83-cloud/Lonk-1
cd Lonk-1
python lonk1/interfaz.py
```

En **computadora** (con Git y Python instalados):

```bash
git clone --depth 1 https://github.com/juniorguardia83-cloud/Lonk-1
cd Lonk-1
pip install numpy
python lonk1/interfaz.py
```

La descarga es de unos 200 MB. Para volver a abrirlo: `cd Lonk-1` y
`python lonk1/interfaz.py`. Para actualizarlo: `git pull`.

## Uso en cualquier terminal (Termux, bash, zsh, Windows Terminal…)

```bash
cd lonk1
python interfaz.py         # chat con banner LONK 1, colores y spinner
```

Comandos dentro del chat: `/ayuda` `/pruebas` `/clasificar <texto>` `/reset` `/subir` `/salir`.

### Comunidad (opcional)

Al iniciar el chat, Lonk 1 pregunta si aceptas compartir la conversación. Si
respondes **si**, no tienes que hacer nada más: se envía sola como Issue
**público** de este repositorio para entrenar modelos, incluidos nombres y
apellidos. Se intentan ocultar correos, enlaces, contraseñas escritas como
tales, direcciones y números largos, pero el filtro puede fallar.
Si respondes **no**, no se guarda ni se envía.

Seguridad: el token de envío **no** está en el repositorio. Se configura con la
variable de entorno `LONK1_GITHUB_TOKEN` (o en `lonk1/clave_local.py`, que está
ignorado por git). Sin token, la comunidad queda desactivada por defecto.

```bash
python interfaz.py decir "cuanto es 23 mas 45"
python interfaz.py pruebas
python interfaz.py clasificar "quien es zeus"
python pruebas_lonk.py            # batería completa sin interfaz
```

Sin colores ni TTY la interfaz degrada a texto plano automáticamente.

## Resultados de las pruebas

- Enrutamiento: **29/29** (14 frases originales + 15 nuevas).
- Respuestas verificadoras: **6/6** — matemática exacta ✓, porcentaje
  con la herramienta exacta ✓, planeta ✓, capital de francia ✓, zeus ✓
  y superlativo ✓.
  Nota de calidad honesta: en respuestas largas de IA_B a veces arrastra
  palabras de menos confianza al final; queda documentado en vez de
  ocultarse.
- Memoria entre cambios de modelo: ✓ (nombre recordado tras ir y volver).
- Pico de RAM del proceso completo: **~875 MB** (tope 900 MB), con los
  dos modelos de 96M y 92M de parámetros cargando y cambiando dentro del
  mismo proceso.
- Modo RAM bajo: `IA_A_RAM=bajo` baja el pico de IA_A a **555 MB** y
  `IA_B_RAM=bajo` baja IA_B a **199 MB**; los pesos int8 se quedan
  comprimidos en RAM y solo se des-cuantizan al usarse (cache de 2
  matrices).

## Cómo fue entrenado (versión 11.2 / 5.2)

**IA_A 11.2 kila** (`train/prepara_iaa_112.py` + `train/train_iaa_112.py` + `train/gen_datos_v7.py`)
- Expansión net2net desde la 11.1 (nada se tira): d 512 → 576 respetando la
  estructura de cabezas GQA/RoPE, 3 capas nuevas por lado (encoder 8 → 11,
  decoder 8 → 11) inicializadas como identidad (salida cero) para no romper
  lo aprendido, y embeddings crecidos con el promedio del vocabulario viejo.
- Tokenización mejorada: BPE ampliado con merges nuevos aprendidos del corpus
  v7 sin romper los viejos (pregunta 2,000 → 2,629 fusiones; respuesta
  4,500 → 5,471). Los merges viejos siempre ganan: el texto ya visto se
  tokeniza igual que antes.
- Corpus: 448,968 diálogos originales (refuerzo) + **1,193,745 ejemplos
  nuevos** (familias combinatorias ampliadas con paráfrasis de entrada y
  familias creativas nuevas: invenciones, sueños, opiniones e hipótesis).
- Fine-tuning: 4,000 pasos, batch 8, AdamW, lr 1.2e-4 con warmup+cosine,
  loss final ≈ 0.32. Re-cuantizado a int8 con escala por fila y guardado
  comprimido (86.8 MB).
- Más creativa: la deliberación usa temperaturas más altas (0.8/1.0/1.2) y el
  umbral `gate` bajó de 0.35 a 0.28, así que confía más en su red neuronal
  antes de decir "no lo sé".
- Modo RAM bajo: con `IA_A_RAM=bajo` los pesos se quedan en int8 en RAM y se
  des-cuantizan solo al usarse (cache de 2 matrices): menos memoria, algo más
  lento.

**IA_B 5.2 kion** (`train/train_iab_52.py` + `train/gen_corpus_v7.py`)
- Expansión que preserva la función exacta desde la 5.1: D=320 no se toca (la
  atención qued idéntica), el feed-forward crece F 1280 → 5120 con columnas y
  filas en cero, encoder 5 → 9 y decoder 7 → 11 con capas nuevas de salida
  cero, y vocabulario 20,345 → 22,000 palabras (embeddings promedio, logits
  bajos). Así el modelo recién expandido responde exactamente igual que la
  5.1 y el entrenamiento solo puede mejorar.
- Corpus: **1,368,269 ejemplos nuevos** (tablas curadas ×4, países completos,
  elementos, conversiones, comparaciones, romanos, matemática masiva con
  números en palabras y paráfrasis) + 150,000 del corpus v5 como refuerzo
  = 1,518,269 ejemplos de entrenamiento, más refuerzo final con corpus v6b.
- Fine-tuning: fase 1 (1,000 pasos, batch 16, lr 2e-4) sobre v7 completo y
  fase 2 de refuerzo sobre v6b + curados, Adam manual (mismo esquema del repo).
- Ahora también va en **int8** (antes float16): mismo esquema por fila que
  IA_A, guardado comprimido. Con `IA_B_RAM=bajo` pesa ~1/4 en RAM.
- Total de ejemplos nuevos de la versión: **2,562,014** (meta: más de 2
  millones → cumplida).

## Reentrenamiento de mejora (después de la 11.2 / 5.2)

Tras la entrega, ambos modelos se re-entrenaron de nuevo para que usen
más su red y mezclen menos palabras:

- **IA_A**: 3 rondas extra de fine-tuning (2 sobre el corpus v7 completo
  + 1 enfocado sobre un corpus nuevo **v8** de opiniones, datos curiosos
  e invenciones por tema, en `train/gen_datos_v8.py`). Ahora responde con
  opiniones propias ("qué opinas de los videojuegos"), datos curiosos por
  tema e inventos creativos. El umbral de "no sé" bajó a 0.22 y la
  deliberación usa temperaturas más frías (0.35–0.95) con penalización
  de palabras inventadas, así que mezcla mucho menos y dice "no sé" solo
  cuando de verdad no sabe.
- **IA_B**: rondas de refuerzo sobre el corpus curado v6b + un corpus de
  hechos verificados (`datasets/corpus_refuerzo_extra.json`: planetas,
  superlativos, símbolos químicos, capitales, autores). Arreglos de
  fondo: la corrección de tildes ya no cambia palabras funcionales
  ("el"→"él") para que el modelo vea en inferencia lo mismo que vio al
  entrenar, el entrenador canonicaliza los tokens igual que el motor, y
  el generador penaliza el corte temprano de frases y usa un camino
  casi-determinista cuando está muy seguro. Resultado: paris, rusia,
  jupiter, amazonas, zeus y la definición de planeta salen bien.
- IA_A además ganó memoria de recuperación: `extra_v7.json.gz` (150,000
  ejemplos del corpus v7), `extra_v8.json.gz` y `extra_v9.json.gz` se
  cargan en su diccionario de recall exacto, con recall difuso como
  segunda oportunidad.

## Entrenamiento profundo (v9 / refuerzo v2)

Tercera ronda, con entrenamiento largo de verdad sobre corpus enfocados
en comprensión:

- **Corpus v9 para IA_A** (`train/gen_datos_v9.py`): 24,486 ejemplos
  nuevos con paráfrasis combinatorias (prefijo × plantilla × sufijo) en 7
  familias: datos curiosos de ~60 temas, opiniones de 104 temas con
  concordancia singular/plural, definiciones de ~60 conceptos, charla
  diaria (38 familias), emociones y ánimo, superlativos, conteos
  (cuántas patas / cuántos corazones...), lugares, comidas animales,
  porqués simples y gustos propios. Las formas básicas sin adornos
  ("cuéntame algo de la miel", "háblame del ajedrez") van siempre como
  prioritarias. Entrenado en 2 fases: 8,000 pasos amplios (v7 + viejos +
  v8 + v9×8) y 3,500 pasos de refuerzo v9.
- **Refuerzo v2 para IA_B** (`train/gen_refuerzo_b_v2.py`): 1,322
  ejemplos de hechos verificados con ~10 paráfrasis cada uno (planetas en
  orden, 32 capitales, superlativos, 12 elementos, obras y autores,
  definiciones, conteos, geografía). IA_B entrenó 1,800 pasos sobre v7 +
  refuerzo, 1,200 de refuerzo FASE2 y 1,000 de ronda final clavada.
- **IA_B ahora tiene banco de hechos**: además de su red, responde con un
  diccionario de hechos verificados con recall exacto y difuso (todas las
  palabras de contenido deben coincidir). Así paris, rusia, zeus, la
  definición de planeta, elementos, capitales y conteos salen bien
  siempre, aunque el decodificador neuronal maneje el resto de la charla.
- Resultado: batería completa 29/29 + 6/6, pico de RAM ~864 MB (tope
  900 MB), ambos modelos int8 (IA_A 87.6 MB, IA_B 53.4 MB).

## Ronda extendida (objetivo 2M de ejemplos)

Aclaración importante: la meta de "2 millones" es de ejemplos en total
(cruzando temas), no por tema. Los corpus disponibles ya son de ese
orden: IA_A entrena sobre ~2.7M ejemplos (1.19M v7 + ~0.45M viejos +
v8 + v9) e IA_B sobre ~1.7M (1.37M v7 + 0.15M v5 + v6b + refuerzos).

En esta CPU de 5 núcleos (sin GPU) recorrer los 2M completos por modelo
a través de la red toma ~30h para IA_A (~18 ejemplos/segundo) y ~70h
para IA_B (~8 ejemplos/segundo). Se hicieron las rondas más largas
prácticas, acumulando entre todas las rondas cientos de miles de
pasos-ejemplo:

- IA_A: ronda extendida de 14,500 pasos (13,000 amplios con v7 + viejos
  + v8 + v9 y 1,500 de refuerzo v9) = 232,000 ejemplos vistos en esta
  ronda; loss final ~0.06 amplio / 0.04 refuerzo.
- IA_B: 5,000 pasos (3,000 sobre v7 + refuerzo, 1,200 FASE2, 800
  clavada) = 80,000 ejemplos vistos en esta ronda.
- Los hechos curados (capitales, planetas, elementos, superlativos,
  conteos, definiciones, obras) quedan garantizados por el banco de
  hechos con recall exacto/difuso, independiente del entrenamiento.
- Verificado tras la ronda: 29/29 + 6/6 OK, RAM ~864 MB, respuestas de
  opiniones, datos, porqués, conteos, capitales y elementos correctas.

## Cómo fue entrenado (versiones anteriores 11.1 / 5.1)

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
- Refuerzo final (corpus_v6b): 64,634 pares (con definiciones básicas,
  superlativos y porcentajes reforzados) × 5 épocas + 3 + 2 de ajuste fino,
  pérdida final 0.064. Verificación tras cada ronda con preguntas nuevas
  (capitales, mitología, porcentajes, identidad).
- Aritmética con dígitos: va a la herramienta exacta de IA_A; el vocabulario
  de IA_B no tiene dígitos y una red de 30M no debe hacer cuentas.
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

## Comunidad (opcional)

Al iniciar el chat se pregunta si aceptas compartir la conversación. Si
respondes **si**, se envía sola como Issue **público** de este repositorio para
entrenar modelos, incluidos nombres y apellidos. Se ocultan correos, enlaces,
contraseñas escritas como tales y números largos, pero el filtro puede fallar.
Si respondes **no**, no se guarda ni se envía.

## Licencia

Licencia propia (uso libre no comercial, sin copia ni modificación) — ver [LICENSE](LICENSE).
