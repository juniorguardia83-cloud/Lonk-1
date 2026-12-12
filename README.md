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
                    │ 11.1 kila    │  │ 5.1 kion     │
                    │ 60.2M params │  │ 30.7M params │
                    │ int8 (60 MB) │  │ float16 (59MB)│
                    └─────────────┘  └─────────────┘
```

| Modelo | Rol | Arquitectura | Parámetros | Peso |
|---|---|---|---|---|
| **IA_A 11.1 kila** | diálogos, memoria personal, emociones, planes, matemática exacta | Transformer estilo LLaMA (RMSNorm, RoPE, SwiGLU, GQA 8q/4kv, 8+8 capas, d=512) | 60,235,776 | int8 ≈ 60 MB |
| **IA_B 5.1 kion** | conocimiento general: espacio, historia, mitología, religión, países, animales, agencias, empresas, IA | Transformer NumPy puro con backprop manual (encoder 5 / decoder 7, D=320, H=4) | 30,719,542 | float16 ≈ 59 MB |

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

## Uso en cualquier terminal (Termux, bash, zsh, Windows Terminal…)

```bash
pip install numpy          # único requisito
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
  Debilidad conocida: los superlativos largos ("el pais mas grande del
  mundo") a veces salen revueltos en IA_B; es el límite real de 30M de
  parámetros y queda documentado en vez de ocultarse.
- Memoria entre cambios de modelo: ✓ (nombre recordado tras ir y volver).
- Pico de RAM del proceso completo: **~750 MB** (tope 900 MB).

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
lonk1/     interfaz de terminal + enrutador + pruebas + comunidad
IA_A/      motor, pesos int8, tokenizadores, diálogos
IA_B/      motor NumPy, pesos float16, vocabulario
train/     scripts de entrenamiento y generación de datos
datasets/  corpus de entrenamiento (v5, v6 y diálogos nuevos)
```

## Requisitos

- Python 3.8+ y NumPy. Sin GPU: todo corre en CPU, incluso en un teléfono.
- En Termux: `pkg install python && pip install numpy`.

## Comunidad: Lonk mejora con tus conversaciones (opt-in)

La primera vez que abres el chat se te pregunta **una sola vez** si quieres
ayudar a mejorar Lonk-1. Si autorizas, no tienes que hacer nada más:

1. Cada conversación se guarda **en tu equipo** (`lonk1/datos_comunidad/`).
   Nada sale de ahí sin anonimizar.
2. Antes de salir del equipo TODO se limpia: correos, teléfonos, URLs, edades,
   nombres ("me llamo X" y también el nombre en frases posteriores, gracias a
   una lista de nombres ya vistos) y lugares ("vivo en X").
3. Cada **10 conversaciones nuevas** el envío se dispara **solo**:
   - camino normal: se abre tu navegador con un issue de GitHub ya rellenado
     (en Termux usa `termux-open-url`) y tu único paso es presionar Submit;
   - si exportas `GITHUB_TOKEN` (tu propio token con permiso de issues),
     el issue se crea vía API sin abrir nada — cero interacción.
4. Todo se puede controlar: `/auto off` apaga el envío automático,
   `/datos` muestra el estado, `/enviar` fuerza el envío y `/borrar_datos`
   borra todo el registro local.

Tratamiento de datos conforme a la Ley N° 29733 (Perú): consentimiento
informado, finalidad declarada (solo mejorar los modelos) y retirada del
consentimiento en cualquier momento.

## Licencia

MIT — ver [LICENSE](LICENSE).
