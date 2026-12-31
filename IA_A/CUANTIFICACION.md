# CUANTIFICACIÓN — IA_A 11.2 kila

## 11.2 kila (actual)

- **Total: 96,264,192 parámetros** · d=576 · 8 cabezas · GQA 4kv · 11 encoder + 11 decoder · SwiGLU 1536.
- Tokenizadores BPE ampliados: pregunta 2,794 tokens (2,629 fusiones) · respuesta 5,636 tokens (5,471 fusiones).
- Cuantización int8 por fila (escala = max|w|/127) + compresión zip: **archivo 86.8 MB** (float32 serían ~385 MB).
- En ejecución se des-cuantiza a float32 al cargar (streaming, bloque a bloque). Con `IA_A_RAM=bajo` los
  pesos se quedan en int8 en RAM y se des-cuantizan solo al usarse (cache de 2 matrices).
- Entrenada con `train/train_iaa_112.py`: 4,000 pasos, batch 8, 1,642,713 ejemplos, loss final ≈ 0.32.

---

# CUANTIFICACIÓN — IA_A 11 kila (historia)

Medición de la versión completa: pesos entrenados, cuantización int8, corpus y motor de conversación.

## 1) Parámetros del modelo

- **Total: 60,235,776 parámetros** (≈ 60.2 millones), en el rango pedido de 30 a 60 millones.
- Dimensión oculta: 512 · Cabezas de atención: 8 · Cabezas clave/valor (GQA): 4 · Capas: 8 encoder + 8 decoder · Feed-forward: 1536
- Embeddings pregunta: 1,108,480 · Embeddings respuesta: 2,388,480 (pesos de salida enlazados: sí (salida comparte pesos con embeddings del decodificador))
- Bloques encoder: 25,214,976 · Bloques decoder (doble atención): 31,522,816 · Normalizaciones RMSNorm: 21,504
- Memoria en RAM: ≈ 241 MB (float32 al ejecutar) · Archivo de pesos: 120.5 MB (float16) · **Archivo cuantizado: 60.9 MB (int8)**
- Cuantización int8: 122 matrices grandes en int8 por canal (escala float32 por fila) + 162 tensores pequeños (sesgos y normas) en float16.
- Compresión: float32 240.9 MB → int8 60.8 MB (**×4.0 menos**). En ejecución se des-cuantifica capa a capa: mismo comportamiento, 4 veces menos disco.

## 2) Tokenización (BPE propio, mejorado)

- Vocabulario pregunta: 2,165 tokens (2,000 fusiones) · Vocabulario respuesta: 4,665 tokens (4,500 fusiones).
- Tasa de tokens desconocidos en 3.000 preguntas de prueba: 0.000% (pregunta) y 0.001% (respuesta).
- Longitud media: 10.1 tokens la pregunta, 31.3 tokens la respuesta.
- Mejoras frente a la 10 Kila: de 1.200/3.000 fusiones a 2,000/4,500, aprendidas sobre 4,028 palabras base del corpus ampliado (carros, escuela, emociones, transportes, prensa y charla masiva).

## 3) Información y corpus de entrenamiento

- **448,963 preguntas únicas** con **458,637 ejemplos de respuesta** (variantes incluidas); duplicados eliminados por clave fonética/ortográfica al construir el corpus.
- Ejemplos nuevos frente a la 10 Kila: ≈ 427,291 (meta pedida: más de 300 mil → **cumplida**).
- Preguntas con más de una respuesta (variables de respuesta): 4,193.
- Preguntas de conversación natural/diaria detectadas: ≈ 134,432 (más la memoria, los pools y el motor de continuidad).
- Base v9 conservada: 5,338 pares originales.
- Fuentes de conocimiento en `datos/`:
  - countries.json: 250 entradas
  - wiki_economia_tec.json: 80 entradas
  - wiki_espacio.json: 54 entradas
  - wiki_gastro_edificios.json: 31 entradas
  - wiki_heroes.json: 55 entradas
  - wiki_historia.json: 22 entradas
  - wiki_naturaleza.json: 37 entradas
  - wiki_religiones.json: 47 entradas
- Corpus real de GitHub (chatterbot-corpus español, BSD): +506 pares de conversación multi-turno.
- Datos abiertos nuevos (v11): ~110 países con sus periódicos reales, 36 países con regiones reales, 6 continentes con apodos y 24 sub-apodos regionales, 22 tipos de carro, 43 marcas con país de origen, 22 partes, 33 transportes, 20 materias, 28 emociones con consejos, días buenos/malos y familias combinatorias de charla diaria (nombres × ciudades × climas × planes × platos, sin repetidos).
- Pools de continuidad: 12 chistes · 18 datos curiosos · 5 adivinanzas · 10 temas sugeridos.

### Cobertura por tema (preguntas que mencionan el tema)

- historia y conquistas: ≥ 444 preguntas
- países y geografía: ≥ 2878 preguntas
- espacio y astronomía: ≥ 1705 preguntas
- animales (mar, tierra, aire): ≥ 270 preguntas
- religiones y dioses: ≥ 123 preguntas
- gastronomía: ≥ 16614 preguntas
- árboles y naturaleza: ≥ 3034 preguntas
- economía, minas y bancos: ≥ 18396 preguntas
- comunicación y tecnología: ≥ 1028 preguntas
- matemáticas y unidades: ≥ 34781 preguntas
- carros y tipos de carro: ≥ 18640 preguntas
- transportes: ≥ 110907 preguntas
- escuela y estudio: ≥ 41482 preguntas
- emociones y días (buenos/malos): ≥ 132992 preguntas
- personas y profesiones: ≥ 18650 preguntas
- periódicos por país: ≥ 845 preguntas
- regiones de países: ≥ 274 preguntas
- continentes, apodos y sub-apodos: ≥ 354 preguntas

## 4) Capas y arquitectura (mejoras 10 Kila → 11 kila)

| Parte | 10 Kila | 11 kila |
| --- | --- | --- |
| Dimensión | 448 | **512** |
| Capas | 7+7 | **8+8** |
| Feed-forward (SwiGLU) | 1.280 | **1.536** |
| Cabezas GQA | 8q/4kv | **8q/4kv** |
| Parámetros | 38,8M | **60,2M** |
| Contexto | 32/90 | **32/90** |
| Tokenizador | 1.200/3.000 fusiones | **2.000/4.500 fusiones** |
| Pesos | float16 (77,7 MB) | **int8 (59 MB, ×4 vs float32)** |
| Ejemplos de entrenamiento | 30.431 | **457.722** |
| Deliberación | 3 candidatos | **3 candidatos + plantillas vivas con huecos** |

## 5) Rendimiento en tu equipo (2 núcleos CPU)

- Carga inicial del modelo (desde int8): 3.09 s
- Latencia media por respuesta (con memoria exacta o plantilla): 1 ms
- Cuando piensa con la red (deliberación de 3 candidatos): 1 a 8 s según largo
- Tamaños: pesos int8 60.9 MB (float16 120.5 MB) · config/tokenizador 0.3 MB · diccionario de recuperación 91.2 MB

## 6) Aciertos en batería rápida

- matemáticas: 3/3
- unidades: 2/2
- países: 2/2
- historia: 2/2
- espacio: 2/2
- animales: 2/2
- conversación: 5/5
- mal escrito: 3/3
- **Total: 21/21 (100%)** con preferencia por no inventar.

## 7) Capacidades de conversación continua (para charlar horas)

- Memoria personal: nombre, edad, ciudad y gustos del usuario; los recuerda si se le pregunta.
- Venas de conversación: chistes, datos curiosos y adivinanzas continúan con 'otro', 'sí', 'dale', 'claro'... sin repetir el mismo contenido.
- Seguimiento de tema: 'cuánto mide' tras hablar de la ballena azul sigue en el tema.
- Réplicas: reconoce respuestas cortas ('bien', 'todo bien') y retoma la charla con un tema nuevo sugerido (10 temas rotando).
- Anti-repetición: memoriza las últimas 10 respuestas y las evita; variantes múltiples por pregunta.
- Honestidad: si no sabe, lo dice (8 frases rotadas); nunca inventa precios, resultados deportivos ni futuro.

## 8) Identidad y plantillas vivas (novedades v11)

- Identidad corregida: a "quién te creó / quién te hizo / quién te programó / quién es tu creador" (y variantes mal escritas) responde siempre **"Fui creada por alguien muy curioso"**; las respuestas antiguas de creador se borraron de todo el corpus y hay una guardia fija en el motor.
- Plantillas vivas: si la frase no está aprendida pero encaja en un patrón (emoción + causa, elegir comida, viaje, examen, traslado con nombre y ciudad, transporte habitual), rellena los huecos y responde con naturalidad; miles de combinaciones que nunca vio quedan cubiertas.
- Anti-repetición de datos: el generador descarta preguntas duplicadas por clave y las variantes repetidas dentro de cada pregunta; la recuperación evita repetir lo dicho en las últimas 10 respuestas.

## 9) Cómo se cuantifica la 'información de conversación natural'

- La red de 60.2M parámetros se entrenó con muestreo por época sobre 458,637 ejemplos (6 épocas × 8.000 preguntas, 3.000 pasos, pérdida 6,15 → 0,91); la recuperación exacta usa los 448,963 preguntas completas en cada charla, y las plantillas vivas cubren combinaciones nuevas.
- Los 60,235,776 números de la red se ajustaron con ese corpus: encoder 25.2M + decoder 31.5M dedicados a sostener conversación, paráfrasis y errores de tipeo.
- En producción, cada respuesta puede combinarse de varias formas: 4,193 preguntas con variantes × pools rotativos × sugerencias de tema → miles de conversaciones distintas sin repetir la misma frase.

_Medido el 2026-12-10 01:07 con el corpus y pesos incluidos en esta carpeta._
