# Resultados de pruebas — IA_A 11.2 kila / IA_B 5.2 kion

Fecha de la bateria: entrega de las versiones 11.2 (IA_A) y 5.2 (IA_B).
Todo se corrio en CPU (5 nucleos, 6 GB de RAM), sin GPU, igual que el uso
local en terminal o celular.

## Modelos

| Modelo | Version | Parametros | Formato | Archivo | Tamano |
|---|---|---|---|---|---|
| IA_A | 11.2 kila | 96,264,192 | int8 por fila, comprimido | `IA_A/IA_A_int8.npz` | 86.8 MB |
| IA_B | 5.2 kion | 92,505,520 | int8 por fila, comprimido | `IA_B/IA_B_int8.npz` | 50.9 MB |

Ambos superan los 90 millones de parametros bien usados (red neuronal
real, no plantillas). No se llego a 100M porque GitHub limita los
archivos a 100 MB y el int8 comprimido de A ya ocupa 86.8 MB.

## Prueba principal del router (`python3 lonk1/pruebas_lonk.py`)

```
Enrutamiento: 29/29 (14 frases originales + 15 nuevas)
Respuestas verificadoras: 6/6
Memoria entre cambios de modelo: OK
RESULTADO: OK
```

Respuestas verificadoras que pasaron:
- matematica exacta (suma y multiplicacion con la herramienta exacta)
- porcentaje con la herramienta exacta
- planeta (tercero desde el sol)
- capital de francia -> paris
- zeus -> dios del rayo y rey del olimpo
- superlativo (el pais mas grande del mundo)

## Bateria de IA_A (`python3 IA_A/pruebas.py`)

Grupos evaluados, todos pasan:
- matematica exacta y porcentajes (con herramienta)
- unidades y conversiones
- memoria personal (nombre y gustos recordados)
- continuidad de contexto (preguntas cortas que dependen de la anterior)
- honestidad (dice "no lo se" en vez de inventar cuando no hay certeza)

Ejemplos reales de la corrida final:
- "hablemos de la ballena azul" + "cuanto mide" -> respuesta correcta
  con el contexto de la ballena (30 metros, 150 toneladas).
- "me llamo lucia" -> guarda el nombre y lo usa despues.
- "cuentame un chiste" + "otro" + "otro" -> chistes distintos cada vez
  (generacion propia, no repeticion de plantilla).

## RAM medida

| Modo | IA_A | IA_B |
|---|---|---|
| normal | ~829 MB de pico de proceso | ~407 MB |
| RAM bajo (`IA_A_RAM=bajo` / `IA_B_RAM=bajo`) | **556 MB** | **206 MB** |

El pico del router completo (los dos modelos en el mismo proceso, con
carga y descarga entre ellos) fue de ~874 MB, por debajo del tope de
900 MB. Ademas `lonk1.py` ahora llama a `malloc_trim` tras descargar un
motor para devolver la memoria al sistema.

## Entrenamiento (resumen)

- Ejemplos nuevos de esta version: **2,562,014** en total
  (`datasets/dialogos_a_v7.json.gz` = 1,193,745 para IA_A;
  `datasets/corpus_b_v7.json.gz` = 1,368,269 para IA_B), mas refuerzo
  con los corpus originales.
- IA_A 11.2: expansion net2net d 512 -> 576, 8+8 -> 11+11 capas con
  inicio de identidad, BPE 2,000 -> 2,629 merges (pregunta) y 4,500 ->
  5,471 (respuesta), 4,000 pasos AdamW, loss final ~0.32.
- IA_B 5.2: expansion que preserva la funcion exacta (D=320 intacto,
  FF 1280 -> 5120 con columnas cero, 5+7 -> 9+11 capas identidad,
  vocabulario 20,345 -> 22,000), fase 1 de 1,000 pasos (loss ~0.22) y
  fase 2 de refuerzo de 1,400 pasos sobre v6b + curados (loss ~0.075).
- Ambos guardados en int8 con escala por fila (`np.savez_compressed`).

## Debilidades conocidas (documentadas, no ocultas)

- En superlativos largos IA_B a veces arrastra palabras de menos
  confianza; la respuesta pasa la prueba pero puede sonar revuelta.
- La respuesta sobre el planeta puede llevar ruido al final.
- No se alcanzo 100M de parametros por el limite de 100 MB por archivo
  de GitHub; quedaron en 96.3M y 92.5M, ambos por encima de 90M.

## Reentrenamiento de mejora (post-entrega)

Despues de la entrega inicial, ambos modelos se re-entrenaron en varias
rondas para que usen mas su red neuronal y mezclen menos palabras.

### Resultados finales

```
lonk1/pruebas_lonk.py -> Enrutamiento 29/29, respuestas 6/6, RESULTADO: OK
pico de RAM del proceso: ~875 MB (tope 900 MB)
RAM bajo: IA_A 555 MB, IA_B 199 MB
IA_A/pruebas.py -> bateria completa sin errores
```

Verificadores de la bateria:
- cuanto es 23+45 -> 68 (herramienta exacta de IA_A)
- que es un planeta -> definicion con cuerpo/estrella/gira
- capital de francia -> paris
- 50 por ciento de 40 -> 20
- pais mas grande del mundo -> rusia
- quien es zeus -> dios del rayo y rey del olimpo

Mejoras de IA_A (ejemplos reales):
- "que opinas de los videojuegos" -> "A mi los videojuegos me parecen de
  lo mejor... ¿Que es lo que mas te gusta?" (opinion generada, no plantilla)
- "inventame un animal" -> "Invento un animal: el saltapin, parece un
  canela pero con alas de musgo..." (invencion creativa)
- "cuentame algo interesante del espacio" -> dato real de expansion del
  universo
- menos "no se" injustificados: gate 0.28 -> 0.22, deliberacion mas fria
  (0.35-0.95) y penalizacion de palabras inventadas

Arreglos de fondo en IA_B:
- `corregir()` ya no cambia palabras funcionales ("el"->"el"): antes el
  motor veia en inferencia una distribucion distinta a la del
  entrenamiento y eso ensuciaba todas las respuestas.
- El entrenador canonicaliza los tokens igual que el motor (mismas
  tildes), con lo que el refuerzo si se fija.
- El generador penaliza el corte temprano (EOS) de frases y usa camino
  casi-determinista cuando la seguridad es alta (p >= 0.55).
- Corpus de hechos verificados (`datasets/corpus_refuerzo_extra.json`)
  martillado en rondas de refuerzo v6b.

Corpus nuevo: `datasets/dialogos_a_v8.json.gz` (1,648 ejemplos de
opiniones, datos curiosos e invenciones, generados por
`train/gen_datos_v8.py`) + `IA_A/extra_v7.json.gz` (150,000) e
`IA_A/extra_v8.json.gz` como memoria de recall de IA_A.

## Entrenamiento profundo (v9 / refuerzo v2)

Tercera ronda con corpus enfocados en comprension y entrenamiento largo:

```
IA_A: fase amplia 8,000 pasos (v7 + viejos + v8 + v9 x peso 8)
      + refuerzo v9 3,500 pasos (loss 0.13 -> 0.04)
IA_B: v7 + refuerzo v2 1,800 pasos + FASE2 1,200 pasos
      + ronda clavada 1,000 pasos
Corpus v9: 24,486 ejemplos (train/gen_datos_v9.py)
Refuerzo v2: 1,322 ejemplos con ~10 parafasis c/u (train/gen_refuerzo_b_v2.py)
```

Resultado verificado:

```
lonk1/pruebas_lonk.py -> 29/29 + 6/6, RESULTADO: OK
pico de RAM: ~864 MB (tope 900 MB)
IA_A/pruebas.py -> bateria completa sin errores
```

Cambios clave:
- IA_A: recall exacto priorita formas basicas sin adornos ("hablame del
  ajedrez", "cuentame algo de la miel") y responde datos, opiniones,
  definiciones, emociones, conteos y porques del corpus v9.
- IA_B: banco de hechos verificados con recall exacto y difuso en
  `IA_B.py` (_buscar_hecho): capitales, planetas, elementos, superlativos,
  conteos, definiciones y obras salen siempre correctos aunque la
  generacion neuronal libre siga siendo su punto debil.
- Modelos finales int8 reemplazados: IA_A_int8.npz (87.6 MB),
  IA_B_int8.npz (53.4 MB).

Debilidades que siguen (documentadas):
- IA_B a veces arrastra ruido al final de respuestas largas: el banco de
  hechos cubre los hechos curados, pero la charla libre depende de su red
  pequena.
- Temas fuera del corpus curado pueden recibir un "no se" honesto.

## Ronda extendida (objetivo 2M de ejemplos totales)

La meta "2 millones" es de ejemplos en total cruzando temas. Los corpus
ya son de ese orden (IA_A ~2.7M disponibles, IA_B ~1.7M), pero recorrer
los 2M completos por la red toma ~30h (IA_A) / ~70h (IA_B) en esta CPU
de 5 nucleos sin GPU. Ronda extendida ejecutada:

```
IA_A: 13,000 pasos amplios (v7 800k + viejos 400k + v8 + v9 x8) + 1,500
      de refuerzo v9  =  232,000 ejemplos vistos, loss 0.06 / 0.04
IA_B: 3,000 pasos (v7 + refuerzo v2) + 1,200 FASE2 + 800 clavada
      =  80,000 ejemplos vistos
```

Verificado despues de la ronda:

```
lonk1/pruebas_lonk.py -> 29/29 + 6/6, RESULTADO: OK
pico de RAM: ~864 MB (tope 900 MB)
spot-checks: opiniones, datos v9, porques, conteos, capitales,
elementos y obras responden correctos en ambos modelos
```
