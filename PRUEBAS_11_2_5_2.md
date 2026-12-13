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
