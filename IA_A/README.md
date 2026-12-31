# IA_A 11.2 kila

IA_A es una IA conversacional en español hecha a mano: transformer pequeño que se
entrena con PyTorch y responde solo con NumPy (ideal para PC modestas, Termux o Android).

## Novedades de la 11.2 kila

- **96.264.192 parámetros** (11.1: 60,2M): d 512 → 576, 11 encoder + 11 decoder,
  SwiGLU 1.536, GQA 8q/4kv, RoPE. Expansión net2net desde la 11.1: nada se
  re-entrena desde cero y las 3 capas nuevas por lado nacen como identidad.
- **Tokenización mejorada**: BPE 2.629 fusiones (pregunta) y 5.471 (respuesta),
  aprendidas del corpus v7 sin romper las viejas.
- **1.642.713 ejemplos** de entrenamiento: 448.968 originales + 1.193.745 nuevos
  (paráfrasis + familias creativas: invenciones, sueños, opiniones, hipótesis).
- Pesos **int8 comprimidos** (86,8 MB) y modo **RAM bajo** (`IA_A_RAM=bajo`):
  pesos int8 en RAM, des-cuantización perezosa con cache de 2 matrices.
- Deliberación más creativa (temperaturas 0.8/1.0/1.2) y `gate` 0.28: usa más su
  red neuronal antes de decir "no lo sé".

---

# IA_A 11 kila (historia)

La **11 kila** fue el salto más grande hasta entonces: **60,2 millones de parámetros** (10 Kila: 38,8M),
**457.722 ejemplos** sin repetidos (10 Kila: 30.431), pesos **cuantizados a int8** (59 MB, 4× menos
que float32), **plantillas vivas** que responden combinaciones que nunca vio, e identidad nueva.

## Cómo responde (arquitectura híbrida, como los chatbots modernos)
1. **Identidad fija**: "quién te creó / quién te hizo / quién te programó / quién es tu creador"
   (y variantes mal escritas) → **"Fui creada por alguien muy curioso."** Las respuestas viejas
   de creador se borraron de todo el corpus y hay una guardia fija en el motor.
2. **Herramientas exactas**: cálculos y conversiones los resuelve una regla matemática (nunca falla).
3. **Corrección de ortografía**: atajos de chat (ola, kiero, xq, dnde, keda, kien...) más corrección
   fonética (b/v, h muda, ll/y, c/s/z, k/q) con distancia de edición.
4. **Memoria personal**: guarda tu nombre, edad, ciudad y gustos durante la charla y los recuerda.
5. **Continuidad**: "otro", "sí", "dale" siguen la vena (chiste, dato, adivinanza) sin repetir;
   si respondes corto ("bien"), retoma la charla y propone temas nuevos.
6. **Recuperación exacta**: 448.051 preguntas aprendidas con sus variantes, tolerando artículos
   y palabras de relleno ("dime dónde queda chile" → responde al instante).
7. **Plantillas vivas (nuevo)**: si la frase no está aprendida pero encaja en un patrón
   (emoción + causa, elegir comida, viaje, examen, traslado con nombre y ciudad, transporte
   habitual), rellena los huecos y responde con naturalidad.
8. **Red neuronal**: si nada de lo anterior aplica, el transformer genera con deliberación
   (3 candidatos con distinta temperatura y elige el mejor). Si su seguridad es baja, dice
   honestamente "no lo sé" con frases rotadas, en vez de inventar.

## Qué cambió respecto a la 10 Kila

### 1) Arquitectura: más capas y más dimensión (misma familia LLaMA/Gemma)
| Parte | 10 Kila | 11 kila |
| --- | --- | --- |
| Normalización | RMSNorm pre-norm | RMSNorm pre-norm |
| Posiciones | RoPE | RoPE |
| Feed-forward | SwiGLU 1.280 | **SwiGLU 1.536** |
| Atención | GQA 8q/4kv | GQA 8q/4kv |
| Capas | 7 encoder + 7 decoder | **8 encoder + 8 decoder** |
| Dimensión | 448 | **512** |
| Parámetros | 38,8M | **60,2M** |
| Pesos en disco | float16 (77,7 MB) | **int8 (60,8 MB; ×4 vs float32)** |
| Tokenizador | 1.200/3.000 fusiones | **2.000/4.500 fusiones** |
| Contexto | 32 / 90 | 32 / 90 |
| Deliberación | 3 candidatos | **3 candidatos + plantillas vivas** |

### 2) Muchísimo más datos, sin repetidos (+427.291 ejemplos nuevos)
- **Charla diaria masiva** (familias combinatorias únicas): buenos días por nombre/ciudad/destino/
  transporte, tardes después de cada par de materias, noches con lo bueno y lo malo del día,
  planes de fin de semana y de semana, hora por hora, clima y plan, cumpleaños por día/mes,
  ahorro con la cuenta calculada, desayuno/almuerzo/cena, salud diaria, mascotas, deporte, ocio,
  compras con sumas exactas, trabajo y profesiones.
- **Carros**: 22 tipos con explicación y uso, 43 marcas con su país real, 22 partes del auto,
  recomendaciones por uso, mantenimiento por kilometraje, síntomas comunes y tiempo de viaje
  calculado (km ÷ velocidad).
- **Transportes**: 33 tipos (mar, tierra, aire y ciudad) con consejos, comparaciones entre pares
  y charla de trayectos por ciudad, destino y hora.
- **Escuela**: 20 materias con qué se aprende, útiles, exámenes por materia, notas con respuesta
  según el puntaje, recreo con amigos, estudiar en pareja y tareas.
- **Emociones, días y personas**: 28 emociones con frase de apoyo y consejo, humores, 40 eventos
  de día bueno y 40 de día malo con su consuelo, 40 profesiones, cómo animar a alguien y cómo
  hablar de lo que te hizo otro ("me siento triste porque perdí el bus").
- **Prensa global**: periódicos reales de ~110 países (El Comercio, El País, Le Monde, The New York
  Times, Yomiuri Shimbun...), con pregunta directa e inversa.
- **Regiones, continentes y apodos**: regiones reales de 36 países, continentes con sus apodos
  (Viejo Continente, Nuevo Mundo, continente blanco, cuna de la humanidad...) y 24 sub-apodos
  (Latinoamérica, el Cono Sur, el Magreb, el Cuerno de África, Escandinavia, los Balcanes,
  el Benelux, Polinesia, Melanesia, Micronesia, el Cáucaso...).
- **Conocimiento previo conservado**: base original v9, Wikipedia en español (376 extractos de
  historia, espacio, animales, religiones, gastronomía, economía, héroes), 243 países de GitHub
  y el corpus chatterbot-corpus español (BSD).
- **Sin repetidos**: deduplicación por clave ortográfica/fonética al construir el corpus;
  respuestas duplicadas dentro de una pregunta eliminadas.

### 3) Cuantización a int8 (nuevo)
- 122 matrices grandes (embeddings + lineales) cuantizadas por canal con escala float32 por fila;
  sesgos y normas pequeñas quedan en float16.
- Archivo: 240,9 MB float32 → **60,8 MB int8 (×4,0)**. En ejecución se des-cuantifica capa a
  capa con NumPy: mismo comportamiento, 4 veces menos disco.
- `cuantizar_int8.py` regenera `IA_A_int8.npz`; el motor lo prefiere automáticamente si existe.

### 4) Tokenización mejorada
- 2.000 fusiones para preguntas y 4.500 para respuestas, aprendidas de las palabras más frecuentes
  del corpus completo (que ahora incluye carros, escuela, emociones, transportes, prensa y charla).
- Tasa de tokens desconocidos: **0,000% en preguntas** y 0,001% en respuestas (medido en 3.000
  preguntas de prueba). Longitud media: 10,1 tokens la pregunta, 31,3 la respuesta.

## Archivos
| Archivo | Para qué |
| --- | --- |
| `IA_A.py` | El programa: conversa con NumPy (no necesita PyTorch); carga int8 si existe |
| `IA_A_int8.npz` | **Pesos cuantizados a int8 (el archivo que usa el motor)** |
| `IA_A.npz` + `IA_A.json` | Pesos en float16 y config/tokenizadores (fuente para re-cuantizar) |
| `dialogos.json` | 448.051 preguntas con sus variantes (457.722 ejemplos) |
| `base.json` / `mayus.json` / `pools.json` | Base original, mayúsculas y pools de continuidad |
| `crear_v12.py` | Reconstruye `dialogos.json` (base v10 + GitHub + módulos v11 + identidad) |
| `conv_carros.py`, `conv_transporte.py`, `conv_escuela.py` | Generadores temáticos nuevos |
| `conv_emociones.py`, `conv_prensa.py`, `conv_masiva.py` | Emociones/días, prensa/regiones/continentes y charla masiva |
| `entrenar_v12.py` | Entrena el modelo de 60M (PyTorch, por bloques con checkpoint) |
| `cuantizar_int8.py` | Cuantiza los pesos a int8 |
| `cuantificar.py` / `CUANTIFICACION.md` | Mide y documenta la cuantificación del modelo |
| `pruebas.py` | Batería de pruebas: conocimiento, ortografía, herramientas, charla |
| `datos/`, `fuentes/` | Países (GitHub) y Wikipedia en español; corpus chatterbot-es |

## Cómo usar
```bash
python IA_A.py            # chat interactivo ('reset' borra memoria, 'salir' termina)
python IA_A.py decir ...  # una pregunta directa
python pruebas.py         # corre la batería de pruebas
python cuantificar.py     # regenera CUANTIFICACION.md con medidas nuevas
```

## Cómo reentrenar o ampliar
1. Agrega datos: edita los `conv_*.py` (o crea uno nuevo con `agregar(reg)`) y corre
   `python crear_v12.py` — el deduplicador garantiza cero repetidos.
2. Entrena por bloques (el checkpoint permite reanudar):
   `python entrenar_v12.py 6 370 8000 16` tantas veces como haga falta hasta 3.000 pasos.
3. Cuantiza: `python cuantizar_int8.py`.
4. Verifica: `python pruebas.py` y `python cuantificar.py`.

## Créditos y fuentes
- Datos de países: repositorio [mledoze/countries](https://github.com/mledoze/countries) (ODbL).
- Conversación: [chatterbot-corpus](https://github.com/gunthercox/chatterbot-corpus) español (BSD).
- Conocimiento: extractos introductorios de Wikipedia en español (CC BY-SA) en `datos/wiki_*.json`.
- Periódicos y regiones: nombres reales curados a mano (períodicos de cada país, regiones/estados/
  departamentos, apodos de continentes y sub-apodos regionales de conocimiento común).
- Todo el código y la arquitectura de IA_A: proyecto propio (v9 → v10 → 10 Kila → 11 kila).

## Límites honestos
- Es un modelo de bolsillo: sabe lo que le enseñaron, no navega internet ni ve el clima en vivo.
- El clima de cada ciudad se describe "cómo suele ser", no el pronóstico de hoy.
- Las fechas y cifras son aproximadas; si no sabe algo, lo dice en vez de inventar.
