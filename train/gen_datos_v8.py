# -*- coding: utf-8 -*-
"""Genera el corpus v8 de IA_A: opiniones por tema, datos curiosos por tema e
invenciones creativas. Es un corpus chico y enfocado (varios miles de ejemplos)
para ensanchar lo que la red puede generar sin repetir plantillas literalmente.
Salida: datasets/dialogos_a_v8.json.gz + IA_A/extra_v8.json.gz (para recall)."""
import os, sys, json, gzip, random

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'IA_A'))
from IA_A import qtok

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
random.seed(811)

DATOS = {
    "los agujeros negros": ["los agujeros negros tienen una gravedad tan fuerte que ni la luz escapa de ellos.",
        "en el centro de nuestra galaxia hay un agujero negro gigante llamado sagitario a."],
    "el sol": ["el sol es tan grande que cabrian mas de un millon de tierras dentro de él.",
        "la luz del sol tarda unos 8 minutos en llegar hasta nosotros."],
    "la luna": ["la luna se aleja de la tierra unos 3.8 centimetros cada año.",
        "en la luna tus pisadas durarian millones de años: alli no hay viento ni lluvia."],
    "marte": ["marte tiene el volcan mas grande del sistema solar: el olympus mons.",
        "un dia en marte dura casi lo mismo que un dia en la tierra."],
    "jupiter": ["jupiter es tan grande que dentro cabrian todos los demas planetas juntos.",
        "la gran mancha roja de jupiter es una tormenta mas grande que la tierra."],
    "los pulpos": ["los pulpos tienen tres corazones y sangre azul.",
        "los pulpos pueden cambiar de color y de textura en menos de un segundo."],
    "los tiburones": ["los tiburones existian antes que los arboles, hace unos 400 millones de años.",
        "los tiburones no pueden nadar hacia atras: sus aletas no se doblan al reves."],
    "los delfines": ["los delfines duermen con media parte del cerebro a la vez para seguir respirando.",
        "los delfines se ponen nombres entre ellos con silbidos unicos."],
    "las ballenas azules": ["la ballena azul puede pesar lo mismo que unos 30 elefantes.",
        "el corazon de una ballena azul es tan grande como un auto pequeno."],
    "las abejas": ["las abejas bailan para decirse donde hay flores.",
        "para hacer un kilo de miel, las abejas visitan millones de flores."],
    "la torre eiffel": ["la torre eiffel crece unos 15 centimetros en verano por el calor.",
        "la torre eiffel se mueve con el viento mas de lo que parece: se balancea unos centimetros."],
    "el amazonas": ["el rio amazonas lleva mas agua que los siete rios siguientes juntos.",
        "en el amazonas viven delfines de rio de color rosado."],
    "el sahara": ["el desierto del sahara es casi tan grande como toda la plataforma completa de estados unidos.",
        "hace miles de años el sahara era una zona verde con lagos."],
    "los volcanes": ["hay volcanes bajo el mar que forman islas nuevas con el tiempo.",
        "la roca fundida de un volcan puede llegar a mas de mil grados."],
    "los dinosaurios": ["los dinosaurios vivieron en la tierra durante mas de 160 millones de años.",
        "las aves actuales son parientes directos de los dinosaurios."],
    "la antartida": ["la antartida es el mayor desierto del mundo: casi no llueve alli.",
        "bajo el hielo de la antartida hay lagos que llevan miles de años sellados."],
    "el ajedrez": ["el ajedrez tiene mas jugadas posibles que atomos hay en el universo observable.",
        "el ajedrez nacio hace mas de 1500 años y hoy se juega en todo el mundo."],
    "el chocolate": ["el chocolate viene de una semilla: los granos de cacao.",
        "los antiguos mayas tomaban cacao como bebida especial de celebracion."],
    "el cafe": ["el cafe es una de las bebidas mas tomadas del planeta.",
        "el aroma del cafe viene de mas de 800 compuestos distintos."],
    "los gatos": ["los gatos duermen entre 12 y 16 horas al dia.",
        "los gatos ronronean a una frecuencia que ayuda a relajar a quienes los escuchan."],
    "los perros": ["el olfato de un perro es miles de veces mas sensible que el nuestro.",
        "los perros entienden muchas palabras pero leen mejor nuestras emociones."],
    "la lluvia": ["cada gota de lluvia nace alrededor de una particula diminuta: polvo, sal o polen.",
        "huele a tierra despues de la lluvia por un compuesto que se llama petricor."],
    "los arcoiris": ["un arcoiris en realidad es un circulo completo: desde un avion se ve entero.",
        "nadie ve el mismo arcoiris: cada ojo recibe luz de gotas distintas."],
    "las piramides de egipto": ["la gran piramide fue la construccion mas alta del mundo durante miles de años.",
        "las piramides se alinean con precision asombrosa con los puntos cardinales."],
    "la muralla china": ["la muralla china suma miles de kilometros contando todas sus ramas.",
        "la muralla china no se ve a simple vista desde la luna: es un mito."],
    "leonardo da vinci": ["leonardo da vinci escribía sus notas en espejo: de derecha a izquierda.",
        "leonardo diseño maquinas voladoras siglos antes de los aviones."],
    "marie curie": ["marie curie fue la primera persona en ganar dos premios nobel de ciencias.",
        "los cuadernos de marie curie siguen tan radiactivos que se guardan con proteccion."],
    "albert einstein": ["einstein publico su teoria de la relatividad con solo 26 años.",
        "einstein tocaba el violin y decia que le ayudaba a pensar."],
    "el oceano": ["conocemos mejor la superficie de la luna que el fondo de nuestro oceano.",
        "el oceano produce mas de la mitad del oxigeno que respiramos."],
    "el cuerpo humano": ["el cuerpo humano tiene mas de 600 musculos.",
        "tu cuerpo produce millones de celulas nuevas cada segundo."],
}

OPINIONES = ["los videojuegos", "la musica", "el futbol", "los gatos", "los perros", "la pizza",
    "el chocolate", "leer", "viajar", "cocinar", "la lluvia", "el mar", "la montaña",
    "las peliculas", "las series", "el cafe", "el te", "estudiar", "la escuela", "el trabajo",
    "los lunes", "los fines de semana", "la navidad", "el invierno", "el verano", "la primavera",
    "el otono", "las fiestas", "el rock", "el pop", "la ciencia", "la historia", "las matematicas",
    "la tecnologia", "los celulares", "el internet", "la inteligencia artificial", "los robots",
    "el espacio", "los animales", "las plantas", "los libros", "el arte", "la fotografia",
    "el deporte", "correr", "nadar", "el basquetbol", "la natacion", "el ciclismo"]

INVENCIONES = {
    "un animal": ["mitad {a} y mitad {b}, vive en {l} y hace {s} cuando esta contento",
        "parece un {a} pero con alas de {b} y vive escondido entre {l}"],
    "una mascota": ["una bolita peluda de color {c} que ronronea en {l} y adora comer {a}"],
    "un planeta": ["un planeta de color {c} con dos lunas, rios de {a} y montañas que cantan con el viento"],
    "un aparato": ["una caja del tamano de una mano que traduce {a} a idioma de {b} y además sirve de linterna"],
    "un deporte": ["se juega con pelota de {a}: hay que lanzarla al aro sin dejar de botarla cantando"],
    "un postre": ["un postre frio de {a} con crocante de {b} y una sorpresa escondida en el centro"],
}

NOMBRES = ["zorlun", "mequino", "brontigo", "felunio", "tarugo", "lumifin", "corvino", "nublar",
    "pingorrio", "saltapin", "duraznillo", "tronquillo", "celestino", "mojarron", "picaflor"]
ADJ = ["manzana", "nube", "tornado", "miel", "cristal", "algodon", "trueno", "canela", "musgo", "neon"]
LUGARES = ["los techos de la ciudad", "las lagunas heladas", "los bosques de bambu", "las cuevas de sal",
    "los tejados rojos", "las dunas de arena rosa", "los jardines colgantes", "la orilla del mar"]
SONIDOS = ["una cancioncita", "un estornudo elegante", "un aplauso con las orejas", "un silbido feliz"]
COLORES = ["celeste", "esmeralda", "violeta", "dorado", "coral", "turquesa"]

PREFIJOS = ["", "Oye, ", "Mira, ", "Sabes, ", "Por favor, ", "Ey, ", "Dime, ", "Un dato: "]
SUFIJOS = ["", " de verdad", " si puedes", " pls", " gracias", " ok", " cuando puedas"]
OP_PREG = ["que opinas de {t}", "que piensas de {t}", "que te parecen {t}", "como ves {t}"]
OP_RESP = ["A mi {t} me parecen de lo mejor: no puedo probarlo todo, pero me encanta cuando la gente lo disfruta. ¿Que es lo que mas te gusta?",
    "La verdad {t} me parece un tema genial: cada quien le encuentra su sabor. ¿Tu que opinas?",
    "Me gustan {t}: hay de todo, para cada gusto. ¿Cual es tu favorito?",
    "{t} me parece un buen tema de charla: siempre hay algo nuevo que descubrir. ¿Te va tanto como a mi?"]
DATO_PREG = ["cuentame algo interesante de {t}", "cuentame algo de {t}", "dime un dato curioso de {t}",
    "que sabes de {t}", "hablame de {t}", "ensename algo curioso de {t}"]

def cap(s):
    return s[0].upper() + s[1:] if s else s

def generar():
    pares = []
    for t, hechos in DATOS.items():
        for pq in DATO_PREG:
            for pref in PREFIJOS[:4]:
                for h in hechos:
                    pares.append((pref + pq.format(t=t), cap(h)))
    for t in OPINIONES:
        for pq in OP_PREG:
            for r in OP_RESP:
                pares.append((random.choice(PREFIJOS[:3]) + pq.format(t=t), r.format(t=t)))
    for objeto, plantillas in INVENCIONES.items():
        for _ in range(220):
            plant = random.choice(plantillas)
            resp = ("Invento " + objeto + ": el " + random.choice(NOMBRES) + ", " +
                    plant.format(a=random.choice(ADJ), b=random.choice(ADJ), l=random.choice(LUGARES),
                                 s=random.choice(SONIDOS), c=random.choice(COLORES)) +
                    ". ¿Como lo llamas tu?")
            q = random.choice(["inventame " + objeto, "inventa " + objeto, "crea " + objeto,
                               "imaginame " + objeto]) + random.choice(SUFIJOS[:4])
            pares.append((q, resp))
    for t, hechos in DATOS.items():
        for pq in DATO_PREG[:3]:
            for suf in SUFIJOS[1:5]:
                pares.append((pq.format(t=t) + suf, cap(random.choice(hechos))))
    vistos, salida = set(), []
    for q, a in pares:
        k = " ".join(qtok(q))
        if k in vistos:
            continue
        vistos.add(k)
        salida.append({"q": q, "a": a})
    random.shuffle(salida)
    return salida

def main():
    salida = generar()
    with gzip.open(os.path.join(RAIZ, "datasets", "dialogos_a_v8.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False)
    with gzip.open(os.path.join(RAIZ, "IA_A", "extra_v8.json.gz"), "wt", encoding="utf-8") as f:
        json.dump([{"q": " ".join(qtok(p["q"])), "a": p["a"]} for p in salida], f, ensure_ascii=False)
    print("v8:", len(salida), "ejemplos")

if __name__ == "__main__":
    main()
