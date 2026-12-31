# -*- coding: utf-8 -*-
"""Genera el corpus de refuerzo v2 de IA_B: hechos verificados (planetas,
capitales, superlativos, elementos, obras, definiciones, conteos, geografia)
con muchas parrafasis de pregunta cada uno para que el modelo aprenda a
entender la pregunta, no a memorizar una sola frase.
Salida: datasets/corpus_refuerzo_v2.json"""
import os, json, random

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
random.seed(922)

ORD = {1: "primer", 2: "segundo", 3: "tercer", 4: "cuarto", 5: "quinto",
       6: "sexto", 7: "septimo", 8: "octavo"}
PLANETAS = {1: "mercurio", 2: "venus", 3: "tierra", 4: "marte", 5: "jupiter",
            6: "saturno", 7: "urano", 8: "neptuno"}

CAPITALES = {
    "francia": "paris", "espana": "madrid", "italia": "roma", "alemania": "berlin",
    "portugal": "lisboa", "inglaterra": "londres", "reino unido": "londres",
    "rusia": "moscu", "japon": "tokio", "china": "pekin", "mexico": "ciudad de mexico",
    "argentina": "buenos aires", "colombia": "bogota", "peru": "lima",
    "chile": "santiago", "venezuela": "caracas", "ecuador": "quito",
    "uruguay": "montevideo", "paraguay": "asuncion", "cuba": "la habana",
    "egipto": "el cairo", "brasil": "brasilia", "canada": "ottawa",
    "estados unidos": "washington", "australia": "canberra", "india": "nueva delhi",
    "grecia": "atenas", "turquia": "ankara", "corea del sur": "seul",
    "marruecos": "rabat", "polonia": "varsovia", "holanda": "amsterdam",
}

SUPERLATIVOS = [
    ("cual es el pais mas grande del mundo", "El pais mas grande del mundo es rusia"),
    ("cual es la montana mas alta del mundo", "La montana mas alta del mundo es el everest"),
    ("cual es el rio mas largo del mundo", "El rio mas largo del mundo es el amazonas"),
    ("cual es el oceano mas grande del mundo", "El oceano mas grande del mundo es el pacifico"),
    ("cual es el animal mas grande del mundo", "El animal mas grande del mundo es la ballena azul"),
    ("cual es el animal mas rapido del mundo", "El animal mas rapido del mundo es el halcon peregrino"),
    ("cual es el animal terrestre mas rapido", "El animal terrestre mas rapido es el guepardo"),
    ("cual es el pais mas pequeno del mundo", "El pais mas pequeno del mundo es el vaticano"),
    ("cual es el continente mas grande del mundo", "El continente mas grande del mundo es asia"),
    ("cual es el planeta mas grande del sistema solar", "El planeta mas grande del sistema solar es jupiter"),
    ("cual es el animal mas alto del mundo", "El animal mas alto del mundo es la jirafa"),
    ("cual es el desierto calido mas grande del mundo", "El desierto calido mas grande del mundo es el sahara"),
]

ELEMENTOS = {
    "au": "oro", "fe": "hierro", "ag": "plata", "o": "oxigeno", "h": "hidrogeno",
    "na": "sodio", "he": "helio", "c": "carbono", "n": "nitrogeno",
    "ca": "calcio", "k": "potasio", "cu": "cobre",
}

OBRAS = {
    "el quijote": "miguel de cervantes",
    "cien anos de soledad": "gabriel garcia marquez",
    "romeo y julieta": "william shakespeare",
    "hamlet": "william shakespeare",
    "la odisea": "homero",
    "la iliada": "homero",
}

DEFINICIONES = [
    ("que es un planeta", "Un planeta es un cuerpo grande que gira alrededor de una estrella y no produce luz propia"),
    ("que es una estrella", "Una estrella es una esfera de gas gigante que produce luz y calor propios"),
    ("que es una galaxia", "Una galaxia es un grupo gigante de estrellas, gas y polvo que gira junto"),
    ("que es el sol", "El sol es la estrella mas cercana a la tierra: la que nos da luz y calor"),
    ("que es la luna", "La luna es el satelite natural de la tierra: gira a nuestro alrededor"),
    ("que es la gravedad", "La gravedad es la fuerza que atrae los cuerpos: por eso las cosas caen y los planetas giran"),
    ("que es un atomo", "Un atomo es la particula mas pequena que forma la materia comun"),
    ("que es un volcan", "Un volcan es una montana por donde puede salir roca fundida del interior de la tierra"),
    ("que es un oceano", "Un oceano es una enorme masa de agua salada que rodea los continentes"),
    ("que es un continente", "Un continente es una gran extension de tierra con muchos paises"),
    ("que es la lluvia", "La lluvia es agua que cae de las nubes cuando las gotitas se juntan y pesan"),
    ("que es un rio", "Un rio es una corriente de agua que va desde la montana hasta el mar o un lago"),
]

CUENTA = [
    ("cuantas patas tiene una arana", "Una arana tiene 8 patas"),
    ("cuantas patas tiene un insecto", "Un insecto tiene 6 patas"),
    ("cuantos corazones tiene un pulpo", "Un pulpo tiene 3 corazones"),
    ("cuantos huesos tiene un adulto", "Un adulto tiene 206 huesos"),
    ("cuantos planetas tiene el sistema solar", "El sistema solar tiene 8 planetas"),
    ("cuantos continentes hay en el mundo", "Hay 7 continentes en el mundo"),
    ("cuantos oceanos hay en el mundo", "Se suelen contar 5 oceanos en el mundo"),
    ("cuantos dias tiene un ano", "Un ano tiene 365 dias"),
    ("cuantas horas tiene un dia", "Un dia tiene 24 horas"),
    ("cuantos minutos tiene una hora", "Una hora tiene 60 minutos"),
    ("cuantas cuerdas tiene una guitarra", "Una guitarra comun tiene 6 cuerdas"),
    ("cuantos colores tiene el arcoiris", "El arcoiris tiene 7 colores"),
]

GEOGRAFIA = [
    ("cual es el rio que pasa por egipto", "El rio que pasa por egipto es el nilo"),
    ("donde esta la torre eiffel", "La torre eiffel esta en paris, francia"),
    ("en que pais esta machu picchu", "Machu picchu esta en peru"),
    ("en que continente esta egipto", "Egipto esta en africa"),
    ("en que continente esta brasil", "Brasil esta en america del sur"),
    ("en que continente esta japon", "Japon esta en asia"),
    ("cual es el rio mas caudaloso del mundo", "El rio mas caudaloso del mundo es el amazonas"),
    ("cual es el oceano mas pequeno del mundo", "El oceano mas pequeno del mundo es el oceano antartico"),
    ("que pais es el mas poblado del mundo", "El pais mas poblado del mundo es la india"),
    ("cual es el desierto mas grande del mundo", "El desierto mas grande del mundo es la antartida, y el calido mas grande es el sahara"),
    ("cuantas lunas tiene la tierra", "La tierra tiene una luna"),
    ("cuantas lunas tiene marte", "Marte tiene 2 lunas pequenas"),
    ("cual es el planeta mas cercano al sol", "El planeta mas cercano al sol es mercurio"),
    ("cual es el planeta mas lejano al sol", "El planeta mas lejano al sol es neptuno"),
    ("cual es el planeta mas caluroso", "El planeta mas caluroso del sistema solar es venus"),
]

PREF = ["", "dime ", "oye ", "mira ", "por favor ", "ey ", "a ver ", "disculpa "]
SUF = ["", " porfa", " de verdad", " gracias", " si puedes", " ok", " cuando puedas", " ahora"]

def variantes(qbase, respuestas, cap_n):
    """Genera hasta cap_n pares con prefijos/sufijos y respuestas alternadas."""
    pares, vistos = [], set()
    combos = [(p, s) for p in PREF for s in SUF]
    random.shuffle(combos)
    for p, s in combos:
        q = p + qbase + s
        k = q.strip()
        if k in vistos:
            continue
        vistos.add(k)
        pares.append({"q": q, "a": random.choice(respuestas)})
        if len(pares) >= cap_n:
            break
    return pares

def main():
    pares = []

    for n, planeta in PLANETAS.items():
        o = ORD[n]
        qbase = f"cual es el {o} planeta"
        resp = [f"El {o} planeta es {planeta}",
                f"El {o} planeta del sistema solar es {planeta}"]
        for q in (qbase, f"cual es el {o} planeta del sistema solar",
                  f"cual es el {o} planeta del mundo",
                  f"que planeta es el {o} del sistema solar",
                  f"dime cual es el {o} planeta"):
            pares += variantes(q, resp, 8)

    for pais, cap_ in CAPITALES.items():
        resp = [f"La capital de {pais} es {cap_}"]
        pares += variantes(f"cual es la capital de {pais}", resp, 8)
        pares += variantes(f"que capital tiene {pais}", resp, 4)

    for qbase, resp in SUPERLATIVOS:
        pares += variantes(qbase, [resp], 6)
        pares += variantes(qbase.replace("cual es", "dime cual es"), [resp], 3)

    for sim, elem in ELEMENTOS.items():
        qbase = f"que elemento es {sim}"
        resp = [f"El elemento {sim} es el {elem}",
                f"{sim.upper()} es el simbolo del {elem}"]
        pares += variantes(qbase, resp, 8)
        pares += variantes(f"que elemento quimico es {sim}", resp, 4)

    for obra, autor in OBRAS.items():
        qbase = f"quien escribio {obra}"
        resp = [f"{obra.capitalize()} lo escribio {autor}",
                f"El autor de {obra} es {autor}"]
        pares += variantes(qbase, resp, 8)

    for qbase, resp in DEFINICIONES:
        pares += variantes(qbase, [resp], 8)
        pares += variantes("explicame " + qbase.replace("que es", "que es"), [resp], 3)

    for qbase, resp in CUENTA:
        pares += variantes(qbase, [resp], 8)

    for qbase, resp in GEOGRAFIA:
        pares += variantes(qbase, [resp], 6)

    random.shuffle(pares)
    ruta = os.path.join(RAIZ, "datasets", "corpus_refuerzo_v2.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(pares, f, ensure_ascii=False)
    print("refuerzo v2:", len(pares), "ejemplos")

if __name__ == "__main__":
    main()
