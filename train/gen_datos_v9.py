# -*- coding: utf-8 -*-
"""Genera el corpus v9 de IA_A: comprension general y conversacion cotidiana.
Familias: datos curiosos, opiniones, definiciones, charla diaria, emociones,
superlativos, conteos, lugares, comidas, porques y gustos. Parrafasis
combinatorias (prefijo x plantilla x sufijo) con dedupe por qtok.
Salida: datasets/dialogos_a_v9.json.gz + IA_A/extra_v9.json.gz (recall)."""
import os, sys, json, gzip, random

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'IA_A'))
from IA_A import qtok

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
random.seed(911)

from corpus_v9_datos import DATOS, OPINIONES, DEFINICIONES, CHAT, EMOCIONES, \
    SUPERLATIVOS, CUANTOS, DONDE, COME, PORQUE, GUSTOS

PREF = ["", "oye ", "mira ", "dime ", "por favor ", "ey ", "a ver ", "disculpa "]
SUF = ["", " de verdad", " si puedes", " porfa", " gracias", " ok",
       " cuando puedas", " ahora", " por favor", " pues eso"]

def cap(s):
    return s[0].upper() + s[1:] if s else s

def de(t):
    return ("del " + t[3:]) if t.startswith("el ") else ("de " + t)

def variantes(n_max, generador, prioritarios=()):
    combos = list(generador)
    random.shuffle(combos)
    vistos, out = set(), []
    for q, a in list(prioritarios) + combos:
        k = " ".join(qtok(q))
        if k in vistos:
            continue
        vistos.add(k)
        out.append((q, a))
        if len(out) >= n_max:
            break
    return out

def fam_datos():
    for t, hechos in DATOS.items():
        def gen(t=t, hechos=hechos):
            for pq in ["cuentame algo interesante {de_t}", "cuentame algo {de_t}",
                       "dime un dato curioso {de_t}", "que sabes {de_t}",
                       "hablame {de_t}", "ensename algo curioso {de_t}",
                       "un dato curioso {de_t}", "algo interesante sobre {t}"]:
                pq = pq.replace("{de_t}", de(t))
                for pre in PREF:
                    for suf in SUF:
                        yield (pre + pq.format(t=t) + suf, cap(random.choice(hechos)))
        prios = []
        for pq in ["cuentame algo interesante {de_t}", "cuentame algo {de_t}",
                   "dime un dato curioso {de_t}", "que sabes {de_t}",
                   "hablame {de_t}"]:
            pq = pq.replace("{de_t}", de(t))
            for h in hechos:
                prios.append((pq.format(t=t), cap(h)))
        yield from variantes(90, gen(), prios)

def fam_opiniones():
    for t in OPINIONES:
        plural = t.split()[0] in ("los", "las")
        def gen(t=t, plural=plural):
            for pq in ["que opinas de {t}", "que piensas de {t}",
                       "que te parecen {t}", "como ves {t}", "te gustan {t}",
                       "que te parece {t}"]:
                for pre in PREF:
                    for suf in SUF:
                        if plural:
                            resp = random.choice([
                                "A mi {t} me parecen de lo mejor: no puedo probarlo todo, pero me encanta cuando la gente lo disfruta. \u00bfQue es lo que mas te gusta?",
                                "La verdad {t} me parecen un tema genial: cada quien le encuentra su sabor. \u00bfTu que opinas?",
                                "Me gustan {t}: hay de todo, para cada gusto. \u00bfCuales son tus favoritos?",
                                "{t} me parecen un buen tema de charla: siempre hay algo nuevo que descubrir. \u00bfTe van tanto como a mi?",
                                "Buena eleccion: {t} nunca fallan para empezar una buena charla. \u00bfComo te enamoran a ti?",
                            ]).format(t=t)
                        else:
                            resp = random.choice([
                                "A mi {t} me parece de lo mejor: no puedo probarlo todo, pero me encanta cuando la gente lo disfruta. \u00bfQue es lo que mas te gusta?",
                                "La verdad {t} me parece un tema genial: cada quien le encuentra su sabor. \u00bfTu que opinas?",
                                "Me gusta {t}: hay de todo, para cada gusto. \u00bfCual es tu favorito?",
                                "{t} me parece un buen tema de charla: siempre hay algo nuevo que descubrir. \u00bfTe va tanto como a mi?",
                                "Buena eleccion: {t} nunca falla para empezar una buena charla. \u00bfComo te enamoro a ti?",
                            ]).format(t=t)
                        yield (pre + pq.format(t=t) + suf, resp)
        yield from variantes(110, gen())

def fam_definiciones():
    for t, d in DEFINICIONES.items():
        def gen(t=t, d=d):
            for pq in ["que es {t}", "define {t}", "que significa {t}",
                       "explicame que es {t}", "que quieres decir con {t}"]:
                for pre in PREF:
                    for suf in SUF:
                        yield (pre + pq.format(t=t) + suf, cap(d) + ".")
        prios = [(pq.format(t=t), cap(d) + ".")
                 for pq in ["que es {t}", "define {t}", "que significa {t}",
                            "explicame que es {t}"]]
        yield from variantes(70, gen(), prios)

def fam_charla(familias, cap_fam):
    for frase, reps in familias:
        def gen(frase=frase, reps=reps):
            for pre in ["", "oye ", "mira ", "ey "]:
                for suf in SUF:
                    yield (pre + frase + suf, random.choice(reps))
        prios = [(frase, r) for r in reps]
        yield from variantes(cap_fam, gen(), prios)

def fam_preguntas(dicc):
    """Preguntas ya completas en la clave; variantes por prefijo/sufijo."""
    for qbase, hechos in dicc.items():
        def gen(qbase=qbase, hechos=hechos):
            for pre in PREF:
                for suf in SUF:
                    yield (pre + qbase + suf, cap(random.choice(hechos)) + ".")
        prios = [(qbase, cap(h) + ".") for h in hechos]
        yield from variantes(24, gen(), prios)

def main():
    pares = []
    pares += fam_datos()
    pares += fam_opiniones()
    pares += fam_definiciones()
    pares += fam_charla(CHAT, 32)
    pares += fam_charla(EMOCIONES, 32)
    pares += fam_preguntas(SUPERLATIVOS)
    pares += fam_preguntas(CUANTOS)
    pares += fam_preguntas(DONDE)
    pares += fam_preguntas(COME)
    pares += fam_preguntas(PORQUE)
    pares += fam_charla(GUSTOS, 20)

    vistos, salida = set(), []
    for q, a in pares:
        k = " ".join(qtok(q))
        if k in vistos:
            continue
        vistos.add(k)
        salida.append({"q": q, "a": a})
    random.shuffle(salida)
    with gzip.open(os.path.join(RAIZ, "datasets", "dialogos_a_v9.json.gz"), "wt", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False)
    with gzip.open(os.path.join(RAIZ, "IA_A", "extra_v9.json.gz"), "wt", encoding="utf-8") as f:
        json.dump([{"q": " ".join(qtok(p["q"])), "a": p["a"]} for p in salida], f, ensure_ascii=False)
    print("v9:", len(salida), "ejemplos")

if __name__ == "__main__":
    main()
