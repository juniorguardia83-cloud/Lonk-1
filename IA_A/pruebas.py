# Pruebas de IA_A 11 kila: conocimiento, ortografia, herramientas, conversacion diaria,
# memoria personal, continuidad y honestidad (no inventar)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from IA_A import responder, corregir, qtok, VACIAS, estado, reset_memoria, MEM

GRUPOS = [
 ("MATEMATICAS (regla exacta)", [
    "cuánto es 12 x 8", "cuánto es 144 dividido entre 12", "cuánto es el 20 por ciento de 150",
    "raíz cuadrada de 81", "cuánto es 2^10", "cuanto es 7+5"]),
 ("UNIDADES (regla exacta)", [
    "cuántos kilómetros son 5 millas", "cuánto es 100 fahrenheit en celsius",
    "cuántos grados celsius son 100 fahrenheit",
    "cuántos kilos son 10 libras", "cuántos metros son 9 pies", "5 millas en kilómetros"]),
 ("ORTOGRAFIA MALA", [
    "ola komo estas", "kien fue simon bolivar", "qiero saber sobre el guepardo",
    "ke es la fotosintesis", "dime dnde queda chile", "kual es la kapital de japon",
    "kien es zeus", "xplicame ke es un numero primo"]),
 ("PAISES Y GEOGRAFIA", [
    "cuál es la capital de japón", "en qué continente está egipto", "cuántos habitantes tiene el perú",
    "cuál es el país más grande del mundo", "cuántos países hay en el mundo", "qué tan grande es argentina"]),
 ("HISTORIA Y HEROES", [
    "quién fue miguel grau", "cuándo cayó el muro de berlín", "quién liberó al perú",
    "qué fue la conquista del imperio incaico", "cuándo terminó la segunda guerra mundial",
    "quién fue tupac amaru ii", "cuándo fue la independencia de méxico"]),
 ("ESPACIO Y ASTRONOMIA", [
    "qué es el agujero negro", "cuánto tarda la luz del sol en llegar a la tierra",
    "qué es marte", "cuáles son los planetas", "qué es un eclipse solar"]),
 ("ANIMALES Y NATURALEZA", [
    "cuál es el animal más rápido", "cuántos corazones tiene un pulpo",
    "dónde vive el tiburón blanco", "qué es la evolución", "qué es un fósil"]),
 ("RELIGION Y DIOSES", [
    "quién es zeus", "quién es quetzalcoatl", "qué es la pachamama", "qué es el budismo"]),
 ("GASTRONOMIA", [
    "qué es el ceviche", "cuál es el plato típico de argentina", "de dónde viene el chocolate",
    "qué es el mate"]),
 ("ECONOMIA MINAS BANCOS", [
    "qué es el litio", "qué es un banco central", "qué es la inflación",
    "qué produce el perú en minería", "qué es el cerro rico de potosí"]),
 ("COMUNICACION Y TECNOLOGIA", [
    "quién inventó la imprenta", "quién inventó el teléfono", "qué es el lenguaje de señas",
    "qué es la inteligencia artificial", "cómo funciona la inteligencia artificial"]),
 ("CONVERSACION DIARIA (mañana)", [
    "hola", "buenos días", "cómo estás", "qué desayuno", "no puedo despertarme",
    "qué clima hace", "el tráfico es horrible", "qué comer de almuerzo"]),
 ("CONVERSACION DIARIA (día a día)", [
    "tengo muchos deberes", "cómo estudiar para un examen", "quiero empezar a hacer ejercicio",
    "mi celular va lento", "recomiéndame una película", "qué hago el fin de semana",
    "no me alcanza la plata", "cómo pedir perdón", "estoy cansado todo el día"]),
 ("EMOCIONES Y APOYO", [
    "estoy muy triste", "estoy ansioso", "estoy furioso", "no tengo ganas de nada",
    "estoy aburridísimo", "estoy orgulloso de mí", "me siento solo"]),
 ("IDENTIDAD", [
    "quién eres", "cuál es tu versión", "cuántos parámetros tienes", "qué puedes hacer",
    "qué no puedes hacer", "tienes sentimientos"]),
 ("PREGUNTAS ALEATORIAS (debe decir no sé, no inventar)", [
    "quién ganó la lotería de anoche", "qué piensas de mi profesora", "cuánto cuesta un departamento",
    "quién va a ganar el mundial próximo", "qué hay después del universo exactamente"]),
 ("CONTEXTO (pregunta corta que depende de la anterior)", [
    "háblame de la ballena azul", "cuánto mide", "háblame de napoleón", "cuándo vivió"]),
]

def sesion_conversacion():
    """Sesión encadenada: memoria personal + continuidad de venas."""
    print("\n=== SESION CONTINUA (memoria + continuidad) ===")
    reset_memoria()
    seq = ["hola", "me llamo lucía", "cuéntame un chiste", "otro", "otro",
           "cuéntame un dato curioso", "otro dato", "sí", "cuéntame una adivinanza",
           "ni idea", "sí, otra", "me gusta el fútbol", "cuánto es 15 + 27",
           "de dónde soy yo", "buenas noches"]
    hist, ev = [], []
    for q in seq:
        estado["espera"] = False
        r = responder(q, historial=list(hist), evitar=tuple(ev), verbose=False)
        print(f"  {q}  ->  {r}")
        if r: ev.append(r.lower().strip())
        tm = [w for w in corregir(qtok(q)) if w not in VACIAS]
        if tm: hist.append(tm)
    print("  memoria personal:", dict(MEM))
    reset_memoria()

def main():
    for nombre, qs in GRUPOS:
        print(f"\n=== {nombre} ===")
        hist = []
        ev = []
        reset_memoria()
        for q in qs:
            r = responder(q, historial=list(hist) if "CONTEXTO" in nombre else None, verbose=False,
                          evitar=tuple(ev) if "REPETICION" in nombre or "CONVERSACION" in nombre or "CONTEXTO" in nombre else ())
            if "CONTEXTO" in nombre:
                tm = [w for w in corregir(qtok(q)) if w not in VACIAS]
                if tm: hist.append(tm)
                ev.append((r or "").lower().strip())
            print(f"  {q}\n    -> {r}")
    sesion_conversacion()

if __name__ == "__main__":
    main()
