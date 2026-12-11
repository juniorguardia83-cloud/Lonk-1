"""Genera ~350k dialogos nuevos con nombres, genero, ciudades y vida diaria
para IA_A 11.1 kila. Enumeracion combinatoria sistematica, sin repetidos."""
import json, random, gzip, os, re

random.seed(7121)

NOMBRES_M = ['alejandro','mateo','sebastian','diego','daniel','nicolas','santiago','samuel','lucas','emiliano',
             'gabriel','tomas','matias','andres','joaquin','leonardo','adrian','fernando','miguel','rafael',
             'javier','pablo','alvaro','borja','sergio','carlos','jorge','luis','ivan','oscar','ruben',
             'hugo','marcos','david','roberto','victor','francisco','antonio','manuel','ricardo','alfredo',
             'gonzalo','eduardo','julian','ignacio','emilio','felipe','bruno','dante','simon','benjamin',
             'cristian','alex','kevin','bryan','jordan','dylan','aaron','isaac','mario','enzo','thiago',
             'jacobo','emmanuel','axel','derek','omal','rodolfo','salvador','ulises','wagner','yahir','zion',
             'abraham','abril? no','balbino','cesar','damian','efren','fabian','gael','hernan','isidro','joel']
NOMBRES_F = ['maria','valentina','emma','regina','isabella','sofia','lucia','martina','luciana','fatima',
             'daniela','paulina','renata','juliana','sara','elena','carmen','laura','clara','julia','ana',
             'marta','alba','irene','noa','vera','alma','carla','nerea','ainhoa','marina','claudia','natalia',
             'andrea','camila','romina','melissa','noelia','sandra','patricia','raquel','silvia',
             'beatriz','angela','teresa','rosa','pilar','mercedes','esperanza','guadalupe','ximena','valeria',
             'antonia','magdalena','catalina','paola','diana','gabriela','fernanda','monica','adriana',
             'alexandra','brisa','cristina','delia','esther','fiona','gema','helena','ines','joaquina','kira',
             'leila','manuela','nadia','olga','priscila','rocio','samanta','tania','ursula','vanessa','yolanda']
CIUDADES = ['madrid','barcelona','bogota','lima','santiago','buenos aires','ciudad de mexico','monterrey','guadalajara',
            'caracas','quito','la habana','sevilla','valencia','zaragoza','bilbao','medellin','cali','arequipa',
            'cordoba','rosario','mendoza','montevideo','asuncion','la paz','guayaquil','maracaibo','tijuana',
            'puebla','cancun','granada','malaga','murcia','palma','toluca','leon','cusco','trujillo','ibague',
            'bucaramanga','salta','tucuman','neiva','pasto','chiclayo','piura','huancayo','temuco','concepcion']
COMIDAS = ['tacos','pizza','paella','ceviche','arepas','sushi','hamburguesas','pasta','ensalada','sopa de pollo',
           'tamales','empanadas','tortilla de patatas','lomo saltado','aji de gallina','pollo al horno','papas fritas',
           'arroz con pollo','tortas','quesadillas','burritos','chilaquiles','locro','pabellon','sancocho']
MUSICA = ['rock','pop','reggaeton','salsa','cumbia','merengue','bachata','flamenco','jazz','clasica','trap',
          'rancheras','vallenato','tango','boleros','indie','electronica','hip hop']
COLORES = ['azul','verde','rojo','amarillo','negro','blanco','morado','rosa','naranja','turquesa','gris','celeste']
DEPORTES = ['futbol','baloncesto','tenis','natacion','ciclismo','atletismo','voleibol','beisbol','boxeo','ajedrez',
            'karate','gimnasia','correr','patinar','escalar','yoga','surf','padel']
ACTIVIDADES = ['leer','cocinar','bailar','cantar','dibujar','pintar','escribir','jugar videojuegos',
               'ver series','escuchar musica','hacer deporte','viajar','fotografiar','patinar','nadar']
TRANSPORTE = ['autobus','metro','bicicleta','coche','moto','tren','avion','barco','taxi','tranvia','camion']
DESTINOS = ['la playa','la montaña','el parque','el cine','el museo','la biblioteca','el centro comercial',
            'la piscina','el gimnasio','un restaurante','la plaza','el zologico','la feria','el río']
EMOCIONES = ['feliz','contento','triste','melancolico','emocionado','nervioso','cansado','enojado',
             'tranquilo','sorprendido','alegre','motivado','preocupado','relajado']
EMOCIONES_F = ['feliz','contenta','triste','melancolica','emocionada','nerviosa','cansada','enojada',
               'tranquila','sorprendida','alegre','motivada','preocupada','relajada']
CAUSAS = ['aprobe un examen','me invitaron a una fiesta','perdi el autobus','recibi una noticia bonita',
          'discuti con mi hermano','termine un proyecto','conoci a alguien nuevo','encontre trabajo',
          'me duele la cabeza','hace un dia precioso','me regalaron un libro','gane un partido',
          'se me olvido la cartera','termine de leer un libro muy bueno','vi una pelicula triste',
          'me tomo un cafe con un amigo','cuide a mi mascota enferma','termine el semestre',
          'me compre zapatos nuevos','aprendi algo nuevo en la escuela','me visite mi abuela',
          'arregle mi bicicleta','me llego un paquete que esperaba','termine de ordenar mi cuarto']
DIAS = ['lunes','martes','miercoles','jueves','viernes','sabado','domingo']
MESES = ['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre']
FAMILIA = ['hermana','hermano','prima','primo','tia','tio','abuela','abuelo','mama','papa','sobrina','sobrino']
PROFESIONES_M = ['ingeniero','medico','maestro','policia','bombero','cocinero','programador','carpintero',
                 'electricista','arquitecto','veterinario','dentista','abogado','periodista','piloto','panadero']
PROFESIONES_F = ['ingeniera','medica','maestra','policia','bombera','cocinera','programadora','carpintera',
                 'electricista','arquitecta','veterinaria','dentista','abogada','periodista','piloto','panadera']
MASCOTAS = ['perro','perra','gato','gata','conejo','loro','pez','huron','hamster','tortuga','canario']
NOMBRES = NOMBRES_M + NOMBRES_F

def reg(q, a_list):
    return {'q': q, 'a': list(dict.fromkeys(a_list))}

SAL_R = ['¡hola {N}! que gusto saludarte. ¿como va tu dia?',
         '¡hola {N}! aqui estoy, lista para charlar contigo.',
         '¡buenas {N}! cuéntame, ¿que tal todo?',
         '¡hola {N}! me alegra verte por aqui. ¿de que quieres hablar?']

def saludos():
    out = []
    for n in NOMBRES:
        N = n.capitalize()
        out.append(reg(f'hola soy {n}', [r.format(N=N) for r in SAL_R]))
        out.append(reg(f'me llamo {n}', [f'un placer, {N}. ¿de donde eres?',
                                         f'¡encantada, {N}! ¿como te va todo?',
                                         f'{N}, bonito nombre. ¿de que quieres charlar?']))
    return out

def presentaciones_ciudad():
    out = []
    for n in NOMBRES[::2]:
        for c in CIUDADES:
            N = n.capitalize(); C = c.capitalize()
            out.append(reg(f'hola, soy {n} y vivo en {c}',
                           [f'¡hola {N}! {C} suena a un lugar bonito. ¿como es vivir alli?',
                            f'mucho gusto, {N}. ¿que es lo que mas te gusta de {C}?']))
            out.append(reg(f'mi nombre es {n} y soy de {c}',
                           [f'encantada, {N}. {C} es una ciudad con mucha vida. ¿que recomiendas de alli?',
                            f'apuntado, {N}: vives en {C}. ¿el clima te gusta?']))
    return out

def gustos_comida():
    out = []
    for n in NOMBRES[::2]:
        N = n.capitalize()
        for f in COMIDAS:
            out.append(reg(f'a {n} le gusta {f}',
                           [f'a {N} le encanta {f}. buen gusto, la verdad.',
                            f'{f.capitalize()} es una buena eleccion para {N}.']))
            out.append(reg(f'que comida le gusta a {n}?',
                           [f'segun me contaste, a {N} le gusta {f}.']))
    return out

def gustos_musica_color():
    out = []
    for n in NOMBRES[::2]:
        N = n.capitalize()
        for m in MUSICA:
            out.append(reg(f'me gusta la musica {m}, soy {n}',
                           [f'buen gusto, {N}. ¿cual es tu cancion favorita?',
                            f'la musica {m} acompaña muy bien el dia, {N}.']))
        for co in COLORES[::2]:
            out.append(reg(f'mi color favorito es el {co}, me llamo {n}',
                           [f'apuntado, {N}: te gusta el {co}. ¿y por que ese color?',
                            f'buen color, {N}. el {co} dice mucho de ti.']))
    return out

def gustos_deporte_actividad():
    out = []
    for n in NOMBRES[::2]:
        N = n.capitalize()
        for d in DEPORTES[::2]:
            out.append(reg(f'{n} practica {d}',
                           [f'{N} y {d}: excelente combinacion para la salud.',
                            f'que bien, {N}. el {d} mantiene cuerpo y mente activos.']))
        for a in ACTIVIDADES[::2]:
            out.append(reg(f'soy {n} y me encanta {a}',
                           [f'¡que bueno, {N}! {a.capitalize()} es una actividad que recomiendo mucho.',
                            f'{N}, eso dice mucho de ti. ¿desde cuando te gusta {a}?']))
    return out

def planes_viajes():
    out = []
    for n in NOMBRES:
        for c in CIUDADES:
            for t in TRANSPORTE:
                N = n.capitalize(); C = c.capitalize()
                out.append(reg(f'viajaremos a {c} en {t}, somos {n} y yo',
                               [f'{C} en {t}: organicen bien la ruta y disfruten el camino.',
                                f'buen viaje a {C}. ¿cuantos dias se quedaran?']))
                out.append(reg(f'{n} y yo viajamos a {c} en {t}',
                               [f'¡buen plan, {N} y tu a {C}! lleven agua, documentos y ropa comoda.',
                                f'{C} los espera. revisen horarios de {t} antes de salir.']))
    return out

def planes_destinos():
    out = []
    for n in NOMBRES:
        for d in DESTINOS:
            for dia in DIAS:
                N = n.capitalize()
                out.append(reg(f'{n} y yo vamos a {d} el {dia}',
                               [f'buen plan: {d} el {dia} suena perfecto. ¡disfruten mucho!',
                                f'me encanta ese plan. ¿a que hora salen?']))
                out.append(reg(f'estoy pensando en ir a {d} con {n} el {dia}',
                               [f'{d.capitalize()} con {N} el {dia}: excelente idea. ¿ya tienen todo listo?',
                                f'animo, ese plan va a salir muy bien. ¿necesitas ideas de que llevar?']))
    return out

def emociones_gen():
    out = []
    for causa in CAUSAS:
        for i, e in enumerate(EMOCIONES):
            ef = EMOCIONES_F[i]
            out.append(reg(f'me siento {e} porque {causa}',
                           [f'entiendo que te sientas {e}. {causa[0].upper() + causa[1:]} es razon suficiente. ¿quieres contarme mas?',
                            f'gracias por compartirlo. cuando alguien se siente {e}, ayuda hablarlo. ¿te acompaño?']))
            out.append(reg(f'estoy {ef} porque {causa}',
                           [f'sentirse {ef} por eso es normal. ¿que piensas hacer al respecto?',
                            f'te entiendo. ¿quieres que hablemos de eso o prefieres distraerte un rato?']))
    for n in NOMBRES[::5]:
        for e in EMOCIONES[:8]:
            N = n.capitalize()
            out.append(reg(f'{n} esta {e} porque {causa}' if False else f'{n} esta {e} hoy',
                           [f'apoyen a {N}: escuchar sin juzgar ayuda mucho.',
                            f'{N} necesita compania hoy. ¿que piensas hacer por {N}?']))
    return out

def familia_gen():
    out = []
    for f in FAMILIA:
        for n in NOMBRES[::3]:
            N = n.capitalize()
            out.append(reg(f'mi {f} se llama {n}',
                           [f'{N} es un bonito nombre para tu {f}. ¿que es lo que mas les gusta hacer juntos?',
                            f'que bonito. ¿{N} y tu se llevan bien?']))
            out.append(reg(f'donde esta {n}, mi {f}?',
                           [f'no puedo saber donde esta {N} ahora mismo, pero si te preocupa, mandale un mensaje.',
                            f'no tengo forma de localizar a {N}. ¿esta tarde no lo has visto?']))
    return out

def cumple_gen():
    out = []
    for d in range(1, 29):
        for m in MESES:
            out.append(reg(f'mi cumpleaños es el {d} de {m}',
                           [f'¡apuntado! el {d} de {m} lo celebramos. ¿que te gustaria hacer ese dia?',
                            f'el {d} de {m}: buen dia. ¿sueles celebrarlo en familia o con amigos?']))
    return out

def semana_gen():
    out = []
    for dia in DIAS:
        for a in ACTIVIDADES:
            out.append(reg(f'el {dia} voy a {a}',
                           [f'buen plan para el {dia}. {a.capitalize()} siempre deja buena sensacion.',
                            f'me parece perfecto: {a} el {dia} es una gran idea.']))
        for d in DESTINOS[::3]:
            out.append(reg(f'el {dia} ire a {d}',
                           [f'{d.capitalize()} el {dia}: ¡me apunto en espíritu! ¿con quien vas?',
                            f'buen plan para el {dia}. ¿a que hora piensas salir?']))
    return out

def profesiones_gen():
    out = []
    for i, pm in enumerate(PROFESIONES_M):
        pf = PROFESIONES_F[i]
        for n in NOMBRES_M[::6]:
            for c in CIUDADES[::4]:
                out.append(reg(f'{n} es {pm} en {c}',
                               [f'{n.capitalize()} debe ser un buen {pm}. es un trabajo importante.',
                                f'que interesante: ser {pm} en {c.capitalize()} requiere dedicacion.']))
        for n in NOMBRES_F[::6]:
            out.append(reg(f'{n} es {pf}',
                           [f'{n.capitalize()} suena a una excelente {pf}. ¿como la conociste?',
                            f'las {pf}s hacen un trabajo maravilloso.']))
        out.append(reg(f'quiero ser {pm}', [f'¡animo! para ser {pm} necesitas estudiar, practicar y no rendirte. ¿ya empezaste?',
                                            f'ser {pm} es una buena meta. ¿que te llama de ese trabajo?']))
        out.append(reg(f'quiero ser {pf}', [f'¡tu puedes! ser {pf} es un camino hermoso. ¿que necesitas para lograrlo?',
                                            f'me encanta tu meta. las {pf}s hacen una diferencia real.']))
    return out

def mascotas_gen():
    out = []
    for mo in MASCOTAS:
        for n in NOMBRES[::4]:
            N = n.capitalize()
            out.append(reg(f'mi {mo} se llama {n}',
                           [f'¡{N} es un nombre precioso para tu {mo}! ¿cuanto tiempo lo tienen?',
                            f'me encantan los animales. ¿como es {N}? cuentame de tu {mo}.']))
            out.append(reg(f'a {n} le gusta jugar conmigo',
                           [f'los juegos y {N}: pura alegria. ¿de que les gusta jugar?']))
    return out

def clima_gen():
    climas = ['llueve','hace calor','hace frio','esta nublado','hace sol','hay viento','nieva']
    estaciones = ['en verano','en invierno','en primavera','en otoño']
    out = []
    for c in CIUDADES[::2]:
        C = c.capitalize()
        for cl in climas:
            out.append(reg(f'en {c} {cl}',
                           [f'en {C} {cl}: abrigate o hidratate segun toque y disfruta el dia.',
                            f'asi es {C} en esta epoca. ¿tienes plan para el dia?']))
        for e in estaciones[::2]:
            out.append(reg(f'como es el clima en {c} {e}?',
                           [f'en {C} {e} suele {random.choice(["hacer buen tiempo","llover un poco","hacer calor","hacer frio"])}. mira el cielo para saber como esta hoy.',
                            f'{C} {e} es una epoca agradable. no tengo el pronostico exacto de hoy, pero suele estar bien.']))
    return out

def datos_personales():
    out = []
    for n in NOMBRES[::2]:
        N = n.capitalize()
        for e in range(9, 61, 3):
            out.append(reg(f'tengo {e} años y me llamo {n}',
                           [f'{e} años, {N}: buena edad para aprender cosas nuevas. ¿en que te puedo acompañar?',
                            f'gracias por contarme, {N}. apunto que tienes {e} años.']))
        for c in CIUDADES[::4]:
            out.append(reg(f'soy {n} y tengo {random.randint(10,50)} años, vivo en {c}',
                           [f'¡hola {N}! {c.capitalize()} es un buen lugar. ¿de que quieres hablar?',
                            f'apuntado todo, {N}. ¿en que te puedo ayudar?']))
    return out

def recuerdos_persona():
    out = []
    for n in NOMBRES[::3]:
        N = n.capitalize()
        e = random.choice(range(10, 55, 5))
        c = random.choice(CIUDADES)
        f = random.choice(COMIDAS)
        co = random.choice(COLORES)
        out.append(reg(f'sabes cuantos años tengo?',
                       [f'segun me dijiste, tienes {e} años.']))
        out.append(reg(f'donde vivo, recuerdas?',
                       [f'me dijiste que vives en {c.capitalize()}.']))
        out.append(reg(f'como me llamo?',
                       [f'te llamas {N}. no lo olvido.']))
        out.append(reg(f'que comida me gusta?',
                       [f'dijiste que te gusta {f}. ¿te prepara algo hoy?']))
        out.append(reg(f'que color me gusta?',
                       [f'tu color favorito es el {co}.']))
    return out

def comidas_horas():
    out = []
    horas = ['7 de la mañana','8 de la mañana','12 del dia','1 de la tarde','8 de la noche','9 de la noche']
    for h in horas:
        for f in COMIDAS:
            out.append(reg(f'que tal si comemos {f} a las {h}',
                           [f'{f.capitalize()} a las {h}: ¡excelente eleccion! ¿lo preparas tu?',
                            f'me parece perfecto. {f.capitalize()} a las {h} suena delicioso.']))
    for tipo in ['desayuno','almuerzo','cena']:
        out.append(reg(f'que me recomiendas para el {tipo}?',
                       [f'para el {tipo} algo rico: {random.choice(COMIDAS)}. ¿tienes los ingredientes?',
                        f'depende de tu antojo: {random.choice(COMIDAS)} o {random.choice(COMIDAS)}. ¿que tienes en casa?']))
    return out

def charla_hora_dia():
    saludos = ['buenos dias {N}, que hoy sea un gran dia.',
               'buenas tardes {N}, espero que todo vaya bien.',
               'buenas noches {N}, descansa cuando llegue la hora.']
    qs = ['buenos dias','buenas tardes','buenas noches','que tal tu dia','como amaneciste','hasta mañana']
    out = []
    for n in NOMBRES[::2]:
        N = n.capitalize()
        for i, q in enumerate(qs[:3]):
            out.append(reg(f'{q} {n}', [saludos[i].format(N=N), f'¡{q}, {N}! ¿como vas hoy?']))
        out.append(reg(f'{q} todo el mundo soy {n}', [f'¡{q}, {N}! aqui presente para lo que necesites.']))
        out.append(reg(f'{q}, soy {n}, como estas?', [f'yo muy bien, {N}, gracias por preguntar. ¿y tu?']))
    return out

def hobbies_conv():
    out = []
    for a in ACTIVIDADES:
        for d in ['fines de semana','las tardes','las noches','los sabados','los domingos']:
            out.append(reg(f'que haces los {d}, tu?', [f'yo converso contigo todo el dia. ¿tu que haces los {d}?',
                                                       f'los {d} suelo aprender de charlas como esta. ¿y tu plan?']))
        out.append(reg(f'te gusta {a}?', [f'a mi me encanta conversar, pero {a} suena muy bien. ¿tu lo practicas?',
                                          f'¡{a} es genial! ¿desde cuando te gusta?']))
    return out

def cumple_de_persona():
    out = []
    for n in NOMBRES:
        N = n.capitalize()
        for d in range(1, 29):
            for m in MESES:
                out.append(reg(f'el cumpleaños de {n} es el {d} de {m}',
                               [f'apuntado: {N} cumple años el {d} de {m}. ¿hay plan de fiesta?',
                                f'buen dia para celebrar a {N}. no lo olvidare.']))
    return out

def rutas_ciudades():
    out = []
    for c1 in CIUDADES:
        for c2 in CIUDADES:
            if c1 == c2: continue
            for t in TRANSPORTE[:4]:
                out.append(reg(f'de {c1} a {c2} en {t}',
                               [f'de {c1.capitalize()} a {c2.capitalize()} en {t}: revisa la ruta, sal con tiempo y lleva agua.',
                                f'buena ruta. el {t} entre {c1.capitalize()} y {c2.capitalize()} exige planear el viaje.']))
    return out

def gen_todos():
    fams = [saludos(), presentaciones_ciudad(), gustos_comida(), gustos_musica_color(),
            gustos_deporte_actividad(), planes_viajes(), planes_destinos(), emociones_gen(),
            familia_gen(), cumple_gen(), semana_gen(), profesiones_gen(), mascotas_gen(),
            clima_gen(), datos_personales(), recuerdos_persona(), comidas_horas(),
            charla_hora_dia(), hobbies_conv(), cumple_de_persona(), rutas_ciudades()]
    return fams

if __name__ == '__main__':
    fams = gen_todos()
    vistos = set()
    out = []
    for i, f in enumerate(fams):
        cnt = 0
        for r in f:
            clave = re.sub(r'\s+', ' ', r['q'].strip().lower())
            if clave in vistos: continue
            vistos.add(clave)
            out.append({'q': r['q'], 'a': list(dict.fromkeys(r['a']))})
            cnt += 1
        print(i, cnt)
    os.makedirs('/workspace/datasets', exist_ok=True)
    with gzip.open('/workspace/datasets/ia_a_nuevos.json.gz', 'wt', encoding='utf-8') as fjs:
        json.dump(out, fjs, ensure_ascii=False)
    print('TOTAL nuevos:', len(out))
