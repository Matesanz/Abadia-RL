"""La guía: juega la partida entera andando por el mapa. Sabe dónde está todo y qué toca hacer en cada momento del día.

No es una red ni aprende: es quien enseña a la alumna. Contesta que no a dormir y coge la lámpara y el pergamino sin contar
pasos, para que pueda imitarla una red que no ve cuánto lleva el momento.

    uv run imitacion/maestro.py 20     # cuántas partidas de 20 gana ella sola
"""

import collections
import multiprocessing as mp
import sys

import juego
import mapa
import numpy as np
from mapa import DELANTE

NOCHE, PRIMA, TERCIA, SEXTA, NONA, VISPERAS, COMPLETAS = range(7)
NADA, AVANZA, IZQUIERDA, DERECHA, MUEVE_ADSO, DEJA, QR, SI, NO = range(9)
LLAVE2, LLAVE1, PERGAMINO, GAFAS, GUANTES, LIBRO = 4, 8, 16, 32, 64, 128  # lo que lleva Guillermo
LAMPARA, LLAVE3 = 1, 2  # lo que lleva Adso
ADSO, ABAD, JORGE = 1, 3, 6  # en la lista de personajes del motor
ESPEJO_ABIERTO = 0x400
ESPEJO = {1: 0x6D, 2: 0x69, 3: 0x65}  # delante de qué escalón se pulsa QR, según el número romano del pergamino


def en(*sitio):
    """Estar justo en (x, y, altura, orientación)."""
    return lambda q: (q[0], q[1], q[2], q[5]) == sitio


IGLESIA, REFECTORIO, CELDA = en(132, 75, 2, 1), en(56, 57, 2, 1), en(167, 26, 2, 1)


def celda_abad(q):  # si entra con él, le echa
    return 80 <= q[0] < 96 and 48 <= q[1] < 64 and q[2] < 13


def puerta_noche(q):  # de noche está cerrada
    return 157 <= q[0] <= 160 and 38 <= q[1] <= 46 and q[2] < 5


def junto_celda_abad(q):  # donde espera a que salga, sin cortarle el paso
    return abs(q[0] - 101) + abs(q[1] - 61) <= 1 and q[2] == 2


def _camino(nombre):
    """Un camino ya andado en otra partida: [(postura, jugada, si ya tenía lo que se va a buscar)]."""
    return [((x, y, h, bool(d), bool(g), o), a, ya) for (x, y, h, d, g, o), a, ya in mapa.CAMINOS[nombre]]


CAMINO = {n: _camino(n) for n in ("llave3", "pergamino", "llave1")}


def _vuelta_celda():
    """Una vuelta por la celda en la que no se repite ninguna postura: {(x, y, orientación): jugada}."""
    x, y, o = 167, 26, 1
    vuelta = {}
    for a in [1] * 4 + [3] + [1] * 4 + [3] + [1] * 4 + [3] + [1] * 2 + [2] + [1] * 6:
        vuelta[x, y, o] = a
        if a == AVANZA:
            x, y = x + DELANTE[o][0], y + DELANTE[o][1]
        else:
            o = (o + (1 if a == IZQUIERDA else -1)) % 4
    return vuelta


VUELTA = _vuelta_celda()
SUELO = None  # el mapa, uno para todas las partidas del proceso


class Fin(Exception):
    """Se ha acabado la partida, y cómo."""


class Maestro:
    def __init__(self, i: dict, semilla: int) -> None:
        global SUELO
        if SUELO is None:
            SUELO = mapa.lee_mapa()
        self.suelo = SUELO
        self.i = i
        self.azar = np.random.default_rng(semilla)
        self.jugadas = []
        self.choques = collections.Counter()  # casillas donde no se ha podido entrar sin que hubiera nadie cerca
        self.veces = collections.Counter()
        self.motor = juego.E.unwrapped
        self.tuvo_libro = self.biblioteca_vista = False

    # --- lo que ve ---

    def momento(self) -> tuple[int, int]:
        if self.i["objetos"] & LIBRO:
            self.tuvo_libro = True  # se lo quita Jorge después: hay que acordarse
        return self.i["dia"], self.i["momento"]

    def personaje(self, n: int) -> tuple[int, int, int, int]:
        """x, y, altura y orientación."""
        return tuple(int(v) for v in self.motor._personajes[n][1:5])

    def donde(self) -> tuple[int, int, int]:
        return self.i["x"], self.i["y"], self.i["orientacion"]

    def lleva(self, objetos: int, adso: int = 0) -> bool:
        de_adso = int(self.motor._personajes[ADSO][5])
        return (int(self.i["objetos"]) & objetos) == objetos and (de_adso & adso) == adso

    def nada_cerca(self) -> bool:
        return all(abs(int(p[1]) - self.i["x"]) + abs(int(p[2]) - self.i["y"]) > 5 for p in self.motor._personajes[2:])

    def suelo_propio(self) -> None:  # el mapa es de todas las partidas: si se cambia, en una copia
        if self.suelo is SUELO:
            self.suelo = mapa.Mapa(self.suelo)

    def aprende(self) -> None:
        self.suelo_propio()
        juego.aprende(self.suelo)

    # --- moverse ---

    def da(self, a: int, vale: bool = True) -> None:
        """Hace una jugada. `vale=False`: palos de ciego, que no son ejemplo de nada."""
        *_, te, co, self.i = juego.E.step(int(a))
        self.apunta(a, te or co)

    def apunta(self, a: int, acabada: bool) -> None:
        self.jugadas.append(int(a))
        self.momento()
        if acabada:
            raise Fin("GANA" if self.motor._estado["completado"] else "muere")
        if self.i["expulsado"]:
            raise Fin("expulsado")

    def espera(self, m, n=float("inf"), a=NADA) -> None:
        while self.momento() == m and n > 0:
            self.da(a)
            n -= 1

    def ve(self, fin, m, no=lambda q: False, lejos=float("inf"), tope=float("inf")) -> bool:
        """Anda hasta `fin` mientras dure el momento `m`, sin pisar `no` y con `lejos` jugadas como mucho. True si llega."""
        plan = []
        fallos = 0
        n0 = len(self.jugadas)

        def evita(q):
            return no(q) or self.choques.get((m, q[:3]), 0) >= 4

        while self.momento() == m and len(self.jugadas) - n0 < lejos:
            q = juego.postura(self.i)
            if fin(q):
                return True
            if not plan:
                suelo = self.suelo
                if fallos:  # rodea a quien estorba
                    suelo = dict(suelo)
                    for p in self.motor._personajes[1 if fallos % 3 else 2 :]:
                        if abs(int(p[1]) - q[0]) + abs(int(p[2]) - q[1]) < 12:
                            self._ocupa(suelo, p)
                plan = mapa.camino(suelo, q, fin, evita, tope)
                if plan is None and fallos:
                    plan = mapa.camino(self.suelo, q, fin, evita, tope)
                if plan is None:
                    self.da(int(self.azar.choice([0, 1, 2, 3])), False)
                    fallos += 1
                if not plan:
                    plan = []
                    if fallos > 40:
                        return False
                    continue
            a = plan.pop(0)
            esperada = mapa.avanza(self.suelo, q) if a == AVANZA else mapa.gira(q, 1 if a == IZQUIERDA else -1)
            self.da(a)
            if self.momento() != m or juego.postura(self.i) == esperada:
                continue
            fallos += 1
            plan = []
            if a == AVANZA and esperada and self.nada_cerca():
                self.choques[m, esperada[:3]] += 1
            if fallos % 6 == 5:
                self.despeja(m, no=no)
                continue
            ax, ay, *_ = self.personaje(ADSO)
            dx, dy = DELANTE[self.i["orientacion"]]
            fx, fy = ax - self.i["x"], ay - self.i["y"]
            # si es Adso quien está delante, que se mueva él
            if a == AVANZA and fallos % 6 < 4 and 0 < fx * dx + fy * dy < 6 and abs(fx * dy) + abs(fy * dx) < 2:
                for _ in range(3):
                    if self.momento() != m:
                        return False
                    self.da(MUEVE_ADSO)
                continue
            for _ in range(int(self.azar.integers(1, 2 + min(fallos, 6)))):
                if self.momento() != m:
                    return False
                a = int(self.azar.choice([0, 1, 4, 2, 3], p=[0.3, 0.1, 0.3, 0.15, 0.15]))
                w = mapa.avanza(self.suelo, juego.postura(self.i))
                self.da(NADA if a == AVANZA and w and no(w) else a, False)
        return False

    @staticmethod
    def _ocupa(suelo: dict, p, menos=None) -> None:
        for dx in (0, 1):
            for dy in (0, 1):
                if (int(p[1]) - dx, int(p[2]) - dy) != menos:
                    suelo[mapa.planta(int(p[3])), int(p[1]) - dx, int(p[2]) - dy] = 60

    def despeja(self, m, n=14, no=lambda q: False) -> None:
        """Atascado con alguien: se aparta unas casillas hacia cualquier lado libre, para que se recoloquen."""
        suelo = dict(self.suelo)
        q = juego.postura(self.i)
        x, y = q[:2]
        for p in self.motor._personajes[1:]:
            self._ocupa(suelo, p, menos=(x, y))
        for lejos in (int(self.azar.integers(5, 10)), 4, 3):
            for o in self.azar.permutation(4):
                ux, uy = DELANTE[int(o)]
                plan = mapa.camino(suelo, q, lambda w: (w[0] - x) * ux + (w[1] - y) * uy >= lejos, no)  # noqa: B023
                if plan and len(plan) < 30:
                    for a in plan[:n]:
                        if self.momento() != m:
                            return
                        self.da(a, False)
                    return
        self.da(MUEVE_ADSO, False)

    def sobre(self, m, camino, objetos=0, adso=0, no=lambda q: False) -> None:
        """Sigue un camino ya andado. Si se sale de él, vuelve por el mapa a donde le pille más cerca."""
        j = None
        fallos = 0
        while self.momento() == m:
            q = juego.postura(self.i)
            ya = self.lleva(objetos, adso)
            if ya and (j is not None and j >= len(camino) or not camino[-1][2]):
                return
            if j is None or j >= len(camino) or camino[j][0] != q or camino[j][2] != ya:
                en_el = [n for n, (w, _, y) in enumerate(camino) if w == q and y == ya and (j is None or n >= j - 12)]
                if not en_el:
                    if fallos % 4 == 3:
                        self.despeja(m, no=no)
                    fallos += 1
                    sitios = {w for w, _, y in camino if y == ya}
                    if not self.ve(lambda w: w in sitios, m, no, lejos=40) and fallos > 40:  # noqa: B023
                        return
                    j = None
                    continue
                j = en_el[-1] if j is None else en_el[0]
            if m == (2, NONA) and not ya:
                nueva = self._insiste_llave3(m, camino, q, no)
                if nueva is not False:
                    j = nueva
                    continue
            if m == (3, NOCHE) and not ya:
                # El abad sale al coger el pergamino: si es demasiado pronto, llega antes de que amanezca.
                # En vez de contar pasos, 14 casillas a cara o cruz.
                if q[1] == 91 and q[5] == 2 and 60 <= q[0] <= 73 and self.azar.random() < 0.5:
                    self.da(NO)
                    continue
                if q[1] in (40, 42) and q[5] == 2 and q[0] <= 129:
                    ax, ay, *_ = self.personaje(ADSO)
                    # esa puerta la abre Adso: que pase él delante, mirando dónde está y no contando órdenes
                    if q[:2] == (129, 42):
                        if not (ay == 40 and ax <= 128) and self.veces["puerta"] < 120:
                            self.veces["puerta"] += 1
                            self.da(MUEVE_ADSO)
                            continue
                        while j < len(camino) and camino[j][1] == MUEVE_ADSO and camino[j][0] == q:
                            j += 1
                    elif q[1] == 40 and q[0] >= 127 and ax >= q[0] and self.veces["puerta"] < 120:
                        self.veces["puerta"] += 1
                        self.ve(lambda w: (w[0], w[1], w[5]) == (129, 42, 2), m, no, lejos=12)
                        j = None
                        continue
            a = camino[j][1]
            self.da(a)
            j += 1
            if j < len(camino) and a == AVANZA and juego.postura(self.i) == q and camino[j][0] != q:  # algo estorba
                j -= 1
                fallos += 1
                if fallos % 3:
                    self.da(MUEVE_ADSO)
                else:
                    self.despeja(m, no=no)

    def _insiste_llave3(self, m, camino, q, no):
        """Si Adso no ha ido a por la llave, otra vez desde el rellano. -> por dónde seguir, o False si no hace falta."""
        ax, ay, *_ = self.personaje(ADSO)
        if q[:2] != (49, 60) or q[5] != 3 or abs(ax - 53) + abs(ay - 55) <= 2 or self.veces["llave3"] >= 4:
            return False
        self.veces["llave3"] += 1
        self.ve(lambda w: (w[0], w[1], w[5]) == (48, 49, 3), m, no, lejos=60)
        q = juego.postura(self.i)
        return next((n for n, (w, a, _) in enumerate(camino) if w == q and a == MUEVE_ADSO), None)

    # --- cada cosa que hay que hacer ---

    def sale_celda(self, m) -> None:
        """Las noches que hay que salir. Fuera de la celda no llega la pregunta de dormir y la noche se acaba: primero
        hay que contestarle que no. Dar una vuelta por la celda hace de reloj, y el NO va a cara o cruz en las
        casillas de antes de la puerta."""
        fallos = 0
        while self.momento() == m and self.i["altura"] == 2 and 160 < self.i["x"] < 173 and 20 < self.i["y"] < 32:
            q = self.donde()
            if q not in VUELTA:
                self.ve(lambda w: (w[0], w[1], w[5]) in VUELTA, m, lejos=1)
                continue
            if (q[0] == 169 and q[2] == 3 or q == (169, 26, 2)) and self.azar.random() < (0.6 if q[1] > 28 else 0.5):
                self.da(NO)
                continue
            self.da(VUELTA[q])
            if self.momento() == m and self.donde() == q:
                fallos += 1
                self.da(MUEVE_ADSO if fallos % 3 else int(self.azar.choice([IZQUIERDA, DERECHA])), False)

    def sigue_abad(self, m, n=float("inf")) -> None:
        """Pegado al abad."""
        while self.momento() == m and n > 0:
            x, y, h, o = self.personaje(ABAD)
            k = len(self.jugadas)
            if m == (3, TERCIA) and self.i["objetos"] & PERGAMINO:
                # que le quite el pergamino: lo coge si Guillermo está justo dos casillas delante de él
                sitio = x + 2 * DELANTE[o][0], y + 2 * DELANTE[o][1]

                def delante(q):
                    return q[:2] == sitio and abs(q[2] - h) < 4  # noqa: B023

                if (self.i["x"], self.i["y"]) == sitio:
                    self.da(NADA)
                elif not self.ve(delante, m, lejos=3) and len(self.jugadas) == k:
                    self.da(NADA)
                n -= max(1, len(self.jugadas) - k)
                continue

            def cerca(q):
                return abs(q[0] - x) + abs(q[1] - y) <= 3 and abs(q[2] - h) < 4  # noqa: B023

            if cerca((self.i["x"], self.i["y"], self.i["altura"])):
                self.da(NADA)
                n -= 1
            else:
                self.ve(cerca, m, celda_abad, lejos=3, tope=2500)
                n -= max(1, len(self.jugadas) - k)
                if len(self.jugadas) == k and self.momento() == m:
                    self.da(NADA)

    def severino(self, m) -> None:
        """Nona del 5: el abad va a la celda de Severino. Se le pisan los talones, yendo a donde estaba hace dos casillas."""
        rastro = []
        quieto = 0
        antes = None
        while self.momento() == m:
            x, y, h, o = aqui = self.personaje(ABAD)
            c = aqui[:3]
            if c in rastro:
                del rastro[rastro.index(c) + 1 :]
            else:
                rastro.append(c)
            self.aprende()  # las puertas que él abre
            w = rastro[max(0, len(rastro) - 3)]
            dx, dy = DELANTE[o]
            suelo = dict(self.suelo)
            self._ocupa(suelo, (0, x, y, h))

            def sitio(q):  # le vale esté él mirando a donde mire, y no le corta el paso
                ex, ey = q[0] - x, q[1] - y  # noqa: B023
                frente, lado = ex * dx + ey * dy, abs(ex * dy) + abs(ey * dx)  # noqa: B023
                cerca = -6 <= ex < 6 and -6 <= ey < 6 and mapa.planta(q[2]) == mapa.planta(h)  # noqa: B023
                return cerca and not (0 < frente < 7 and lado < 2) and abs(ex) + abs(ey) > 1

            def aparta(fin):
                plan = mapa.camino(suelo, juego.postura(self.i), fin, celda_abad, 4000)  # noqa: B023
                return plan[0] if plan else NADA

            a = NADA
            ex, ey = self.i["x"] - x, self.i["y"] - y
            frente = ex * dx + ey * dy
            quieto = quieto + 1 if c == antes else 0
            antes = c
            if frente > 0 and abs(ey * dx) + abs(ex * dy) <= abs(frente):  # viene de cara: esperarle quieto
                if quieto >= 6:  # si se atasca, dejarle pasar
                    a = aparta(lambda q: sitio(q) or (q[0] - x) * dx + (q[1] - y) * dy >= 6)  # noqa: B023
            elif quieto >= 12 and x < 100:
                quieto = 0
                self.despeja(m, 8, celda_abad)
                continue
            elif quieto >= 4 and x < 100 and abs(ex) + abs(ey) < 4:  # se estorban: apartarse un poco, siempre igual
                a = aparta(lambda q: sitio(q) and abs(q[0] - x) + abs(q[1] - y) >= 5)  # noqa: B023
            elif len(rastro) > 2 and (self.i["x"], self.i["y"]) != w[:2]:
                for tol in (0, 1, 2):
                    plan = mapa.camino(
                        suelo,
                        juego.postura(self.i),
                        lambda q: abs(q[0] - w[0]) + abs(q[1] - w[1]) <= tol and abs(q[2] - w[2]) <= 1,  # noqa: B023
                        celda_abad,
                        4000,
                    )
                    if plan is not None:
                        break
                a = plan[0] if plan else NADA
            self.da(a)

    def recupera_pergamino(self, m) -> None:
        """Coger el pergamino de la celda del abad cuando él esté lejos."""
        self.sigue_abad(m, max(0, 130 - self.i["pasos_momento"]))
        self.ve(junto_celda_abad, m, celda_abad)

        def lejos_abad():
            x, y, *_ = self.personaje(ABAD)
            return abs(x - 95) + abs(y - 54) >= 45

        quieto = 0
        antes = None
        while self.momento() == m and self.i["pasos_momento"] < 480:
            c = self.personaje(ABAD)[:2]
            quieto = quieto + 1 if c == antes else 0
            antes = c
            if quieto >= 25 and 96 <= c[0] < 125:  # no puede salir: dejarle libre el pasillo y volver cuando pase
                quieto = 0
                self.ve(lambda q: q[0] >= 130, m, celda_abad, lejos=60)
                for _ in range(60):
                    if self.momento() != m or lejos_abad():
                        break
                    self.da(NADA)
                self.ve(junto_celda_abad, m, celda_abad, lejos=90)
                continue
            if lejos_abad():
                self.ve(lambda q: self._dos_delante(q) == (84, 60) and q[2] == 2, m)
                for _ in range(4):
                    if self.i["objetos"] & PERGAMINO or self.momento() != m:
                        break
                    self.da(NADA)
                self.ve(lambda q: q[0] >= 99, m)
                return
            self.da(NADA)

    @staticmethod
    def _dos_delante(q) -> tuple[int, int]:
        return q[0] + 2 * DELANTE[q[5]][0], q[1] + 2 * DELANTE[q[5]][1]

    def coge(self, m, sitio, objeto) -> None:
        """Ir a la postura desde la que se coge algo e insistir hasta tenerlo."""
        n = 0
        while not self.lleva(objeto) and self.momento() == m and n < 12:
            self.ve(en(*sitio), m, lejos=400)
            for _ in range(4):
                if self.lleva(objeto) or self.momento() != m:
                    return
                self.da(NADA)
            n += 1
            if n % 3 == 0:
                self.despeja(m)

    def lampara(self, m) -> None:
        """Que Adso coja la lámpara de la cocina: entrar por delante de él, girar tres veces mientras llega a la altura
        de la mesa y mandarle hacia ella. Las posturas hacen de reloj."""
        n = 0
        while not self.lleva(0, LAMPARA) and self.momento() == m and n < 12:
            self.ve(en(87, 39, 0, 3), m, lejos=400)
            while self.momento() == m and not self.lleva(0, LAMPARA):
                q = self.donde()
                if q[0] == 87 and q[2] == 3 and 39 <= q[1] < 44:
                    self.da(AVANZA)
                elif q[:2] == (87, 44) and q[2] != 0:
                    self.da(DERECHA)
                else:
                    break
                if self.donde() == q:
                    break
            for _ in range(3):
                if self.donde() != (87, 44, 0) or self.lleva(0, LAMPARA) or self.momento() != m:
                    break
                self.da(MUEVE_ADSO)
            n += 1
            if n % 4 == 0:
                self.despeja(m)
            if not self.lleva(0, LAMPARA):
                self.ve(lambda q: q[:3] == (87, 35, 0), m, lejos=60)

    def ultima_noche(self, m) -> None:
        """Gafas, espejo, Jorge y la salida. Mira lo que ya está hecho, para poder retomarla a medias."""

        def abierto():
            return bool(int(self.i["bonus"]) & ESPEJO_ABIERTO)

        if not self.i["objetos"] & GAFAS and not abierto():
            self.ve(lambda q: q[2] >= 24, m, puerta_noche)
            self.ve(lambda q: self._dos_delante(q) == (27, 35) and q[2] == 24, m)
            for _ in range(8):
                if self.i["objetos"] & GAFAS:
                    break
                self.da(NADA)
        if not abierto():
            if not int(self.motor._estado["numero_romano"]):
                self.da(NADA)
                self.da(NADA)
            numero = int(self.motor._estado["numero_romano"])
            if not numero:
                raise Fin("sin número")
            self.ve(lambda q: q[2] >= 24 and q[1] >= 97 and 30 <= q[0] < 48, m)
            self.aprende()
            self.ve(lambda q: q[:3] == (34, ESPEJO[numero], 26), m)
            for _ in range(4):
                if abierto():
                    break
                self.da(QR)
        if not self.tuvo_libro:
            self._libro(m)
        while self.personaje(JORGE)[0] == 18 and self.i["x"] < 32 and self.i["y"] >= 90:
            self.da(NADA)
        self.aprende()
        self.ve(lambda q: 24 <= q[2] < 30 and q[0] < 32 and 32 <= q[1] < 48, m)
        self.espera(m, 300)
        raise Fin("no acaba")

    def _libro(self, m) -> None:
        """Detrás del espejo no hay mapa: se aprende al entrar."""
        if not self.biblioteca_vista:
            self.suelo_propio()
            self.biblioteca_vista = True
            for p in [p for p in self.suelo if p[0] == 22 and p[1] < 34 and p[2] >= 96]:
                self.suelo.pop(p)
        if not (self.i["x"] < 30 and self.i["y"] >= 96):
            self.da(NADA)
            self.aprende()
            self.ve(lambda q: q[2] >= 24 and q[0] < 30 and q[1] >= 96, m)
            self.da(NADA)
        self.aprende()
        for r in (6, 4, 3, 2, 1):
            self.ve(lambda q: q[2] >= 24 and abs(q[0] - 18) + abs(q[1] - 103) <= r, m)  # noqa: B023
            self.aprende()
            for a in (NADA, NADA, IZQUIERDA) * 4:
                if self.tuvo_libro:
                    return
                self.da(a)
            if self.tuvo_libro:
                return
        raise Fin("sin libro")

    # --- qué toca en cada momento ---

    def juega_momento(self) -> None:
        m = dia, hora = self.momento()
        if hora in (PRIMA, VISPERAS):
            self.ve(IGLESIA, m, (lambda q: q[0] < 0x60) if hora == PRIMA else lambda q: False)
            self.espera(m, 1)
        elif hora == SEXTA:
            self.ve(REFECTORIO, m, celda_abad)
            self.espera(m, 1)
            self.veces[m] += 1
            if self.veces[m] % 450 == 0:
                self.despeja(m)
        elif hora == COMPLETAS:
            self.ve(CELDA, m)
            self.espera(m, 1)
        elif hora == TERCIA:
            self._tercia(m, dia)
        elif hora == NONA:
            self._nona(m, dia)
        else:
            self._noche(m, dia)

    def _tercia(self, m, dia) -> None:
        if dia == 3:
            self.sigue_abad(m)
        elif dia in (5, 6) and self.i["objetos"] & LLAVE1 and not self.i["objetos"] & PERGAMINO:
            self.recupera_pergamino(m)
            dentro = self.i["objetos"] & PERGAMINO and celda_abad((self.i["x"], self.i["y"], 2))
            self.ve(REFECTORIO, m, (lambda q: False) if dentro else celda_abad)
            self.espera(m)
        else:
            self.sigue_abad(m, 60)
            self.ve(REFECTORIO, m)
            self.espera(m)

    def _nona(self, m, dia) -> None:
        if dia == 1:
            self.sigue_abad(m)
            return
        if dia == 2:
            self.sobre(m, CAMINO["llave3"], adso=LLAVE3)
        elif dia == 3:
            self.lampara(m)
        elif dia == 5:
            self.severino(m)
        elif dia == 6:
            self.coge(m, (53, 55, 15, 1), LLAVE2)
            self.coge(m, (105, 85, 2, 0), GUANTES)
        self.ve(IGLESIA, m, celda_abad)
        self.espera(m)

    def _noche(self, m, dia) -> None:
        if dia == 7:
            self.sale_celda(m)
            self.ultima_noche(m)
            return
        if dia == 3:
            self.sale_celda(m)
            self.sobre(m, CAMINO["pergamino"], PERGAMINO, no=puerta_noche)
            self.espera(m, 1)
            return
        x, y, o = self.donde()
        fuera = not CELDA((x, y, self.i["altura"], 0, 0, o)) and (x < 165 or y > 45)
        if dia == 5 and (not self.i["objetos"] & LLAVE1 or fuera):
            self.sale_celda(m)
            self.sobre(m, CAMINO["llave1"], LLAVE1, no=puerta_noche)
        self.ve(CELDA, m, puerta_noche)
        self.espera(m, a=SI)

    def juega(self) -> str:
        """Juega hasta el final y dice cómo acaba: GANA, muere, expulsado..."""
        try:
            while len(self.jugadas) < 30_000:
                self.juega_momento()
        except Fin as fin:
            return str(fin)
        return "tope"


def _partida(semilla: int) -> tuple:
    _, i = juego.E.reset(seed=semilla)
    maestro = Maestro(i, semilla)
    return maestro.juega(), maestro.momento(), maestro.jugadas


if __name__ == "__main__":
    partidas = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    with mp.Pool(juego.PROCESOS, juego.abre) as p:
        finales = p.map(_partida, range(1_000_000, 1_000_000 + partidas), chunksize=1)
    print("gana", sum(f[0] == "GANA" for f in finales), "de", partidas)
    for (fin, (dia, hora)), n in collections.Counter(f[:2] for f in finales if f[0] != "GANA").most_common():
        print(f"  {n} {fin} en el día {dia}, momento {hora}")
