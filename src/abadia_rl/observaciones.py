"""Observaciones intercambiables: cada observador define su espacio y cómo se rellena."""

from __future__ import annotations

from typing import Any, Literal, Protocol

import numpy as np
from gymnasium import spaces

from . import _motor
from .frases import NUM_FRASES, SIGNIFICADO

GUILLERMO, ADSO = 0, 1
NUM_PERSONAJES = 8
NUM_OBJETOS = 8
LADO_SALA = 24
BLOQUEADO = 2
ALCANCE = 40  # lo más lejos, en casillas, que algo puede verse

# Reparto del vector `estado` de ObservadorVisible, con el índice donde empieza cada bloque:
#   0 Guillermo: x, y, altura       31 obsequium
#   3 su orientación (4)            32 planta (3)
#   7 sus objetos (8)               35 si la cámara sigue a Guillermo
#  15 los objetos de Adso (8)       36 última frase, o ninguna (57)
#  23 día                           93 número del pergamino, si se ha leído (3)
#  24 momento del día (7)           96 los otros 7 personajes: visible, x, y, orientación (4)
#                                  145 los 8 objetos: visible en el suelo, x, y
# Con `frases="significado"` la última frase ocupa 18 en vez de 57 y lo que va detrás se adelanta 39.
TAM_ESTADO = 169
CODIFICACIONES = {"numero": np.eye(NUM_FRASES + 1, dtype=np.float32), "significado": SIGNIFICADO}

# Casilla delantera derecha del cuerpo respecto a (x, y), para cada orientación.
_DELANTERA_DERECHA = ((0, 0), (0, -1), (-1, -1), (-1, 0))

# Tablas para traducir de golpe la rejilla del motor: 4 bits de altura y 4 de ocupación.
_desnivel = (np.arange(256) & 0x0F) - np.arange(-255, 256)[:, None]
_RELATIVA = np.where(np.abs(_desnivel) <= 1, _desnivel, BLOQUEADO).astype(np.int8)
_OCUPADA = (np.arange(256) >> 4 & 3).astype(np.int8)


class Observador(Protocol):
    espacio: spaces.Space
    necesita_imagen: bool

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> Any: ...


def _bits(valor: int, n: int) -> list[float]:
    return [float(valor >> i & 1) for i in range(n)]


class ObservadorVisible:
    """Lo que un jugador ve en la pantalla y en el marcador, y nada más.

    `casillas`: dos capas de enteros.
      - Suelo respecto a Guillermo: -1 baja un escalón, 0 llano, 1 sube un escalón, 2 bloqueado.
      - Quién la ocupa: 0 nadie, 1 un personaje, 2 Adso, 3 Guillermo (solo con la sala entera).
    `estado`: números en [-1, 1]. Lo que no está en la pantalla va a cero.

    Con `frases="numero"` la última frase es una casilla entre 57 y `estado` mide 169. Con
    `frases="significado"` son su tipo, lugar y objeto (ver `frases.py`) y mide 130.

    Con `ventana=n` (impar) las casillas son un cuadro de n×n centrado en Guillermo y girado
    para que siempre mire hacia arriba; las posiciones y orientaciones de los demás se giran
    igual. Con `ventana=None` es la sala entera, 24×24 y sin girar.
    """

    necesita_imagen = False

    def __init__(
        self, ventana: int | None = 15, frases: Literal["numero", "significado"] = "numero"
    ) -> None:
        if ventana is not None and (ventana < 1 or ventana % 2 == 0):
            raise ValueError("ventana debe ser un número impar positivo, o None para la sala entera")
        if frases not in CODIFICACIONES:
            raise ValueError(f"frases debe ser una de {', '.join(CODIFICACIONES)}")
        self.ventana = ventana
        self._codigos = CODIFICACIONES[frases]
        self._tras_frase = 36 + self._codigos.shape[1]  # donde sigue el vector tras la frase
        self._tam_estado = TAM_ESTADO - 93 + self._tras_frase
        self._cruda = np.zeros((LADO_SALA, LADO_SALA), np.uint8)
        self._objetos = np.zeros((NUM_OBJETOS, 3), np.int32)
        lado = ventana or LADO_SALA
        self.espacio = spaces.Dict(
            {
                "casillas": spaces.Box(-1, 3, (2, lado, lado), np.int8),
                "estado": spaces.Box(-1.0, 1.0, (self._tam_estado,), np.float32),
            }
        )

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> dict[str, np.ndarray]:
        filas = personajes.tolist()
        return {
            "casillas": self._casillas(estado, filas[GUILLERMO]),
            "estado": self._vector(estado, filas),
        }

    def _casillas(self, estado: dict[str, Any], guillermo: list[int]) -> np.ndarray:
        _, gx, gy, altura, orientacion, _ = guillermo
        n = self.ventana
        lado = n or LADO_SALA
        capas = np.zeros((2, lado, lado), np.int8)
        capas[0] = BLOQUEADO
        x, y = gx - estado["rejilla_x"], gy - estado["rejilla_y"]
        # Si la cámara sigue a otro, Guillermo puede no estar en la sala que se ve.
        en_sala = 0 < x < LADO_SALA and 0 < y < LADO_SALA and estado["guillermo_en_planta"]
        if estado["a_oscuras"] or (n is not None and not en_sala):
            return capas

        _motor.rejilla(self._cruda)
        suelo = _RELATIVA[altura - estado["rejilla_altura"] + 255][self._cruda]
        ocupada = _OCUPADA[self._cruda]
        if en_sala:
            # Ocupa 4 casillas en llano y 1 en una escalera.
            ancho = 0 if estado["en_desnivel"] else 1
            ocupada[y - ancho : y + 1, x - ancho : x + 1] = 3 if n is None else 0
        if n is None:
            capas[0], capas[1] = suelo, ocupada
            return capas

        if not estado["en_desnivel"]:
            # Centro: de sus 4 casillas, la delantera derecha. Así el cuerpo cae siempre igual.
            dx, dy = _DELANTERA_DERECHA[orientacion]
            x, y = x + dx, y + dy
        # Copia la parte de la ventana que cae dentro de la sala; el resto queda bloqueado.
        x0, y0 = x - n // 2, y - n // 2
        xa, xb, ya, yb = max(x0, 0), min(x0 + n, LADO_SALA), max(y0, 0), min(y0 + n, LADO_SALA)
        capas[0, ya - y0 : yb - y0, xa - x0 : xb - x0] = suelo[ya:yb, xa:xb]
        capas[1, ya - y0 : yb - y0, xa - x0 : xb - x0] = ocupada[ya:yb, xa:xb]
        # Mirando a -y (1) ya está hacia arriba. Desde ahí, un cuarto de vuelta por orientación.
        if orientacion == 0:  # +x
            capas = capas.transpose(0, 2, 1)[:, ::-1]
        elif orientacion == 2:  # -x
            capas = capas.transpose(0, 2, 1)[:, :, ::-1]
        elif orientacion == 3:  # +y
            capas = capas[:, ::-1, ::-1]
        return np.ascontiguousarray(capas)

    def _vector(self, estado: dict[str, Any], filas: list[list[int]]) -> np.ndarray:
        _, gx, gy, altura, orientacion, objetos = filas[GUILLERMO]
        girado = self.ventana is not None

        def relativa(x: int, y: int) -> tuple[float, float]:
            """(derecha, abajo) en el mismo sistema que las casillas, en fracción de pantalla."""
            dx, dy = x - gx, y - gy
            if girado:
                dx, dy = ((dy, -dx), (dx, dy), (-dy, dx), (-dx, -dy))[orientacion]
            return dx / ALCANCE, dy / ALCANCE

        # Casi todo es cero: solo se escriben los demás valores.
        v = np.zeros(self._tam_estado, np.float32)
        fin = self._tras_frase
        v[0:3] = gx / 255, gy / 255, altura / 255
        v[3 + orientacion] = 1
        v[7:15] = _bits(objetos, 8)
        v[15:23] = _bits(filas[ADSO][5], 8)
        v[23] = min(estado["dia"], 7) / 7
        v[24 + estado["momento"]] = 1
        v[31] = estado["obsequium"] / 31
        v[32 + estado["planta"]] = 1
        v[35] = estado["camara"] == 0
        v[36:fin] = self._codigos[estado["ultima_frase"]]
        if estado["numero_leido"]:
            v[fin - 1 + estado["numero_leido"]] = 1
        if not estado["a_oscuras"]:
            for i, (visible, x, y, _altura, ori, _objetos) in enumerate(filas[1:]):
                if visible:
                    p = fin + 3 + 7 * i
                    v[p : p + 3] = 1, *relativa(x, y)
                    v[p + 3 + ((ori - orientacion) % 4 if girado else ori)] = 1
            _motor.objetos(self._objetos)
            for i, (visible, x, y) in enumerate(self._objetos.tolist()):
                if visible:
                    p = fin + 52 + 3 * i
                    v[p : p + 3] = 1, *relativa(x, y)
        return np.clip(v, -1.0, 1.0, out=v)


class ObservadorImagen:
    """La pantalla del juego en grises, a la mitad de tamaño: (1, 100, 160)."""

    necesita_imagen = True

    def __init__(self) -> None:
        self._rgb = np.zeros((200, 320, 3), np.uint8)
        self.espacio = spaces.Box(0, 255, (1, 100, 160), np.uint8)

    def observa(self, estado: dict[str, Any], personajes: np.ndarray) -> np.ndarray:
        _motor.imagen(self._rgb)
        g = self._rgb.astype(np.uint16) @ np.array([77, 150, 29], np.uint16) >> 8
        return (g[::2, ::2] + g[1::2, ::2] + g[::2, 1::2] + g[1::2, 1::2] >> 2).astype(np.uint8)[None]
