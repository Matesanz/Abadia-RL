"""Entorno de Gymnasium sobre el motor VIGASOCO."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from . import _motor, datos
from .acciones import ACCIONES, Accion
from .observaciones import GUILLERMO, NUM_FRASES, NUM_PERSONAJES, Observador, ObservadorVisible


@dataclass(frozen=True)
class Recompensas:
    """Pesos de la recompensa. Pon uno a cero para desactivarlo."""

    progreso: float = 1.0  # por punto de progreso: +1 por momento del día, +4 por bonus
    obsequium: float = 0.1  # por punto ganado o perdido (va de 0 a 31)
    pantalla_nueva: float = 0.1  # primera visita a una pantalla en el episodio
    fracaso: float = -5.0
    completado: float = 100.0


def progreso(estado: dict[str, Any]) -> int:
    """Puntos de misión como los calcula el juego, sin el redondeo a cero por debajo de 5."""
    if estado["completado"]:
        return 100
    return 7 * (estado["dia"] - 1) + estado["momento"] + 4 * (estado["bonus"] & 0xFFFF).bit_count()


class AbadiaEnv(gym.Env):
    """Una partida de La Abadía del Crimen.

    El motor usa variables globales, así que solo cabe un entorno abierto por proceso.
    Para jugar varias partidas a la vez usa SubprocVecEnv o AsyncVectorEnv.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}  # el original: 8,3 frames por segundo, 2 por acción
    _abierto: tuple[int, AbadiaEnv] | None = None

    def __init__(
        self,
        render_mode: str | None = None,
        acciones: Sequence[Accion] = ACCIONES,
        observador: Observador | None = None,
        recompensas: Recompensas = Recompensas(),
        frames_por_accion: int = 2,
        max_esperas_iniciales: int = 30,
    ) -> None:
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode no soportado: {render_mode}")
        if frames_por_accion < 1:
            raise ValueError("frames_por_accion debe ser al menos 1")
        otro = AbadiaEnv._abierto
        if otro is not None and otro[0] == os.getpid():
            raise RuntimeError(
                "Ya hay una partida abierta en este proceso. Ciérrala con close() "
                "o usa SubprocVecEnv / AsyncVectorEnv."
            )
        self.render_mode = render_mode
        self.acciones = tuple(Accion(a) for a in acciones)
        self.observador = observador or ObservadorVisible()
        self.recompensas = recompensas
        self.frames_por_accion = frames_por_accion
        self.max_esperas_iniciales = max_esperas_iniciales
        self.action_space = gym.spaces.Discrete(len(self.acciones))
        self.observation_space = self.observador.espacio
        self._personajes = np.zeros((NUM_PERSONAJES, 6), np.int32)
        self._estado: dict[str, Any] = {}
        self._frases: list[int] = []
        self._ultima_frase = NUM_FRASES
        self._pergamino_leido = False
        self._pantallas: set[tuple[int, int]] = set()

        _motor.iniciar(str(datos.comprueba()))
        _motor.dibujar(render_mode is not None or self.observador.necesita_imagen)
        AbadiaEnv._abierto = (os.getpid(), self)

    def _lee(self) -> None:
        self._estado = _motor.estado()
        _motor.personajes(self._personajes)
        self._frases = _motor.frases()
        if self._frases:
            self._ultima_frase = self._frases[-1]
            self._pergamino_leido |= 0 in self._frases  # la frase 0 es la del pergamino
        self._estado["ultima_frase"] = self._ultima_frase
        self._estado["numero_leido"] = self._estado["numero_romano"] if self._pergamino_leido else 0

    def _info(self) -> dict[str, Any]:
        _, x, y, altura, orientacion, objetos = self._personajes[GUILLERMO].tolist()
        return {
            **self._estado,
            "progreso": progreso(self._estado),
            "x": x, "y": y, "altura": altura, "orientacion": orientacion, "objetos": objetos,
            "pantallas_visitadas": len(self._pantallas),
            "frases": self._frases,
        }

    def _empieza(self) -> tuple[Any, dict[str, Any]]:
        self._ultima_frase, self._pergamino_leido = NUM_FRASES, False
        self._lee()
        self._pantallas = {(self._estado["planta"], self._estado["pantalla"])}
        return self.observador.observa(self._estado, self._personajes), self._info()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """`options={"partida": texto}` empieza desde una partida de `guarda()`."""
        super().reset(seed=seed)
        _motor.reiniciar(int(self.np_random.integers(2**31)))
        if options and "partida" in options:
            self._carga(options["partida"])
        elif self.max_esperas_iniciales:
            # El juego es casi determinista: esperar un rato al azar evita memorizar una partida.
            esperas = int(self.np_random.integers(self.max_esperas_iniciales + 1))
            _motor.paso(Accion.NADA, 2 * esperas)
        return self._empieza()

    def step(self, action):
        antes = self._estado
        _motor.paso(int(self.acciones[int(action)]), self.frames_por_accion)
        self._lee()
        ahora, r = self._estado, self.recompensas

        recompensa = r.progreso * (progreso(ahora) - progreso(antes)) if not ahora["completado"] else 0.0
        recompensa += r.obsequium * (ahora["obsequium"] - antes["obsequium"])
        pantalla = (ahora["planta"], ahora["pantalla"])
        # Si Guillermo se queda quieto la cámara sigue a otros: esas pantallas no cuentan.
        if ahora["camara"] == 0 and pantalla not in self._pantallas:
            self._pantallas.add(pantalla)
            recompensa += r.pantalla_nueva
        terminado = ahora["fracasado"] or ahora["completado"]
        if terminado:  # el motor también marca "fracasado" al completar la investigación
            recompensa += r.completado if ahora["completado"] else r.fracaso
        obs = self.observador.observa(ahora, self._personajes)
        return obs, float(recompensa), terminado, False, self._info()

    def render(self):
        if self.render_mode is None:
            return None
        imagen = np.zeros((200, 320, 3), np.uint8)
        _motor.imagen(imagen)
        return imagen

    def guarda(self) -> str:
        """Partida actual como texto, en el formato del motor."""
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "partida"
            _motor.guardar(str(ruta))
            return ruta.read_bytes().decode("latin-1")

    @staticmethod
    def _carga(partida: str) -> None:
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "partida"
            ruta.write_bytes(partida.encode("latin-1"))
            _motor.cargar(str(ruta))

    def close(self) -> None:
        if AbadiaEnv._abierto is not None and AbadiaEnv._abierto[1] is self:
            AbadiaEnv._abierto = None
