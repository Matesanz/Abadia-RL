"""Muchas partidas a la vez para Stable-Baselines3, sin que el reparto de datos sea el freno.

SubprocVecEnv serializa la observación y el `info` de cada partida en cada paso, y eso cuesta
más que el propio juego. Aquí los procesos escriben en memoria compartida y solo se avisan.
"""

from __future__ import annotations

import multiprocessing as mp
import signal
import traceback
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

AVANZA, REINICIA, CIERRA = 0, 1, 2
REVISION = 5.0  # cada cuántos segundos de espera se mira si algún proceso ha muerto


def _espacio_dict(espacio: spaces.Space) -> dict[str, spaces.Box]:
    if not isinstance(espacio, spaces.Dict):
        raise TypeError("PartidasParalelas necesita un observador con espacio Dict, como ObservadorVisible")
    return dict(espacio.spaces)


def _reserva(ctx, forma: tuple[int, ...], tipo) -> tuple[Any, tuple[int, ...], str]:
    tipo = np.dtype(tipo)
    return ctx.RawArray("b", int(np.prod(forma)) * tipo.itemsize), forma, tipo.str


def _vista(reserva) -> np.ndarray:
    memoria, forma, tipo = reserva
    return np.frombuffer(memoria, dtype=tipo).reshape(forma)


def _partida(k: int, crea, campos: tuple[str, ...], reservas, orden, adelante, listo, errores) -> None:
    """Bucle de un proceso: una partida."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C lo atiende el principal, que cierra a los demás
    principal = mp.parent_process()
    try:
        env = crea()
        obs = {c: _vista(r)[k] for c, r in reservas["obs"].items()}
        final = {c: _vista(r)[k] for c, r in reservas["final"].items()}
        acciones, premios, fines, datos, semillas = (
            _vista(reservas[c]) for c in ("acciones", "premios", "fines", "datos", "semillas")
        )

        def escribe(destino, valores) -> None:
            for c, v in valores.items():
                destino[c][...] = v

        while True:
            while not adelante.acquire(timeout=REVISION):
                if not principal.is_alive():  # lo han matado: no hay que quedarse esperando
                    return
            if orden.value == CIERRA:
                break
            if orden.value == REINICIA:
                o, _ = env.reset(seed=None if semillas[k] < 0 else int(semillas[k]))
                escribe(obs, o)
            else:
                o, premios[k], terminada, cortada, info = env.step(int(acciones[k]))
                fines[k] = terminada, cortada
                datos[k] = [info[c] for c in campos]
                if terminada or cortada:
                    escribe(final, o)
                    o, _ = env.reset()
                escribe(obs, o)
            listo.release()
        env.close()
    except BaseException:
        errores.put((k, traceback.format_exc()))
        listo.release()


class PartidasParalelas(VecEnv):
    """Una partida por proceso, comunicadas por memoria compartida.

    `crea` son funciones sin argumentos que devuelven el entorno. De `info` solo llegan los
    `campos`, que tienen que ser números; así no se copia lo que nadie usa.
    """

    def __init__(self, crea: Sequence[Callable[[], gym.Env]], campos: Sequence[str]) -> None:
        n = len(crea)
        # Con fork los hijos heredarían los hilos de torch a medias.
        ctx = mp.get_context("forkserver")
        # Los hijos comparten las bibliotecas ya cargadas: 30 MB por partida en vez de 300.
        ctx.set_forkserver_preload(["abadia_rl.paralelo"])
        espacio, acciones = _espacios(ctx, crea[0])
        self._cajas = _espacio_dict(espacio)
        self.campos = tuple(campos)
        reservas = {
            **{b: {c: _reserva(ctx, (n, *e.shape), e.dtype) for c, e in self._cajas.items()} for b in ("obs", "final")},
            "acciones": _reserva(ctx, (n,), np.int64),
            "premios": _reserva(ctx, (n,), np.float32),
            "fines": _reserva(ctx, (n, 2), np.bool_),
            "datos": _reserva(ctx, (n, len(self.campos)), np.int32),
            "semillas": _reserva(ctx, (n,), np.int64),
        }
        self._obs = {c: _vista(r) for c, r in reservas["obs"].items()}
        self._final = {c: _vista(r) for c, r in reservas["final"].items()}
        self._acciones, self._premios, self._fines, self._datos, self._semillas = (
            _vista(reservas[c]) for c in ("acciones", "premios", "fines", "datos", "semillas")
        )
        self._orden = ctx.RawValue("i", REINICIA)
        self._adelante = [ctx.Semaphore(0) for _ in range(n)]
        self._listo = ctx.Semaphore(0)
        self._errores = ctx.SimpleQueue()
        self._cerrado = False
        self._procesos = [
            ctx.Process(
                target=_partida, daemon=True,
                args=(k, _Fabrica(f), self.campos, reservas, self._orden, self._adelante[k],
                      self._listo, self._errores),
            )
            for k, f in enumerate(crea)
        ]
        for p in self._procesos:
            p.start()
        super().__init__(n, espacio, acciones)

    def _manda(self, orden: int) -> None:
        self._orden.value = orden
        for s in self._adelante:
            s.release()

    def _espera(self) -> None:
        for _ in range(self.num_envs):
            while not self._listo.acquire(timeout=REVISION):
                muertos = [k for k, p in enumerate(self._procesos) if not p.is_alive()]
                if muertos and self._errores.empty():
                    raise RuntimeError(f"Se han cerrado de golpe los procesos de las partidas {muertos}")
        if not self._errores.empty():
            k, texto = self._errores.get()
            raise RuntimeError(f"Ha fallado la partida {k}:\n{texto}")

    def _copia_obs(self) -> dict[str, np.ndarray]:
        return {c: v.copy() for c, v in self._obs.items()}

    def reset(self) -> dict[str, np.ndarray]:
        self._semillas[:] = [-1 if s is None else s for s in self._seeds]  # las que haya puesto seed()
        self._reset_seeds()
        self._manda(REINICIA)
        self._espera()
        return self._copia_obs()

    def step_async(self, actions: np.ndarray) -> None:
        self._acciones[:] = actions
        self._manda(AVANZA)

    def step_wait(self):
        self._espera()
        infos = [dict(zip(self.campos, fila)) for fila in self._datos.tolist()]
        fines = self._fines.any(axis=1)
        for k in np.flatnonzero(fines):
            terminada, cortada = self._fines[k]
            infos[k]["TimeLimit.truncated"] = bool(cortada and not terminada)
            infos[k]["terminal_observation"] = {c: v[k].copy() for c, v in self._final.items()}
        return self._copia_obs(), self._premios.copy(), fines, infos

    def close(self) -> None:
        if self._cerrado:
            return
        self._cerrado = True
        self._manda(CIERRA)
        for p in self._procesos:
            p.join(timeout=REVISION)
            if p.is_alive():
                p.terminate()

    # Lo que pide la interfaz de VecEnv y aquí no hace falta: los entornos viven en otros procesos.
    def get_attr(self, attr_name, indices=None):
        if attr_name == "render_mode":
            return [None] * len(list(self._get_indices(indices)))
        raise NotImplementedError(f"PartidasParalelas no da acceso a {attr_name}")

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError("PartidasParalelas no permite cambiar los entornos")

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError("PartidasParalelas no permite llamar a los entornos")

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(list(self._get_indices(indices)))


class _Fabrica:
    """Envía la función con cloudpickle, para admitir lambdas y cierres."""

    def __init__(self, f: Callable[[], gym.Env]) -> None:
        self.f = f

    def __call__(self) -> gym.Env:
        return self.f()

    def __getstate__(self) -> bytes:
        import cloudpickle

        return cloudpickle.dumps(self.f)

    def __setstate__(self, datos: bytes) -> None:
        import pickle

        self.f = pickle.loads(datos)


def _lee_espacios(crea, salida) -> None:
    try:
        env = crea()
        salida.send((env.observation_space, env.action_space))
        env.close()
    except BaseException:
        salida.send(traceback.format_exc())


def _espacios(ctx, crea) -> tuple[spaces.Space, spaces.Space]:
    """Los espacios se leen en otro proceso, porque en este abriría una partida."""
    aqui, alli = ctx.Pipe()
    p = ctx.Process(target=_lee_espacios, args=(_Fabrica(crea), alli), daemon=True)
    p.start()
    alli.close()
    try:
        r = aqui.recv()
    except EOFError:
        raise RuntimeError("No se ha podido abrir una partida: su proceso se ha cerrado de golpe") from None
    p.join()
    if isinstance(r, str):
        raise RuntimeError(f"No se ha podido abrir una partida:\n{r}")
    return r
