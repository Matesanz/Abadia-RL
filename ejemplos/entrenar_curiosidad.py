"""PPO con una recompensa general, curiosidad e imitación de sus propias partidas buenas.

    uv run ejemplos/entrenar_curiosidad.py --nombre prueba --partidas 32 --pasos 10000000

Se puede parar con Ctrl+C y continuar después añadiendo --seguir a la misma orden.
"""

from __future__ import annotations

import argparse
import collections
import functools
import io
import json
import math
import os
import pickle
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper

from abadia_rl import ObservadorVisible, Recompensas
from abadia_rl.paralelo import PartidasParalelas

# Sin premios a medida: solo avanzar en la historia, conservar el obsequium y no perder.
GENERAL = Recompensas(pantalla_nueva=0.0, zona_abad=0.0, frase_guion=0.0)
MAX_PASOS = 20_000  # por partida. Cada día son unos 2.400, y la historia acaba el séptimo
CAMPOS = ("dia", "momento", "x", "y", "altura", "expulsado", "progreso", "obsequium", "pantallas_visitadas", "misa")
FRASE_MISA = 23  # «Oremos»


class OyeMisa(gym.Wrapper):
    """Añade a `info` si en la partida ha llegado a empezar una misa. No cambia la recompensa."""

    def reset(self, **kw):
        self._misa = False
        return self.env.reset(**kw)

    def step(self, accion):
        obs, r, terminada, cortada, info = self.env.step(accion)
        self._misa |= FRASE_MISA in info["frases"]
        info["misa"] = self._misa
        return obs, r, terminada, cortada, info


def crea_partida(reloj: bool = False) -> gym.Env:
    # La codificación de las frases es la original: una casilla por frase.
    return OyeMisa(gym.make("Abadia-v0", max_episode_steps=MAX_PASOS, observador=ObservadorVisible(15, reloj), recompensas=GENERAL))


def ve_el_reloj(red: PPO) -> bool:
    return red.observation_space["estado"] == ObservadorVisible(15, reloj=True).espacio["estado"]


class Arranques(gym.Wrapper):
    """Reparte el entrenamiento entre partidas enteras y partidas que empiezan en un momento avanzado.

    Mientras dura uno de los `momentos`, todas guardan en `carpeta` cómo están al pisar cada zona de 8x8 casillas,
    y de cada zona queda la que llegó con más obsequium y, a igualdad, la que antes llegó: con poco, hay
    momentos que ya no se pueden pasar. Las `avanzada` empiezan en una de esas zonas, más a menudo
    en las poco visitadas (como Go-Explore, Ecoffet et al. 2021) o, según `curriculo`, en las que a veces
    acaban en un avance y a veces no (Florensa et al. 2017). Hasta que haya alguna, desde el principio.
    """

    TARDE = 700  # pasos: más allá el juego ya debería haber avanzado, y esa partida no sirve para empezar

    def __init__(self, env: gym.Env, carpeta: Path, momentos: list[tuple[int, int]], numero: int, avanzada: bool) -> None:
        super().__init__(env)
        self.carpeta, self.momentos, self.numero, self.avanzada = carpeta, set(momentos), numero, avanzada

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.arrancada, self.ahora, self.edad, self.pisadas = False, None, 0, set()
        if self.avanzada and (guardadas := sorted(self.carpeta.glob("*.json"))):
            pesos = self.carpeta / "pesos"
            pesos = json.loads(pesos.read_text()) if pesos.exists() else {}
            p = np.array([pesos.get(g.stem, 0.0) for g in guardadas])
            p = p / p.sum() if p.any() else np.full(len(p), 1 / len(p))
            elegida = guardadas[self.env.unwrapped.np_random.choice(len(guardadas), p=p)]
            opciones = json.loads(elegida.read_text())
            self.arrancada, self.edad, self.ahora = True, opciones.pop("edad"), elegida.stem.split("-")[0]
            obs, info = self.env.reset(options=opciones | {"pasos_momento": self.edad})
        return obs, info

    def step(self, accion):
        obs, r, terminada, cortada, info = self.env.step(accion)
        if (info["dia"], info["momento"]) in self.momentos and not info["expulsado"]:
            zona = zona_de(info)
            ahora = zona.split("-")[0]
            if ahora != self.ahora:
                self.ahora, self.edad, self.pisadas = ahora, 0, set()
            if zona not in self.pisadas and self.edad < self.TARDE:
                self.pisadas.add(zona)
                self._guarda(zona, info)
            self.edad += 1
        info["arrancada"] = self.arrancada
        return obs, r, terminada, cortada, info

    def _guarda(self, zona: str, info: dict) -> None:
        destino = self.carpeta / f"{zona}.json"
        if destino.exists():
            otra = json.loads(destino.read_text())
            if (otra.get("obsequium", -1), -otra["edad"]) >= (info["obsequium"], -self.edad):  # las antiguas no lo dicen
                return
        opciones = {
            "partida": self.env.unwrapped.guarda(), "edad": self.edad, "obsequium": info["obsequium"],
            "ultima_frase": info["ultima_frase"], "pergamino_leido": info["pergamino_leido"],
        }
        escribe_de_golpe(destino, json.dumps(opciones), self.numero)


def nombre_de_zona(dia: int, momento: int, planta: int, x: int, y: int) -> str:
    return f"{dia}.{momento}-{planta}-{x}-{y}"


def zona_de(info: dict) -> str:
    return nombre_de_zona(info["dia"], info["momento"], info["altura"] // 11, info["x"] >> 3, info["y"] >> 3)


def escribe_de_golpe(destino: Path, texto: str, quien: int | str) -> None:
    """Otro proceso puede estar leyendo el mismo fichero."""
    provisional = destino.with_name(f"{destino.name}.{quien}.tmp")
    provisional.write_text(texto)
    provisional.replace(destino)


def crea_con_arranques(carpeta: Path, momentos: list[tuple[int, int]], numero: int, avanzada: bool, reloj: bool = False) -> gym.Env:
    return Arranques(crea_partida(reloj), carpeta, momentos, numero, avanzada)


class Curiosidad(VecEnvWrapper):
    """+1/raíz(n) la primera vez que una partida pisa una zona de 4x4 casillas en cada momento del día.

    n es cuántas partidas de todo el entrenamiento la han pisado ya. Tras la orden de expulsión
    no se paga nada.
    """

    def __init__(self, venv: VecEnv, peso: float = 1.0) -> None:
        super().__init__(venv)
        self.peso = peso
        self.conteos: collections.Counter = collections.Counter()
        self._vistas: list[set] = [set() for _ in range(venv.num_envs)]

    def _premio(self, k: int, info: dict) -> float:
        if info["expulsado"]:
            return 0.0
        zona = (info["dia"], info["momento"], info["altura"] // 11, info["x"] >> 2, info["y"] >> 2)
        if zona in self._vistas[k]:
            return 0.0
        self._vistas[k].add(zona)
        self.conteos[zona] += 1
        return self.peso / math.sqrt(self.conteos[zona])

    def reset(self):
        self._vistas = [set() for _ in self._vistas]
        return self.venv.reset()

    def step_wait(self):
        obs, premios, fines, infos = self.venv.step_wait()
        for k, info in enumerate(infos):
            info["curiosidad"] = self._premio(k, info)
            premios[k] += info["curiosidad"]
            if fines[k]:
                info["zonas"] = len(self._vistas[k])
                self._vistas[k] = set()
        return obs, premios, fines, infos


def tipo_compacto(tipo: np.dtype) -> np.dtype:
    """La mitad de memoria para lo que se guarda: las observaciones son múltiplos de 1/255 y no pierden nada útil."""
    return np.dtype(np.float16) if tipo == np.float32 else tipo


class Memoria:
    """Las mejores partidas propias: las que más avanzan en la historia y, entre ellas, las de mayor `orden`."""

    def __init__(self, cabe: int = 40) -> None:
        self.cabe, self.partidas, self.entradas = cabe, [], 0

    def mete(self, progreso: int, orden: float, obs: dict, acciones: np.ndarray, premios: np.ndarray, gamma: float, clave: str | None = None) -> None:
        """Con `clave`, solo queda la mejor partida de cada clave."""
        if clave is not None:
            if any(p[5] == clave and p[:2] >= (progreso, orden) for p in self.partidas):
                return
            self.partidas = [p for p in self.partidas if p[5] != clave]
        retornos, g = np.zeros(len(premios), np.float32), 0.0
        for t in range(len(premios) - 1, -1, -1):
            g = float(premios[t]) + gamma * g
            retornos[t] = g
        self.partidas.append((progreso, orden, obs, acciones, retornos, clave))
        self.partidas.sort(key=lambda p: p[:2], reverse=True)
        del self.partidas[self.cabe :]
        self.entradas += 1

    def punteras(self) -> int:
        """Cuántas partidas llegan tan lejos como la mejor. Son las primeras de la lista."""
        return sum(p[0] == self.partidas[0][0] for p in self.partidas)

    def muestra(self, rng: np.random.Generator, n: int, dispositivo, foco: float = 0.0):
        """`n` pasos al azar de todas las partidas, pero la fracción `foco` solo de las punteras."""
        finales = np.cumsum([len(p[3]) for p in self.partidas])
        i = rng.integers(finales[-1], size=n)
        if foco:
            k = round(foco * n)
            i[:k] = rng.integers(finales[self.punteras() - 1], size=k)
        cual = np.searchsorted(finales, i, side="right")
        paso = i - np.concatenate(([0], finales[:-1]))[cual]

        def junta(trozo) -> torch.Tensor:
            return torch.as_tensor(np.stack([trozo(self.partidas[a])[b] for a, b in zip(cual, paso)]), device=dispositivo)

        obs = {c: junta(lambda p, c=c: p[2][c]) for c in self.partidas[0][2]}
        return obs, junta(lambda p: p[3]), junta(lambda p: p[4])


class PPOImita(PPO):
    """PPO que además repite sus partidas buenas (self-imitation learning, Oh et al. 2018).

    Solo imita donde salió mejor de lo que la red esperaba. El valor lo aprende PPO por su
    cuenta: si no, la imitación se apaga antes de haber copiado nada.
    """

    lotes, tam_lote = 8, 512
    foco = 0.0  # qué parte de cada lote sale solo de las partidas que más lejos llegan
    descubre = 0.0  # qué parte de cada lote sale de los hallazgos
    tramos = 0.0  # y qué parte de los avances: la mejor partida avanzada de cada zona de salida

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.memoria, self.hallazgos, self.avances = Memoria(cabe=25), Memoria(), Memoria(cabe=900)
        self.rng_imita = np.random.default_rng(self.seed)
        self.usado = 0.0

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "memoria", "hallazgos", "avances", "rng_imita"]

    def train(self) -> None:
        super().train()
        if self.memoria.partidas:
            self._imita()

    def _lote(self):
        partes, quedan = [], self.tam_lote
        for memoria, parte in ((self.hallazgos, self.descubre), (self.avances, self.tramos)):
            n = min(quedan, round(parte * self.tam_lote)) if memoria.partidas else 0
            if n:
                partes.append(memoria.muestra(self.rng_imita, n, self.device))
                quedan -= n
        if quedan:
            partes.append(self.memoria.muestra(self.rng_imita, quedan, self.device, self.foco))
        obs, acciones, retornos = zip(*partes)
        return {c: torch.cat([o[c] for o in obs]) for c in obs[0]}, torch.cat(acciones), torch.cat(retornos)

    def _imita(self) -> None:
        self.policy.set_training_mode(True)
        usados = []
        for _ in range(self.lotes):
            obs, acciones, retornos = self._lote()
            valor, log_prob, _ = self.policy.evaluate_actions(obs, acciones)
            mejora = (retornos - valor.flatten()).clamp(0, 1).detach()
            self.policy.optimizer.zero_grad(set_to_none=True)
            (-(log_prob * mejora).mean()).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            usados.append((mejora > 0).float().mean().item())
        self.usado = float(np.mean(usados))


class EnJuego:
    """Los pasos de la partida en juego. Crece con ella: casi todas acaban mucho antes del máximo."""

    def __init__(self, muestra: dict[str, np.ndarray]) -> None:
        self.pasos, self.columnas = 0, {c: np.empty((256, *a.shape), a.dtype) for c, a in muestra.items()}

    def mete(self, fila: dict[str, np.ndarray]) -> None:
        if self.pasos == len(self.columnas["premio"]):
            self.columnas = {c: np.concatenate((a, np.empty_like(a))) for c, a in self.columnas.items()}
        for c, a in self.columnas.items():
            a[self.pasos] = fila[c]
        self.pasos += 1


class GuardaBuenas(BaseCallback):
    """Pasa a la memoria las partidas que avanzan en la historia, hasta su último avance.

    Lo que juegan después, hasta la última zona nueva, va a los hallazgos: ahí puntúan las que más
    curiosidad ganan y antes, y así no se olvida un sitio encontrado antes de que sirva para avanzar.
    Las que empezaron en un momento avanzado y avanzan van aparte, a los avances, solo hasta su primer
    avance, y queda la más corta de cada zona de salida: así se imita cómo llegar desde cualquier sitio, y no siempre desde el mismo.
    """

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self.jugadas: list = [None] * n
        self.mejor: list = [None] * n  # (progreso, pasos hasta ese avance)
        self.salida: list = [None] * n  # zona en la que empezó
        self.primero: list = [None] * n  # como `mejor`, pero de su primer avance

    def _on_step(self) -> bool:
        v = self.locals
        for k, info in enumerate(v["infos"]):
            fila = {c: a[k].astype(tipo_compacto(a.dtype)) for c, a in self.model._last_obs.items()} | {
                "accion": np.int64(v["actions"][k]), "premio": np.float32(v["rewards"][k] - info["curiosidad"]),
                "curiosidad": np.float32(info["curiosidad"]),
            }
            if self.jugadas[k] is None:
                self.jugadas[k] = EnJuego(fila)
            self.jugadas[k].mete(fila)
            pasos = self.jugadas[k].pasos
            if self.mejor[k] is None:
                self.mejor[k] = (info["progreso"], 0)
                self.salida[k], self.primero[k] = zona_de(info), None
            elif info["progreso"] > self.mejor[k][0]:
                self.primero[k] = self.primero[k] or (info["progreso"], pasos)
                self.mejor[k] = (info["progreso"], pasos)
            if v["dones"][k]:
                progreso, hasta = self.mejor[k]
                jugada = self.jugadas[k].columnas
                if hasta and not info.get("arrancada"):
                    self._mete(self.model.memoria, progreso, -hasta, jugada, slice(hasta), jugada["premio"][:hasta])
                if hasta and info.get("arrancada"):
                    llega, n = self.primero[k]
                    premios = jugada["premio"][:n] + jugada["curiosidad"][:n]
                    self._mete(self.model.avances, llega, -n, jugada, slice(n), premios, self.salida[k])
                gana = jugada["curiosidad"][hasta:pasos]
                gana = gana[: np.max(np.flatnonzero(gana), initial=-1) + 1]
                if len(gana):
                    i = slice(hasta, hasta + len(gana))
                    # Con descuento: si no, ganan las que más tiempo dan vueltas al azar.
                    orden = float(gana @ self.model.gamma ** np.arange(len(gana)))
                    self._mete(self.model.hallazgos, progreso, orden, jugada, i, jugada["premio"][i] + gana)
                self.jugadas[k] = self.mejor[k] = None
        return True

    def _mete(
        self, memoria: Memoria, progreso: int, orden: float, jugada: dict[str, np.ndarray], i: slice, premios: np.ndarray,
        clave: str | None = None,
    ) -> None:
        obs = {c: jugada[c][i].copy() for c in self.model._last_obs}
        memoria.mete(progreso, orden, obs, jugada["accion"][i].copy(), premios, self.model.gamma, clave)


def guarda(modelo: PPOImita, curiosidad: Curiosidad, carpeta: Path) -> None:
    """Todo lo que hace falta para seguir. Se cambia de golpe, por si se corta a medias."""
    red = io.BytesIO()
    modelo.save(red)
    todo = {
        "red": red.getvalue(), "pasos": modelo.num_timesteps, "memoria": vars(modelo.memoria),
        "hallazgos": vars(modelo.hallazgos), "avances": vars(modelo.avances),
        "rng_imita": modelo.rng_imita, "conteos": curiosidad.conteos,
    }
    provisional = carpeta / "ultimo.tmp"
    with provisional.open("wb") as f:
        pickle.dump(todo, f)
        f.flush()
        os.fsync(f.fileno())
    provisional.replace(carpeta / "ultimo.pkl")


def _al_primer_avance(p: tuple, gamma: float) -> tuple:
    """Los avances de antes llegaban hasta el último, y todos salían de la sexta del día 2."""
    _, _, obs, acciones, retornos, zona = p
    premios = retornos - gamma * np.concatenate((retornos[1:], [0.0]))
    n = int(np.argmax(premios > GENERAL.progreso / 2)) + 1
    retornos = retornos[:n] - (retornos[n] if n < len(retornos) else 0.0) * gamma ** np.arange(n, 0, -1)
    return 11, -n, {c: a[:n].copy() for c, a in obs.items()}, acciones[:n].copy(), retornos.astype(np.float32), f"2.3-{zona}"


def recupera(modelo: PPOImita, curiosidad: Curiosidad, carpeta: Path) -> None:
    with (carpeta / "ultimo.pkl").open("rb") as f:
        todo = pickle.load(f)
    modelo.set_parameters(io.BytesIO(todo["red"]), device=modelo.device)
    modelo.num_timesteps, modelo.rng_imita = todo["pasos"], todo["rng_imita"]
    for memoria, nombre in ((modelo.memoria, "memoria"), (modelo.hallazgos, "hallazgos"), (modelo.avances, "avances")):
        guardada = todo.get(nombre, {"partidas": [], "entradas": 0})
        memoria.partidas, memoria.entradas = guardada["partidas"], guardada["entradas"]  # cuántas caben no: manda el código
    # Antes se ordenaban sin descuento. El retorno del primer paso se le parece lo bastante.
    modelo.hallazgos.partidas = [(p[0], min(p[1], float(p[4][0])), *p[2:]) for p in modelo.hallazgos.partidas]
    for memoria in (modelo.memoria, modelo.hallazgos):
        memoria.partidas = [(*p[:5], None) for p in memoria.partidas]  # antes no había clave
    for memoria in (modelo.memoria, modelo.hallazgos, modelo.avances):
        memoria.partidas = [
            (*p[:2], {c: a.astype(tipo_compacto(a.dtype)) for c, a in p[2].items()}, *p[3:]) for p in memoria.partidas
        ]
    modelo.avances.partidas = [p if "." in p[5] else _al_primer_avance(p, modelo.gamma) for p in modelo.avances.partidas]
    modelo.avances.partidas.sort(key=lambda p: p[:2], reverse=True)
    modelo.hallazgos.partidas.sort(key=lambda p: p[:2], reverse=True)
    curiosidad.conteos = todo["conteos"]


class ReparteArranques(BaseCallback):
    """Deja a las partidas avanzadas con qué peso empezar en cada zona.

    Una parte sale de lo poco visitada que está. La otra, `curriculo`, de lo incierto que es avanzar
    empezando en ella: ni las que ya domina ni las que nunca le salen enseñan mucho.
    """

    OLVIDO = 0.95  # lo que pesa cada intento anterior: la red cambia y lo viejo deja de valer

    def __init__(self, curiosidad: Curiosidad, carpeta: Path, momentos: list[tuple[int, int]], curriculo: float) -> None:
        super().__init__()
        self.curiosidad, self.carpeta, self.momentos, self.curriculo = curiosidad, carpeta, set(momentos), curriculo
        self.inicio: dict[int, tuple[str, int]] = {}  # de cada partida avanzada en juego: zona y progreso
        self.intentos: dict[str, tuple[float, float]] = {}  # de cada zona: avances e intentos

    def _on_step(self) -> bool:
        for k, (fin, info) in enumerate(zip(self.locals["dones"], self.locals["infos"])):
            if info["arrancada"] and k not in self.inicio:
                self.inicio[k] = zona_de(info), info["progreso"]
            if fin and k in self.inicio:
                zona, antes = self.inicio.pop(k)
                avances, intentos = self.intentos.get(zona, (0.0, 0.0))
                self.intentos[zona] = avances * self.OLVIDO + (info["progreso"] > antes), intentos * self.OLVIDO + 1
        return True

    def _incertidumbre(self, zona: str) -> float:
        avances, intentos = self.intentos.get(zona, (0.0, 0.0))
        p = (avances + 0.5) / (intentos + 1)  # sin intentos, la máxima
        return p * (1 - p)

    def _on_rollout_start(self) -> None:
        visitas: dict[str, int] = {}
        for (dia, momento, planta, x, y), n in self.curiosidad.conteos.items():
            if (dia, momento) in self.momentos:
                zona = nombre_de_zona(dia, momento, planta, x >> 1, y >> 1)  # las de curiosidad son de 4x4
                visitas[zona] = max(visitas.get(zona, 0), n)
        zonas = [g.stem for g in self.carpeta.glob("*.json")]
        if not zonas:
            return
        raras = np.array([1 / math.sqrt(1 + visitas.get(z, 0)) for z in zonas])
        inciertas = np.array([self._incertidumbre(z) for z in zonas])
        de = np.array([z.split("-")[0] for z in zonas])
        pesos = np.zeros(len(zonas))
        for momento in set(de):  # a partes iguales entre los momentos a los que ya ha llegado
            m = de == momento
            pesos[m] = (1 - self.curriculo) * raras[m] / raras[m].sum() + self.curriculo * inciertas[m] / inciertas[m].sum()
        pesos /= pesos.sum()
        escribe_de_golpe(self.carpeta / "pesos", json.dumps(dict(zip(zonas, pesos))), "principal")


class Registro(BaseCallback):
    """Escribe una línea cada `cada` pasos y guarda el entrenamiento cada `guardar`."""

    def __init__(self, curiosidad: Curiosidad, carpeta: Path, cada: int = 200_000, guardar: int = 500_000) -> None:
        super().__init__()
        self.curiosidad, self.carpeta, self.cada, self.guardar = curiosidad, carpeta, cada, guardar

    def _on_training_start(self) -> None:
        self.finales: collections.deque = collections.deque(maxlen=50)  # solo partidas enteras
        self.arrancadas: collections.deque = collections.deque(maxlen=50)  # progreso de las otras
        self.momentos: collections.Counter = collections.Counter()
        self.t0, self.pasos0, self.ganada, self.misas = time.time(), self.num_timesteps, 0.0, 0
        self.sig = (self.num_timesteps // self.cada + 1) * self.cada
        self.sig_guardar = (self.num_timesteps // self.guardar + 1) * self.guardar

    def _on_step(self) -> bool:
        for fin, info in zip(self.locals["dones"], self.locals["infos"]):
            self.ganada += info["curiosidad"]
            if not info["expulsado"]:
                self.momentos[info["dia"], info["momento"]] += 1
            if fin and info.get("arrancada"):
                self.arrancadas.append(info["progreso"])
            elif fin:
                self.misas += info["misa"]
                self.finales.append([info[c] for c in ("zonas", "pantallas_visitadas", "progreso", "obsequium")])
        if self.num_timesteps >= self.sig:
            self.sig += self.cada
            self._escribe()
        return True

    def _on_rollout_start(self) -> None:
        # Aquí la red ya ha aprendido de todo lo jugado: es el punto limpio para guardar.
        if self.num_timesteps >= self.sig_guardar:
            self.sig_guardar += self.guardar
            guarda(self.model, self.curiosidad, self.carpeta)
            self.model.save(self.carpeta / f"{self.num_timesteps}.zip")

    def _escribe(self) -> None:
        ritmo = (self.num_timesteps - self.pasos0) / (time.time() - self.t0)
        media = np.mean(self.finales, axis=0) if self.finales else [math.nan] * 4
        dia, momento = max(self.momentos, default=(1, 0))
        memoria = self.model.memoria
        linea = (
            f"{self.num_timesteps:>11,} pasos  {ritmo:6,.0f}/s"
            f" | últimas 50: zonas {media[0]:.0f} salas {media[1]:.1f} progreso {media[2]:.2f} obsequium {media[3]:.0f}"
            f" | más lejos: día {dia} momento {momento} ({self.momentos[dia, momento]:,} pasos), misas {self.misas}"
            f" | curiosidad {self.ganada:.0f}, zonas {len(self.curiosidad.conteos)}"
            f" | memoria {len(memoria.partidas)}, "
            + (f"mejor {memoria.partidas[0][0]} ({memoria.punteras()} partidas)" if memoria.partidas else "mejor -")
            + (f", hallazgo {hallazgos[0][1]:.1f} y {hallazgos[-1][1]:.1f}" if (hallazgos := self.model.hallazgos.partidas) else "")
            + (f" | arrancadas: progreso {np.mean(self.arrancadas):.2f}, el mejor {max(self.arrancadas)}, avanzan desde {len(self.model.avances.partidas)} zonas" if self.arrancadas else "")
        )
        self.ganada = 0.0
        print(linea, flush=True)
        with (self.carpeta / "registro.txt").open("a") as f:
            f.write(linea + "\n")


def crea(
    partidas: int, semilla: int, dispositivo: str, tanda: int = 8192, foco: float = 0.0, entropia: float = 0.02,
    descubre: float = 0.0, arranques: tuple[Path, list[tuple[int, int]], float] | None = None,
    tramos: float = 0.0, ritmo: float = 3e-4, neuronas: int = 64, curiosidad: float = 1.0, reloj: bool = False,
) -> tuple[Curiosidad, PPOImita]:
    if tanda % partidas:
        raise SystemExit(f"--tanda ({tanda}) tiene que ser múltiplo de --partidas ({partidas})")
    creadores, campos = [functools.partial(crea_partida, reloj)] * partidas, CAMPOS
    if arranques:
        guardadas, momentos, parte = arranques
        avanzadas = round(parte * partidas)
        creadores = [functools.partial(crea_con_arranques, guardadas, momentos, k, k < avanzadas, reloj) for k in range(partidas)]
        campos = (*CAMPOS, "arrancada")
    env = Curiosidad(PartidasParalelas(creadores, campos), curiosidad)
    # La tanda total no depende de cuántas partidas haya: la red aprende igual de a menudo.
    modelo = PPOImita(
        "MultiInputPolicy", env, n_steps=tanda // partidas, batch_size=1024, n_epochs=6, learning_rate=ritmo,
        gamma=0.997, ent_coef=entropia, seed=semilla, device=dispositivo,
        policy_kwargs={"net_arch": {"pi": [neuronas] * 2, "vf": [neuronas] * 2}},
    )
    modelo.foco, modelo.descubre, modelo.tramos = foco, descubre, tramos
    return env, modelo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--nombre", required=True)
    p.add_argument("--partidas", type=int, default=8, help="partidas a la vez, una por proceso")
    p.add_argument("--pasos", type=int, default=10_000_000, help="pasos en total, contando los ya hechos")
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--dispositivo", default="cpu", help="cpu o cuda")
    p.add_argument("--hilos", type=int, default=1, help="hilos de torch en la CPU")
    p.add_argument("--tanda", type=int, default=8192, help="pasos entre aprendizajes, sumando todas las partidas")
    p.add_argument("--foco", type=float, default=0.0, help="de 0 a 1: qué parte de lo que imita sale solo de las partidas que más lejos llegan")
    p.add_argument("--entropia", type=float, default=0.02, help="cuánto se empuja a la red a probar acciones distintas")
    p.add_argument("--ritmo", type=float, default=3e-4, help="cuánto cambia la red en cada aprendizaje (learning rate)")
    p.add_argument("--neuronas", type=int, default=64, help="por capa. Para cambiarlas en una red ya entrenada, copia_red.py")
    p.add_argument("--reloj", action="store_true", help="la red ve cuánto lleva el momento del día. Para dárselo a una ya entrenada, anade_reloj.py")
    p.add_argument("--curiosidad", type=float, default=1.0, help="cuánto pesa el premio por pisar zonas poco vistas. 0 lo quita")
    p.add_argument("--descubre", type=float, default=0.0, help="de 0 a 1: qué parte de lo que imita sale de las partidas que más zonas nuevas pisan tras su último avance")
    p.add_argument("--arranque", type=int, nargs="+", metavar="DIA MOMENTO", help="parte de las partidas empieza ahí, en zonas a las que ya llegaron otras. La sexta es 3. Admite varias parejas")
    p.add_argument("--parte-arranque", type=float, default=0.5, help="con --arranque, qué parte de las partidas")
    p.add_argument("--curriculo", type=float, default=0.0, help="de 0 a 1: con --arranque, cuánto se elige la zona por lo incierto que es avanzar desde ella")
    p.add_argument("--tramos", type=float, default=0.0, help="de 0 a 1: con --arranque, qué parte de lo que imita sale de las que avanzan, repartidas por zona de salida")
    p.add_argument("--carpeta", type=Path, default=Path("modelos"))
    p.add_argument("--seguir", action="store_true", help="continúa desde lo último guardado")
    a = p.parse_args()

    carpeta = a.carpeta / a.nombre
    ultimo = carpeta / "ultimo.pkl"
    if ultimo.exists() and not a.seguir:
        raise SystemExit(f"Ya hay un entrenamiento en {carpeta}. Usa --seguir o cambia --nombre.")
    if a.seguir and not ultimo.exists():
        raise SystemExit(f"No hay nada que continuar en {carpeta}")
    carpeta.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(a.hilos)
    arranques = None
    if a.arranque:
        (carpeta / "arranques").mkdir(exist_ok=True)
        arranques = (carpeta.resolve() / "arranques", list(zip(a.arranque[::2], a.arranque[1::2], strict=True)), a.parte_arranque)
    env, modelo = crea(a.partidas, a.semilla, a.dispositivo, a.tanda, a.foco, a.entropia, a.descubre, arranques, a.tramos, a.ritmo, a.neuronas, a.curiosidad, a.reloj)
    try:
        if a.seguir:
            recupera(modelo, env, carpeta)
            if partidas := modelo.memoria.partidas:
                pasos, n = [len(p[3]) for p in partidas], modelo.memoria.punteras()
                parte = sum(pasos[:n]) / sum(pasos)
                print(
                    f"Sigue desde {modelo.num_timesteps:,} pasos. En la memoria, {n} de {len(partidas)} partidas llegan a"
                    f" progreso {partidas[0][0]}: son el {a.foco + (1 - a.foco) * parte:.0%} de lo que imita"
                    f" ({parte:.0%} sin foco)", flush=True,
                )
        modelo.learn(
            a.pasos - modelo.num_timesteps, reset_num_timesteps=False,
            callback=[GuardaBuenas(), Registro(env, carpeta), *([ReparteArranques(env, *arranques[:2], a.curriculo)] if arranques else [])],
        )
        guarda(modelo, env, carpeta)
        modelo.save(carpeta / "final.zip")
        print(f"Terminado: {carpeta / 'final.zip'}")
    except KeyboardInterrupt:
        # A media tanda la red y la memoria son coherentes: se pierde solo lo que no se ha aprendido.
        guarda(modelo, env, carpeta)
        print(f"\nParado en {modelo.num_timesteps:,} pasos. Para continuar, repite la orden con --seguir.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
