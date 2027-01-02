"""Por qué se pierde la misa de vísperas del primer día, partida a partida.

    uv run ejemplos/por_que_misa.py modelos/pc1-s2/final.zip

La misa cuenta si Guillermo está en su casilla exacta y mirando hacia el altar cuando ya han llegado
el abad y los monjes. Entonces el abad dice «Oremos», y no puede moverse hasta que acabe la frase.
"""

import argparse
import collections
import functools

import gymnasium as gym
import numpy as np
import torch
from entrenar_curiosidad import FRASE_MISA, MAX_PASOS, crea_partida, ve_el_reloj
from stable_baselines3 import PPO

from abadia_rl.paralelo import PartidasParalelas

SITIO, MIRANDO = (0x84, 0x4B), 1
VISPERAS = 5
LLEGAIS_TARDE, OCUPAD_VUESTRO_SITIO = 6, 45
# Dónde está Guillermo para el juego.
FUERA, EN_LA_IGLESIA, MAL_GIRADO, COLOCADO = range(4)
CAMPOS = ("dia", "momento", "expulsado", "donde", "oremos", "tarde", "ocupad")

CAUSAS = (
    "completa la misa",
    "oye «Oremos», pero se mueve antes de que acabe",
    "se coloca bien, pero se va antes de «Oremos»",
    "sigue bien colocado cuando se acaba la partida",
    "pisa su casilla, pero sin mirar al altar",
    "entra en la iglesia, pero no pisa su casilla",
    "no entra en la iglesia",
    "no llega a vísperas",
)


class MiraMisa(gym.Wrapper):
    """Añade a `info`, como números, lo que decide si la misa cuenta."""

    def step(self, accion):
        obs, r, terminada, cortada, info = self.env.step(accion)
        dx, dy = info["x"] ^ SITIO[0], info["y"] ^ SITIO[1]
        if info["altura"] >= 0x0B or (dx | dy) >= 0x10:  # la misma cuenta que hace el juego
            info["donde"] = FUERA
        elif dx | dy:
            info["donde"] = EN_LA_IGLESIA
        else:
            info["donde"] = COLOCADO if info["orientacion"] == MIRANDO else MAL_GIRADO
        info["oremos"] = FRASE_MISA in info["frases"]
        info["tarde"] = LLEGAIS_TARDE in info["frases"]
        info["ocupad"] = OCUPAD_VUESTRO_SITIO in info["frases"]
        return obs, r, terminada, cortada, info


class Partida:
    def __init__(self) -> None:
        self.pasos = self.entra = self.aguante = self.racha = self.espera = self.tarde = self.ocupad = 0
        self.lejos, self.donde, self.oremos = FUERA, FUERA, None
        self.visperas = self.completa = False

    def apunta(self, i: dict) -> None:
        if i["dia"] > 1 or i["momento"] > VISPERAS:
            # Al expulsarlo el juego también avanza el momento: eso no es completar la misa.
            self.completa |= self.visperas and not i["expulsado"]
            return
        if i["momento"] < VISPERAS or i["expulsado"]:
            return
        self.visperas = True
        self.pasos += 1
        self.donde = i["donde"]
        self.lejos = max(self.lejos, self.donde)
        if self.donde != FUERA and not self.entra:
            self.entra = self.pasos
        self.racha = self.racha + 1 if self.donde == COLOCADO else 0
        self.aguante = max(self.aguante, self.racha)
        self.tarde += i["tarde"]
        self.ocupad += i["ocupad"]
        if i["oremos"]:
            self.oremos, self.espera = self.pasos, self.racha

    def causa(self) -> int:
        if self.completa:
            return 0
        if self.oremos:
            return 1
        if self.lejos == COLOCADO:
            return 3 if self.donde == COLOCADO else 2
        return {MAL_GIRADO: 4, EN_LA_IGLESIA: 5}.get(self.lejos, 6 if self.visperas else 7)


def crea(reloj: bool) -> gym.Env:
    return MiraMisa(crea_partida(reloj))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("modelo")
    p.add_argument("--partidas", type=int, default=60)
    p.add_argument("--semilla", type=int, default=50_000)
    a = p.parse_args()
    torch.manual_seed(1)
    torch.set_num_threads(1)
    red = PPO.load(a.modelo, device="cpu")
    env = PartidasParalelas([functools.partial(crea, ve_el_reloj(red))] * a.partidas, CAMPOS)
    env.seed(a.semilla)
    obs = env.reset()
    partidas, vivas = [Partida() for _ in range(a.partidas)], set(range(a.partidas))
    for _ in range(MAX_PASOS):
        obs, _, fines, infos = env.step(red.predict(obs)[0])
        for k in list(vivas):
            partidas[k].apunta(infos[k])
            if fines[k]:
                vivas.discard(k)
        if not vivas:
            break
    env.close()

    grupos = collections.defaultdict(list)
    for x in partidas:
        grupos[x.causa()].append(x)
    for causa, texto in enumerate(CAUSAS):
        if causa in grupos:
            print(f"{len(grupos[causa]):>3}  {texto}")

    def mediana(valores) -> str:
        valores = list(valores)
        return f"{np.median(valores):.0f} (de {min(valores)} a {max(valores)})" if valores else "-"

    print("\nMediana, en pasos (cada paso son 2 frames):")
    print("  desde que empiezan vísperas hasta entrar en la iglesia:", mediana(x.entra for x in partidas if x.entra))
    print("  lo más que aguanta bien colocado:", mediana(x.aguante for x in partidas if x.aguante))
    print("  desde que empiezan vísperas hasta «Oremos»:", mediana(x.oremos for x in partidas if x.oremos))
    print("  lo que llevaba colocado al oír «Oremos»:", mediana(x.espera for x in partidas if x.oremos))
    print(
        f"Avisos del abad, en total: «Llegáis tarde» {sum(x.tarde for x in partidas)},"
        f" «Ocupad vuestro sitio» {sum(x.ocupad for x in partidas)}"
    )


if __name__ == "__main__":
    main()
