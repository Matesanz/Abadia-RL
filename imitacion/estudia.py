"""La alumna aprende a hacer lo que haría la guía (imitación, no refuerzo).

    uv run imitacion/estudia.py modelos/guia/1.pt modelos/guia/0.npz modelos/guia/1.npz --desde modelos/guia/0.pt

Con `fichero.npz:0.5` se usa solo la mitad de sus partidas.
"""

import argparse
import time
from pathlib import Path

import alumna
import numpy as np
import torch
import torch.nn.functional as F
from maestro import AVANZA, NADA
from mapa import ATASCOS

LOTE = 4096
APARTADAS = 60_000  # jugadas de partidas que no estudia, para medir cuánto acierta


def lee(fichero: str, dispositivo: str) -> tuple:
    ruta, _, parte = fichero.partition(":")
    d = np.load(ruta)
    n, e = d["n"], d["e"]
    si = (n * 2654435761 % 1000) < 1000 * float(parte or 1)
    x, y, h = [np.rint(e[:, k].astype(float) * 255).astype(int) for k in range(3)]
    postura = ((x * 256 + y) * 256 + h) * 4 + e[:, 3:7].argmax(1)
    atascos = [((x * 256 + y) * 256 + h) * 4 + o for x, y, h, o in ATASCOS]
    si &= ~((d["a"] == AVANZA) & np.isin(postura, atascos))  # empujar donde no se pasa no se enseña
    print(ruta, len(n), "->", int(si.sum()))
    si = np.flatnonzero(si)
    casillas, estado = (torch.as_tensor(v[si], device=dispositivo) for v in (d["c"], e[:, : alumna.SIN_RELOJ]))
    return casillas, estado, d["a"][si], d["m"][si], n[si]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("salida", type=Path, help="red .pt")
    p.add_argument("datos", nargs="+", help="lo que ha apuntado recoge.py")
    p.add_argument("--desde", help="red .pt de la que seguir; si no, de cero")
    p.add_argument("--minutos", type=float, default=7)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dispositivo", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    dis = args.dispositivo
    torch.manual_seed(0)

    partes = list(zip(*(lee(f, dis) for f in args.datos)))
    casillas, estado = torch.cat(partes[0]), torch.cat(partes[1])
    jugada, momento, partida = (np.concatenate(v) for v in partes[2:])
    del partes
    apartada = partida % 20 == 7
    estudio, examen = np.flatnonzero(~apartada), np.flatnonzero(apartada)[:APARTADAS]
    # cada momento pesa parecido, aunque en unos se pase mucho rato esperando quieto
    cuantas = np.bincount(momento.astype(int), minlength=64)
    peso = (np.where(jugada == NADA, 0.35, 1.0) / np.sqrt(cuantas[momento]))[estudio]
    acumulado = torch.as_tensor(np.cumsum(peso) / peso.sum(), device=dis)
    estudio = torch.as_tensor(estudio, device=dis)
    objetivo = torch.as_tensor(jugada.astype(np.int64), device=dis)

    red = alumna.carga(args.desde, dis) if args.desde else alumna.crea().to(dis)
    if red.observation_space["estado"].shape[0] != alumna.SIN_RELOJ:
        p.error("la red de --desde ve el reloj, y aquí se enseña sin él")
    red.train()
    opt = torch.optim.AdamW(red.parameters(), args.lr, weight_decay=1e-4)

    def logits(i: torch.Tensor) -> torch.Tensor:
        return red.get_distribution({"casillas": casillas[i], "estado": estado[i].float()}).distribution.logits

    t0 = time.time()
    pasos = 0
    while (hecho := (time.time() - t0) / 60 / args.minutos) < 1:
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1, pasos / 300) * (0.5 + 0.5 * np.cos(np.pi * hecho)) + 1e-6
        azar = torch.rand(LOTE, device=dis, dtype=torch.float64)
        i = estudio[torch.searchsorted(acumulado, azar).clamp(max=len(estudio) - 1)]
        with torch.amp.autocast(torch.device(dis).type, dtype=torch.bfloat16):
            error = F.cross_entropy(logits(i).float(), objetivo[i], label_smoothing=0.01)
        opt.zero_grad()
        error.backward()
        torch.nn.utils.clip_grad_norm_(red.parameters(), 1.0)
        opt.step()
        pasos += 1

    red.eval()
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in red.state_dict().items()}, args.salida)
    print(f"{args.salida}: {len(jugada)} jugadas, {pasos} pasos", end="")
    if len(examen):
        with torch.no_grad():
            trozos = torch.as_tensor(examen, device=dis).split(8192)
            bien = torch.cat([logits(i).argmax(1) == objetivo[i] for i in trozos]).float().mean()
        print(f", acierta el {bien:.1%} de las apartadas", end="")
    print()
