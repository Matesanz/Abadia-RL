"""La red alumna: las mismas entradas y jugadas que las demás, pero distingue mejor en qué casilla exacta está cada uno."""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from abadia_rl import ObservadorVisible

SIN_RELOJ = 169  # números de `estado` sin el reloj, que iría el último
VECINOS = ((97, 96), (98, 96), (111, 110), (112, 110))  # en `estado`: x e y de Adso y del abad, y si se les ve
ENTRADA = "features_extractor.junta.0.weight"


class Ojos(BaseFeaturesExtractor):
    """`vecinos`: distingue también en qué casilla exacta están Adso y el abad (lo mismo que ya ve, sin redondear)."""

    def __init__(self, espacio: spaces.Dict, ancho: int = 1024, vecinos: bool = True) -> None:
        super().__init__(espacio, ancho)
        self.n = espacio["estado"].shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(7, 48, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.ex, self.ey, self.eh = nn.Embedding(256, 48), nn.Embedding(256, 48), nn.Embedding(64, 24)
        self.em = nn.Embedding(64, 64)  # día y momento
        self.er = nn.Embedding(128, 48)  # reloj, si lo ve
        self.vecinos = vecinos
        self.va = nn.ModuleList([nn.Embedding(83, 32) for _ in VECINOS]) if vecinos else None
        self.register_buffer("fr", 2.0 ** torch.arange(8) * 3.14159265)
        entradas = 64 * 64 + self.n + 48 * 2 + 24 + 64 + 48 + 3 * 16 + 128 * vecinos
        self.junta = nn.Sequential(nn.Linear(entradas, ancho), nn.LayerNorm(ancho), nn.ReLU())

    def forward(self, o: dict) -> torch.Tensor:
        casillas, e = o["casillas"].float(), o["estado"].float()
        suelo, quien = casillas[:, 0], casillas[:, 1]
        capas = [suelo == -1, suelo == 0, suelo == 1, suelo == 2, quien == 1, quien == 2, quien == 3]
        x, y, h = [(e[:, k] * 255).round().long().clamp(0, 255) for k in range(3)]
        momento = (e[:, 23] * 7).round().long() * 7 + e[:, 24:31].argmax(1)
        r = e[:, SIN_RELOJ] if self.n > SIN_RELOJ else torch.zeros_like(e[:, 0])
        reloj = (r * 1000 / 8).round().long().clamp(0, 127)
        ondas = [f(v[:, None] * self.fr) for v in (e[:, 0], e[:, 1], r) for f in (torch.sin, torch.cos)]
        partes = [self.conv(torch.stack(capas, 1).float()), e, self.ex(x), self.ey(y), self.eh(h.clamp(0, 63))]
        partes += [self.em(momento), self.er(reloj), *ondas]
        if self.vecinos:
            for va, (donde, visto) in zip(self.va, VECINOS):
                lejos = (e[:, donde] * 40).round().long().clamp(-40, 40) + 42
                partes.append(va(torch.where(e[:, visto] > 0.5, lejos, 0)))
        return self.junta(torch.cat(partes, 1))


def crea(reloj: bool = False, vecinos: bool = True) -> MultiInputActorCriticPolicy:
    return MultiInputActorCriticPolicy(
        ObservadorVisible(15, reloj).espacio,
        spaces.Discrete(9),
        lambda _: 3e-4,
        net_arch=dict(pi=[512], vf=[512]),
        activation_fn=nn.ReLU,
        features_extractor_class=Ojos,
        features_extractor_kwargs=dict(vecinos=vecinos),
    )


def carga(ruta: str, dispositivo: str = "cpu") -> MultiInputActorCriticPolicy:
    """Sabe por su tamaño si la red ve el reloj y si distingue a los vecinos."""
    pesos = torch.load(ruta, map_location=dispositivo, weights_only=True)
    vecinos = "features_extractor.va.0.weight" in pesos
    sobran = pesos[ENTRADA].shape[1] - 128 * vecinos - (64 * 64 + SIN_RELOJ + 48 * 2 + 24 + 64 + 48 + 3 * 16)
    red = crea(reloj=sobran == 1, vecinos=vecinos)
    red.load_state_dict(pesos)
    return red.to(dispositivo).eval()


def elige(red: MultiInputActorCriticPolicy, obs: dict, temperatura: float) -> int:
    """Qué juega la red. Con temperatura 0, siempre lo que le parece mejor."""
    obs = {**obs, "estado": obs["estado"][..., : red.observation_space["estado"].shape[0]]}
    with torch.no_grad():
        logits = red.get_distribution(red.obs_to_tensor(obs)[0]).distribution.logits
    if temperatura == 0:
        return int(logits.argmax())
    return int(torch.distributions.Categorical(logits=logits / temperatura).sample())
