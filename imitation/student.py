"""The student network: same inputs and moves as the others, but it tells better which exact cell each one is on."""

import torch
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from abadia_rl import VisibleObserver

WITHOUT_CLOCK = 169  # numbers in `state` without the clock, which would come last
NEIGHBORS = ((97, 96), (98, 96), (111, 110), (112, 110))  # in `state`: x and y of Adso and of the abbot, and whether they are seen
INPUT_LAYER = "features_extractor.join.0.weight"


class Eyes(BaseFeaturesExtractor):
    """`neighbors`: also tell which exact cell Adso and the abbot are on (the same it already sees, without rounding)."""

    def __init__(self, space: spaces.Dict, width: int = 1024, neighbors: bool = True) -> None:
        super().__init__(space, width)
        self.n = space["state"].shape[0]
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
        self.em = nn.Embedding(64, 64)  # day and hour
        self.er = nn.Embedding(128, 48)  # clock, if it sees it
        self.neighbors = neighbors
        self.va = nn.ModuleList([nn.Embedding(83, 32) for _ in NEIGHBORS]) if neighbors else None
        self.register_buffer("fr", 2.0 ** torch.arange(8) * 3.14159265)
        num_inputs = 64 * 64 + self.n + 48 * 2 + 24 + 64 + 48 + 3 * 16 + 128 * neighbors
        self.join = nn.Sequential(nn.Linear(num_inputs, width), nn.LayerNorm(width), nn.ReLU())

    def forward(self, o: dict) -> torch.Tensor:
        cells, e = o["cells"].float(), o["state"].float()
        ground, who = cells[:, 0], cells[:, 1]
        layers = [ground == -1, ground == 0, ground == 1, ground == 2, who == 1, who == 2, who == 3]
        x, y, h = [(e[:, k] * 255).round().long().clamp(0, 255) for k in range(3)]
        day_hour = (e[:, 23] * 7).round().long() * 7 + e[:, 24:31].argmax(1)
        r = e[:, WITHOUT_CLOCK] if self.n > WITHOUT_CLOCK else torch.zeros_like(e[:, 0])
        clock = (r * 1000 / 8).round().long().clamp(0, 127)
        waves = [f(v[:, None] * self.fr) for v in (e[:, 0], e[:, 1], r) for f in (torch.sin, torch.cos)]
        parts = [self.conv(torch.stack(layers, 1).float()), e, self.ex(x), self.ey(y), self.eh(h.clamp(0, 63))]
        parts += [self.em(day_hour), self.er(clock), *waves]
        if self.neighbors:
            for va, (position, seen) in zip(self.va, NEIGHBORS):
                offset = (e[:, position] * 40).round().long().clamp(-40, 40) + 42
                parts.append(va(torch.where(e[:, seen] > 0.5, offset, 0)))
        return self.join(torch.cat(parts, 1))


def make(clock: bool = False, neighbors: bool = True) -> MultiInputActorCriticPolicy:
    return MultiInputActorCriticPolicy(
        VisibleObserver(15, clock).space,
        spaces.Discrete(9),
        lambda _: 3e-4,
        net_arch=dict(pi=[512], vf=[512]),
        activation_fn=nn.ReLU,
        features_extractor_class=Eyes,
        features_extractor_kwargs=dict(neighbors=neighbors),
    )


def load(path: str, device: str = "cpu") -> MultiInputActorCriticPolicy:
    """Tell from its size whether the network sees the clock and whether it tells the neighbors' cells."""
    weights = torch.load(path, map_location=device, weights_only=True)
    neighbors = "features_extractor.va.0.weight" in weights
    extra = weights[INPUT_LAYER].shape[1] - 128 * neighbors - (64 * 64 + WITHOUT_CLOCK + 48 * 2 + 24 + 64 + 48 + 3 * 16)
    net = make(clock=extra == 1, neighbors=neighbors)
    net.load_state_dict(weights)
    return net.to(device).eval()


def choose(net: MultiInputActorCriticPolicy, obs: dict, temperature: float) -> int:
    """What the network plays. With temperature 0, always what it thinks is best."""
    obs = {**obs, "state": obs["state"][..., : net.observation_space["state"].shape[0]]}
    with torch.no_grad():
        logits = net.get_distribution(net.obs_to_tensor(obs)[0]).distribution.logits
    if temperature == 0:
        return int(logits.argmax())
    return int(torch.distributions.Categorical(logits=logits / temperature).sample())
