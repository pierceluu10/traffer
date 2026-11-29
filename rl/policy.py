"""Shared actor-critic: one small network controls every intersection, one row per intersection."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from sim.city import Observation
from sim.episode import Controller

PHASE_COUNT = 2
KEEP, SWITCH = 0, 1
ACTION_COUNT = 2
QUEUE_SCALE = 10.0  # cars
PHASE_TIME_SCALE = 60.0  # s
WAIT_SCALE = 120.0  # s
WAIT_CLIP = 2.0  # waits beyond 4 minutes all read as "starving"
FEATURE_COUNT = 20
HIDDEN_SIZE = 64
DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "policy.pt"


def features(observation: Observation) -> np.ndarray:
    """(I, 20): queues in, cars approaching, longest waits, queues out (4 each), phase one-hot, yellow flag, time in phase."""
    return np.concatenate(
        [
            observation.in_queue / QUEUE_SCALE,
            observation.in_approaching / QUEUE_SCALE,
            np.minimum(observation.longest_wait / WAIT_SCALE, WAIT_CLIP),
            observation.out_queue / QUEUE_SCALE,
            np.eye(PHASE_COUNT)[observation.phase],
            observation.yellow[:, None].astype(float),
            np.minimum(observation.time_in_phase / PHASE_TIME_SCALE, 1.0)[:, None],
        ],
        axis=1,
    ).astype(np.float32)


def _mlp(outputs: int, output_gain: float) -> nn.Sequential:
    layers = nn.Sequential(
        nn.Linear(FEATURE_COUNT, HIDDEN_SIZE),
        nn.Tanh(),
        nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        nn.Tanh(),
        nn.Linear(HIDDEN_SIZE, outputs),
    )
    # Orthogonal init as in the PPO reference implementations; a small actor gain starts near-uniform.
    for index, layer in enumerate(module for module in layers if isinstance(module, nn.Linear)):
        nn.init.orthogonal_(layer.weight, output_gain if index == 2 else np.sqrt(2))
        nn.init.zeros_(layer.bias)
    return layers


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = _mlp(ACTION_COUNT, output_gain=0.01)
        self.critic = _mlp(1, output_gain=1.0)

    def forward(self, observations: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        return Categorical(logits=self.actor(observations)), self.critic(observations).squeeze(-1)


def phases_from_actions(actions: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """The policy chooses keep or switch; holding is the easy default for a freshly initialised network."""
    return np.where(actions == SWITCH, 1 - phase, phase)


def policy_controller(model: ActorCritic) -> Controller:
    """Greedy controller for evaluation and the live demo."""

    def control(observation: Observation, time: float) -> np.ndarray:
        with torch.no_grad():
            distribution, _ = model(torch.from_numpy(features(observation)))
        return phases_from_actions(distribution.probs.argmax(dim=-1).numpy(), observation.phase)

    return control


def save_policy(model: ActorCritic, path: Path = DEFAULT_WEIGHTS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_policy(path: Path = DEFAULT_WEIGHTS) -> ActorCritic:
    """Raises FileNotFoundError when no policy has been trained yet."""
    model = ActorCritic()
    model.load_state_dict(torch.load(path, weights_only=True))
    model.eval()
    return model
