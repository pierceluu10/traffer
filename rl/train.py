"""Train the shared signal policy with PPO.

    python -m rl.train --episodes 200

Model selection is closed-loop: the checkpoint kept is the one with the lowest average wait
when actually driving held-out validation seeds, not the one with the lowest training loss.
"""
import argparse
import time

import numpy as np
import torch

from rl.policy import DEFAULT_WEIGHTS, ActorCritic, features, phases_from_actions, policy_controller, save_policy
from rl.ppo import PPOConfig, Rollout, update
from sim.city import City, CityConfig
from sim.episode import run_episode

TRAIN_SEED_LIMIT = 10_000  # training draws seeds below this; validation and evaluation sit above it
VALIDATION_SEEDS = (20_000, 20_001, 20_002)
REWARD_SCALE = 1000.0  # delay vehicle-seconds per intersection per decision, brought well below unit size


def collect_rollout(model: ActorCritic, seed: int, config: CityConfig) -> tuple[Rollout, dict]:
    city = City(config, seed)
    observations, actions, log_probs, values, rewards, decisions = [], [], [], [], [], []
    while not city.done:
        observation = city.observe()
        state = torch.from_numpy(features(observation))
        with torch.no_grad():
            distribution, value = model(state)
            action = distribution.sample()
        city.set_phases(phases_from_actions(action.numpy(), observation.phase))

        # Reward is minus the delay each intersection is responsible for: lost seconds on its incoming roads plus,
        # at the city edge, cars it is keeping out. Delay rather than a halted count, because a halted count
        # drops the instant a queue starts moving but rises only once braking cars stop, which rewards switching.
        delay_seconds = np.zeros(city.intersection_count)
        for _ in range(config.steps_per_decision):
            city.step()
            delay_seconds += (city.incoming_delay() + city.waiting_outside().sum(axis=1)) * config.dt

        decisions.append(torch.from_numpy(~observation.yellow & (observation.time_in_phase >= config.min_green)))
        observations.append(state)
        actions.append(action)
        log_probs.append(distribution.log_prob(action))
        values.append(value)
        rewards.append(torch.from_numpy(-delay_seconds / REWARD_SCALE).float())

    with torch.no_grad():
        _, last_value = model(torch.from_numpy(features(city.observe())))
    rollout = Rollout(
        observations=torch.stack(observations),
        actions=torch.stack(actions),
        log_probs=torch.stack(log_probs),
        values=torch.stack(values),
        rewards=torch.stack(rewards),
        decisions=torch.stack(decisions),
        last_value=last_value,
    )
    return rollout, city.metrics()


def validate(model: ActorCritic, config: CityConfig) -> float:
    controller = policy_controller(model)
    return float(np.mean([run_episode(controller, seed, config)["average_wait"] for seed in VALIDATION_SEEDS]))


def train(episodes: int, validate_every: int, seed: int, city_config: CityConfig, ppo_config: PPOConfig) -> float:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ActorCritic()
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_config.learning_rate, eps=1e-5)

    best_wait = validate(model, city_config)
    save_policy(model)
    print(f"untrained policy: validation average wait {best_wait:.1f}s")
    for episode in range(1, episodes + 1):
        started = time.perf_counter()
        # Linear learning-rate decay, as in the PPO paper's Atari setup.
        optimizer.param_groups[0]["lr"] = ppo_config.learning_rate * (1 - (episode - 1) / episodes)
        rollout, metrics = collect_rollout(model, int(rng.integers(TRAIN_SEED_LIMIT)), city_config)
        stats = update(model, optimizer, rollout, ppo_config, generator)
        print(
            f"episode {episode:4d}  train wait {metrics['average_wait']:6.1f}s  "
            f"entropy {stats['entropy']:.3f}  clip {stats['clip_fraction']:.2f}  "
            f"value loss {stats['value_loss']:.3f}  {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        if episode % validate_every == 0:
            wait = validate(model, city_config)
            improved = wait < best_wait
            if improved:
                best_wait = wait
                save_policy(model)
            print(f"  validation average wait {wait:.1f}s{'  (saved)' if improved else ''}", flush=True)
    print(f"best validation average wait {best_wait:.1f}s -> {DEFAULT_WEIGHTS}")
    return best_wait


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.episodes, args.validate_every, args.seed, CityConfig(), PPOConfig())


if __name__ == "__main__":
    main()
