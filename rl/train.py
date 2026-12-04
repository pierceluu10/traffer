"""Train the shared signal policy: imitate the actuated controller, then fine-tune with PPO.

    python -m rl.train --imitation-episodes 20 --episodes 200

PPO from a random start collapsed to switching at every chance: one switch's cost shows up only
minutes later, through other intersections. Starting from a state-dependent policy the critic
already understands gives PPO something to improve on.

Model selection is closed-loop: the checkpoint kept is the one with the lowest average wait
when actually driving held-out validation seeds, not the one with the lowest training loss.
"""
import argparse
import time

import numpy as np
import torch

from rl.policy import DEFAULT_WEIGHTS, ActorCritic, features, phases_from_actions, policy_controller, save_policy
from rl.ppo import PPOConfig, Rollout, compute_gae, update
from sim.city import NO_LINK, City, CityConfig
from sim.controllers import actuated
from sim.episode import Controller, run_episode

TRAIN_SEED_LIMIT = 10_000  # training draws seeds below this; validation and evaluation sit above it
VALIDATION_SEEDS = (20_000, 20_001, 20_002)
IMITATION_EPOCHS = 30
IMITATION_LEARNING_RATE = 1e-3
IMITATION_BATCH_SIZE = 1024
REWARD_SCALE = 3000.0  # delay vehicle-seconds per neighbourhood per decision, brought well below unit size


def neighbourhood(city: City) -> np.ndarray:
    """(I, I) 0/1 matrix: each intersection, plus the intersections it shares a road with."""
    adjacency = np.eye(city.intersection_count)
    downstream = city.link_end_node[city.out_link]
    for node, neighbour in zip(*np.nonzero(downstream != NO_LINK)):
        adjacency[node, downstream[node, neighbour]] = adjacency[downstream[node, neighbour], node] = 1
    return adjacency


def collect_rollout(
    model: ActorCritic, seed: int, config: CityConfig, teacher: Controller | None = None
) -> tuple[Rollout, dict]:
    """Drive one episode with the model's sampled actions, or with the teacher's when one is given."""
    city = City(config, seed)
    reward_mix = neighbourhood(city)
    observations, actions, log_probs, values, rewards, decisions = [], [], [], [], [], []
    while not city.done:
        observation = city.observe()
        state = torch.from_numpy(features(observation))
        with torch.no_grad():
            distribution, value = model(state)
        if teacher is None:
            action = distribution.sample()
        else:
            action = torch.from_numpy((teacher(observation, city.time) != observation.phase).astype(np.int64))
        city.set_phases(phases_from_actions(action.numpy(), observation.phase))

        # Reward is minus the delay on incoming roads plus, at the city edge, cars kept out, summed over the
        # intersection and its neighbours. Delay rather than a halted count, because a halted count drops the
        # instant a queue starts moving but rises only once braking cars stop, which rewards switching.
        # Neighbours count because a full road spills its queue upstream, out of the culprit's own reward.
        delay_seconds = np.zeros(city.intersection_count)
        for _ in range(config.steps_per_decision):
            city.step()
            delay_seconds += (city.incoming_delay() + city.waiting_outside().sum(axis=1)) * config.dt

        decisions.append(torch.from_numpy(~observation.yellow & (observation.time_in_phase >= config.min_green)))
        observations.append(state)
        actions.append(action)
        log_probs.append(distribution.log_prob(action))
        values.append(value)
        rewards.append(torch.from_numpy(-(reward_mix @ delay_seconds) / REWARD_SCALE).float())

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


def imitate(model: ActorCritic, rollouts: list[Rollout], ppo_config: PPOConfig, generator: torch.Generator) -> float:
    """Behaviour cloning: the actor copies the teacher's decisions, the critic fits the teacher's returns.
    Returns the actor's agreement with the teacher on decided samples."""
    observations = torch.cat([rollout.observations for rollout in rollouts]).reshape(-1, rollouts[0].observations.shape[-1])
    actions = torch.cat([rollout.actions for rollout in rollouts]).reshape(-1)
    decisions = torch.cat([rollout.decisions for rollout in rollouts]).reshape(-1)
    returns = torch.cat(
        [
            compute_gae(rollout.rewards, torch.zeros_like(rollout.rewards), torch.zeros_like(rollout.last_value), ppo_config.gamma, 1.0)[1]
            for rollout in rollouts
        ]
    ).reshape(-1)

    optimizer = torch.optim.Adam(model.parameters(), lr=IMITATION_LEARNING_RATE)
    for _ in range(IMITATION_EPOCHS):
        order = torch.randperm(len(actions), generator=generator)
        for start in range(0, len(actions), IMITATION_BATCH_SIZE):
            batch = order[start : start + IMITATION_BATCH_SIZE]
            distribution, values = model(observations[batch])
            decided = decisions[batch]
            actor_loss = -distribution.log_prob(actions[batch])[decided].mean()
            critic_loss = 0.5 * (returns[batch] - values).pow(2).mean()
            optimizer.zero_grad()
            (actor_loss + critic_loss).backward()
            optimizer.step()

    with torch.no_grad():
        predicted = model(observations[decisions])[0].probs.argmax(dim=-1)
    return (predicted == actions[decisions]).float().mean().item()


def validate(model: ActorCritic, config: CityConfig) -> float:
    controller = policy_controller(model)
    return float(np.mean([run_episode(controller, seed, config)["average_wait"] for seed in VALIDATION_SEEDS]))


def train(
    imitation_episodes: int, episodes: int, validate_every: int, seed: int, city_config: CityConfig, ppo_config: PPOConfig
) -> float:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ActorCritic()

    teacher_rollouts = [
        collect_rollout(model, int(rng.integers(TRAIN_SEED_LIMIT)), city_config, teacher=actuated)[0]
        for _ in range(imitation_episodes)
    ]
    agreement = imitate(model, teacher_rollouts, ppo_config, generator) if teacher_rollouts else float("nan")
    best_wait = validate(model, city_config)
    save_policy(model)
    print(f"after imitation ({agreement:.1%} agreement with teacher): validation average wait {best_wait:.1f}s")

    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_config.learning_rate, eps=1e-5)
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
    parser.add_argument("--imitation-episodes", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--validate-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.imitation_episodes, args.episodes, args.validate_every, args.seed, CityConfig(), PPOConfig())


if __name__ == "__main__":
    main()
