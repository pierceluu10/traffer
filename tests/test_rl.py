import numpy as np
import pytest
import torch

from rl.evaluate import benchmark, markdown_table
from rl.policy import FEATURE_COUNT, ActorCritic, features, load_policy, policy_controller, save_policy
from rl.ppo import PPOConfig, Rollout, compute_gae, ppo_loss, update
from rl.train import collect_rollout, imitate, neighbourhood
from sim.city import City, CityConfig
from sim.controllers import actuated, fixed_time

TINY = CityConfig(duration=60.0)


def test_gae_matches_hand_computation():
    rewards = torch.tensor([[1.0], [1.0], [1.0]])
    values = torch.zeros(3, 1)
    advantages, returns = compute_gae(rewards, values, torch.zeros(1), gamma=0.5, gae_lambda=1.0)
    # t=2: 1; t=1: 1 + 0.5 * 1; t=0: 1 + 0.5 * 1.5
    assert advantages.squeeze().tolist() == pytest.approx([1.75, 1.5, 1.0])
    assert torch.equal(returns, advantages + values)


def test_gae_with_zero_lambda_is_one_step_td():
    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    values = torch.tensor([[0.5, 0.1], [0.2, 0.3]])
    last_value = torch.tensor([1.0, -1.0])
    advantages, _ = compute_gae(rewards, values, last_value, gamma=0.9, gae_lambda=0.0)
    next_values = torch.stack([values[1], last_value])
    assert torch.allclose(advantages, rewards + 0.9 * next_values - values)


def test_gae_bootstraps_from_last_value_at_time_limit():
    rewards = torch.zeros(1, 1)
    advantages, _ = compute_gae(rewards, torch.zeros(1, 1), torch.tensor([10.0]), gamma=0.9, gae_lambda=0.9)
    assert advantages.item() == pytest.approx(9.0)


def test_clipping_blocks_policy_gradient_beyond_trust_region():
    torch.manual_seed(0)
    model = ActorCritic()
    observations = torch.randn(32, FEATURE_COUNT)
    actions = torch.randint(0, 2, (32,))
    with torch.no_grad():
        distribution, _ = model(observations)
        current = distribution.log_prob(actions)
    config = PPOConfig(entropy_coef=0.0, value_coef=0.0)
    # Ratio e^1 is far above 1 + clip with positive advantages, so the clipped objective is flat.
    everything = torch.ones(32, dtype=torch.bool)
    loss, stats = ppo_loss(model, observations, actions, current - 1.0, torch.ones(32), torch.zeros(32), everything, config)
    loss.backward()
    assert stats["clip_fraction"] == 1.0
    assert all(parameter.grad.abs().max() == 0 for parameter in model.actor.parameters())


def test_masked_samples_do_not_move_the_policy():
    torch.manual_seed(0)
    model = ActorCritic()
    observations = torch.randn(16, FEATURE_COUNT)
    actions = torch.zeros(16, dtype=torch.long)
    with torch.no_grad():
        old = model(observations)[0].log_prob(actions)
    decisions = torch.arange(16) % 2 == 0
    config = PPOConfig(entropy_coef=0.0, value_coef=0.0)
    advantages = torch.ones(16)
    loss_one, _ = ppo_loss(model, observations, actions, old, advantages, torch.zeros(16), decisions, config)
    advantages[~decisions] = -100.0  # huge advantages on masked samples must change nothing
    loss_masked, _ = ppo_loss(model, observations, actions, old, advantages, torch.zeros(16), decisions, config)
    assert loss_one.item() == pytest.approx(loss_masked.item())


def test_unclipped_loss_pushes_toward_advantaged_actions():
    torch.manual_seed(0)
    model = ActorCritic()
    observations = torch.randn(64, FEATURE_COUNT)
    actions = torch.zeros(64, dtype=torch.long)
    with torch.no_grad():
        before = model(observations)[0].probs[:, 0].mean().item()
        old = model(observations)[0].log_prob(actions)
    optimizer = torch.optim.SGD(model.actor.parameters(), lr=0.5)
    everything = torch.ones(64, dtype=torch.bool)
    loss, _ = ppo_loss(
        model, observations, actions, old, torch.ones(64), torch.zeros(64), everything, PPOConfig(entropy_coef=0.0, value_coef=0.0)
    )
    loss.backward()
    optimizer.step()
    with torch.no_grad():
        after = model(observations)[0].probs[:, 0].mean().item()
    assert after > before


def test_ppo_learns_a_contextual_bandit():
    """End-to-end check that rollouts, GAE and updates fit together: reward 1 for picking the sign of feature 0."""
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = ActorCritic()
    config = PPOConfig(gamma=0.0, gae_lambda=0.0, minibatch_size=256)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    steps, agents = 64, 16

    def accuracy() -> float:
        observations = torch.randn(1024, FEATURE_COUNT)
        with torch.no_grad():
            chosen = model(observations)[0].probs.argmax(-1)
        return (chosen == (observations[:, 0] > 0).long()).float().mean().item()

    start = accuracy()
    for _ in range(40):
        observations = torch.randn(steps, agents, FEATURE_COUNT)
        with torch.no_grad():
            distribution, values = model(observations)
            actions = distribution.sample()
        rewards = (actions == (observations[..., 0] > 0).long()).float()
        decided = torch.ones(steps, agents, dtype=torch.bool)
        rollout = Rollout(observations, actions, distribution.log_prob(actions), values, rewards, decided, torch.zeros(agents))
        update(model, optimizer, rollout, config, generator)
    final = accuracy()
    print(f"bandit accuracy {start:.2f} -> {final:.2f}")
    assert final > 0.9


def test_features_are_scaled_and_shaped():
    city = City(TINY, seed=0)
    for _ in range(60):
        city.step()
    values = features(city.observe())
    assert values.shape == (city.intersection_count, FEATURE_COUNT)
    assert values.dtype == np.float32
    assert np.isfinite(values).all()
    assert (values[:, 16:18].sum(axis=1) == 1).all(), "phase must be one-hot"


def test_collect_rollout_shapes_and_rewards():
    torch.manual_seed(0)
    rollout, metrics = collect_rollout(ActorCritic(), seed=0, config=TINY)
    decisions = round(TINY.duration / TINY.decision_interval)
    intersections = TINY.size**2
    assert rollout.observations.shape == (decisions, intersections, FEATURE_COUNT)
    for tensor in (rollout.actions, rollout.log_probs, rollout.values, rollout.rewards, rollout.decisions):
        assert tensor.shape == (decisions, intersections)
    assert 0 < rollout.decisions.float().mean() < 1, "minimum green and yellow must mask some decisions"
    assert (rollout.rewards <= 0).all(), "reward is minus halted time, never positive"
    assert metrics["time"] == pytest.approx(TINY.duration)


def test_policy_round_trips_through_disk(tmp_path):
    torch.manual_seed(0)
    model = ActorCritic()
    path = tmp_path / "policy.pt"
    save_policy(model, path)
    loaded = load_policy(path)
    observations = torch.randn(8, FEATURE_COUNT)
    assert torch.equal(model(observations)[0].logits, loaded(observations)[0].logits)


def test_missing_policy_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "absent.pt")


def test_policy_controller_returns_valid_phases():
    city = City(TINY, seed=0)
    phases = policy_controller(ActorCritic())(city.observe(), 0.0)
    assert phases.shape == (city.intersection_count,)
    assert set(phases.tolist()) <= {0, 1}


def test_benchmark_reports_each_metric_per_controller():
    results = benchmark({"fixed_time": fixed_time}, seeds=(1, 2), config=TINY)
    entry = results["controllers"]["fixed_time"]["average_wait"]
    assert len(entry["per_seed"]) == 2
    assert entry["mean"] == pytest.approx(np.mean(entry["per_seed"]))
    assert "| fixed_time |" in markdown_table(results)


def test_neighbourhood_links_each_intersection_to_adjacent_ones():
    city = City(TINY, seed=0)
    matrix = neighbourhood(city)
    assert (matrix == matrix.T).all()
    assert (np.diag(matrix) == 1).all()
    centre, corner, edge = 4, 0, 1
    assert matrix[centre].sum() == 5
    assert matrix[corner].sum() == 3
    assert matrix[edge].sum() == 4
    assert matrix[corner, 8] == 0


def test_teacher_rollout_records_the_teachers_switches():
    rollout, _ = collect_rollout(ActorCritic(), seed=0, config=TINY, teacher=actuated)
    city = City(TINY, seed=0)
    first = actuated(city.observe(), 0.0)
    assert torch.equal(rollout.actions[0], torch.from_numpy((first != city.phase).astype(np.int64)))


def test_imitation_copies_the_teacher():
    torch.manual_seed(0)
    config = CityConfig()
    model = ActorCritic()
    rollouts = [collect_rollout(model, seed, config, teacher=actuated)[0] for seed in range(5)]
    decided = torch.cat([rollout.actions[rollout.decisions] for rollout in rollouts])
    always_majority = max(decided.float().mean().item(), 1 - decided.float().mean().item())
    agreement = imitate(model, rollouts, PPOConfig(), torch.Generator().manual_seed(0))
    print(f"imitation agreement {agreement:.2%} vs always-majority {always_majority:.2%}")
    # It must learn the teacher's state-dependent rule: at most half the errors of copying the most common decision.
    assert 1 - agreement < (1 - always_majority) / 2
