"""Proximal Policy Optimization (Schulman et al., 2017) with parameter sharing across agents.

Every tensor carries a (time, agent) layout; agents are intersections sharing one network.
Cross-checked against CleanRL's single-file ppo.py.
"""
from dataclasses import dataclass

import torch
from torch import nn

from rl.policy import ActorCritic


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99  # decisions are 5 s apart, so this looks roughly 500 s ahead
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch_size: int = 1024
    learning_rate: float = 1e-4  # fine-tuning a cloned policy, so smaller steps than from scratch
    entropy_coef: float = 0.001  # a large bonus would pull the cloned policy back toward coin flips
    value_coef: float = 0.5
    max_grad_norm: float = 0.5


@dataclass
class Rollout:
    observations: torch.Tensor  # (T, A, F)
    actions: torch.Tensor  # (T, A)
    log_probs: torch.Tensor  # (T, A)
    values: torch.Tensor  # (T, A)
    rewards: torch.Tensor  # (T, A)
    decisions: torch.Tensor  # (T, A) bool: the action could change the signal (not in minimum green or yellow)
    last_value: torch.Tensor  # (A,) bootstrap for the cut-off episode end


def compute_gae(
    rewards: torch.Tensor, values: torch.Tensor, last_value: torch.Tensor, gamma: float, gae_lambda: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalised advantage estimation. Episodes end on a time limit, not a terminal state,
    so the final step bootstraps from last_value instead of zero."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(last_value)
    next_value = last_value
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * gae_lambda * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + values


def ppo_loss(
    model: ActorCritic,
    observations: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    decisions: torch.Tensor,
    config: PPOConfig,
) -> tuple[torch.Tensor, dict]:
    """Policy terms use only samples where the action mattered; the critic learns from every state."""
    distribution, values = model(observations)
    log_probs = distribution.log_prob(actions)[decisions]
    ratio = torch.exp(log_probs - old_log_probs[decisions])
    clipped_ratio = torch.clamp(ratio, 1 - config.clip, 1 + config.clip)
    decided_advantages = advantages[decisions]
    policy_loss = -torch.min(ratio * decided_advantages, clipped_ratio * decided_advantages).mean()
    value_loss = 0.5 * (returns - values).pow(2).mean()
    entropy = distribution.entropy()[decisions].mean()
    loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy
    stats = {
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
        "entropy": entropy.item(),
        "clip_fraction": ((ratio - 1).abs() > config.clip).float().mean().item(),
    }
    return loss, stats


def update(
    model: ActorCritic, optimizer: torch.optim.Optimizer, rollout: Rollout, config: PPOConfig, generator: torch.Generator
) -> dict:
    advantages, returns = compute_gae(rollout.rewards, rollout.values, rollout.last_value, config.gamma, config.gae_lambda)
    feature_count = rollout.observations.shape[-1]
    observations = rollout.observations.reshape(-1, feature_count)
    actions = rollout.actions.reshape(-1)
    old_log_probs = rollout.log_probs.reshape(-1)
    advantages = advantages.reshape(-1)
    returns = returns.reshape(-1)
    decisions = rollout.decisions.reshape(-1)

    stats = {}
    for _ in range(config.epochs):
        order = torch.randperm(len(actions), generator=generator)
        for start in range(0, len(actions), config.minibatch_size):
            batch = order[start : start + config.minibatch_size]
            batch_decisions = decisions[batch]
            if batch_decisions.sum() < 2:
                continue  # too few decided samples to normalise advantages
            batch_advantages = advantages[batch]
            decided = batch_advantages[batch_decisions]
            batch_advantages = (batch_advantages - decided.mean()) / (decided.std() + 1e-8)
            loss, stats = ppo_loss(
                model,
                observations[batch],
                actions[batch],
                old_log_probs[batch],
                batch_advantages,
                returns[batch],
                batch_decisions,
                config,
            )
            optimizer.zero_grad()
            loss.backward()
            # Clip each network on its own: one joint norm lets large critic errors starve the actor's update.
            nn.utils.clip_grad_norm_(model.actor.parameters(), config.max_grad_norm)
            nn.utils.clip_grad_norm_(model.critic.parameters(), config.max_grad_norm)
            optimizer.step()
    return stats
