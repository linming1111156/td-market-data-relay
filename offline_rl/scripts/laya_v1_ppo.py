#!/usr/bin/env python3
"""Frozen-backbone Actor-Critic and PPO primitives for the Laya V1 notebook.

This module defines model/loss components only. It does not load data, run a
simulator, train, or write/replace checkpoints.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Categorical

import laya_v1_train_action_decision as supervised


ACTION_COUNT = len(supervised.ACTION_NAMES)
OPEN_ACTIONS = (supervised.ACTION_INDEX["LONG"], supervised.ACTION_INDEX["SHORT"])


class LayaPPOActorCritic(nn.Module):
    """Reuse a supervised Laya trunk; train new actor heads and an action Q critic."""

    def __init__(self, source: supervised.ActionDecisionNet, *, freeze_backbone: bool = True):
        super().__init__()
        self.market_projection = copy.deepcopy(source.market_projection)
        self.frequency_embedding = copy.deepcopy(source.frequency_embedding)
        self.encoder = copy.deepcopy(source.encoder)
        self.state_projection = copy.deepcopy(source.state_projection)
        self.action_head = copy.deepcopy(source.decision_head)
        # Keep the supervised action values as an explicit warm start. PPO
        # updates this Q baseline from sampled policy returns; it is not an
        # independent source of PPO labels.
        self.supervised_q_head = copy.deepcopy(source.value_head)
        self.position_head = nn.Sequential(
            nn.Linear(2 * source.state_projection[0].out_features, 64), nn.GELU(),
            nn.Linear(64, 2),
        )
        self.action_embedding = nn.Embedding(ACTION_COUNT, 16)
        self.q_residual = nn.Sequential(
            nn.Linear(2 * source.state_projection[0].out_features + 17, 64),
            nn.GELU(), nn.Linear(64, 1),
        )
        # Start the new size-conditioned term at zero so the original value
        # estimates are preserved exactly at initialization.
        nn.init.zeros_(self.q_residual[-1].weight)
        nn.init.zeros_(self.q_residual[-1].bias)
        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            for module in (self.market_projection, self.frequency_embedding,
                           self.encoder, self.state_projection):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
        self.train(True)

    def train(self, mode: bool = True):
        super().train(mode)
        # PPO likelihood ratios require identical deterministic distributions
        # when old and new log probabilities are evaluated. Dropout noise in
        # the supervised heads/backbone would corrupt that ratio.
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.eval()
        if self.freeze_backbone:
            for module in (self.market_projection, self.frequency_embedding,
                           self.encoder, self.state_projection):
                module.eval()
        return self

    def encode(self, x: torch.Tensor, masks: torch.Tensor,
               portfolio: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        frequency = self.frequency_embedding(
            torch.arange(len(supervised.FREQUENCIES), device=x.device).view(1, 4, 1)
        )
        tokens = (self.market_projection(x) + frequency).reshape(
            batch, 4 * supervised.MAX_TOKENS, -1
        )
        valid = masks.reshape(batch, 4 * supervised.MAX_TOKENS)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        state = self.state_projection(portfolio)
        return torch.cat((pooled, state), dim=1)

    def forward(self, x: torch.Tensor, masks: torch.Tensor,
                portfolio: torch.Tensor):
        hidden = self.encode(x, masks, portfolio)
        action_logits = self.action_head(hidden)
        # Logit-normal parameters give a continuous [0,1] opening-size policy.
        position_params = self.position_head(hidden)
        position_mean = position_params[:, 0]
        position_log_std = position_params[:, 1].clamp(-5.0, 2.0)
        supervised_q = self.supervised_q_head(hidden)
        flat = portfolio[:, 0] == 0
        hold_index = supervised.ACTION_INDEX["HOLD"]
        supervised_q = torch.cat((supervised_q[:, :hold_index],
                                  torch.where(flat, torch.zeros_like(supervised_q[:, hold_index]),
                                              supervised_q[:, hold_index]).unsqueeze(1),
                                  supervised_q[:, hold_index + 1:]), dim=1)
        return hidden, action_logits, position_mean, position_log_std, supervised_q

    @staticmethod
    def _masked_categorical(logits: torch.Tensor, legal: torch.Tensor) -> Categorical:
        legal = legal.to(dtype=torch.bool, device=logits.device)
        if legal.shape != logits.shape or not bool(legal.any(dim=-1).all()):
            raise ValueError("legal action mask must match logits and allow an action per row")
        return Categorical(logits=logits.masked_fill(~legal, -torch.inf))

    @staticmethod
    def _size_log_prob(mean: torch.Tensor, log_std: torch.Tensor,
                       size: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(mean.dtype).eps * 4
        z = size.clamp(eps, 1.0 - eps)
        latent = torch.logit(z)
        normal = torch.distributions.Normal(mean, log_std.exp())
        # Change of variables from Normal(logit(size)) to size in (0,1).
        return normal.log_prob(latent) - torch.log(z) - torch.log1p(-z)

    def sample(self, x: torch.Tensor, masks: torch.Tensor, portfolio: torch.Tensor,
               legal: torch.Tensor, *, generator: torch.Generator | None = None):
        hidden, logits, mean, log_std, supervised_q = self(x, masks, portfolio)
        distribution = self._masked_categorical(logits, legal)
        # Explicit generators keep agents independent even when collected in
        # one process. Categorical.sample() and Normal.sample() use global RNG.
        probs = distribution.probs
        action = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        open_mask = (action == OPEN_ACTIONS[0]) | (action == OPEN_ACTIONS[1])
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device,
                            generator=generator)
        latent = mean + log_std.exp() * noise
        size = torch.sigmoid(latent)
        size = torch.where(open_mask, size, torch.zeros_like(size))
        log_prob = distribution.log_prob(action)
        size_log_prob = self._size_log_prob(mean, log_std, size)
        log_prob = log_prob + torch.where(open_mask, size_log_prob, torch.zeros_like(size_log_prob))
        return {"hidden": hidden, "action": action, "size": size,
                "log_prob": log_prob,
                "joint_entropy_sample": distribution.entropy() + torch.where(
                    open_mask, -size_log_prob, torch.zeros_like(size_log_prob)),
                "position_mean": mean, "position_log_std": log_std,
                "supervised_q": supervised_q}

    def evaluate_actions(self, x: torch.Tensor, masks: torch.Tensor,
                         portfolio: torch.Tensor, legal: torch.Tensor,
                         action: torch.Tensor, size: torch.Tensor):
        hidden, logits, mean, log_std, supervised_q = self(x, masks, portfolio)
        distribution = self._masked_categorical(logits, legal)
        open_mask = (action == OPEN_ACTIONS[0]) | (action == OPEN_ACTIONS[1])
        action_log_prob = distribution.log_prob(action)
        size_log_prob = self._size_log_prob(mean, log_std, size)
        joint_log_prob = action_log_prob + torch.where(
            open_mask, size_log_prob, torch.zeros_like(size_log_prob)
        )
        return {"hidden": hidden, "log_prob": joint_log_prob,
                "joint_entropy_sample": distribution.entropy() + torch.where(
                    open_mask, -size_log_prob, torch.zeros_like(size_log_prob)),
                "position_mean": mean, "position_log_std": log_std,
                "supervised_q": supervised_q}

    def critic_q(self, hidden: torch.Tensor, action: torch.Tensor,
                 proposed_size: torch.Tensor, portfolio: torch.Tensor) -> torch.Tensor:
        base_values = self.supervised_q_head(hidden)
        flat = portfolio[:, 0] == 0
        hold_index = supervised.ACTION_INDEX["HOLD"]
        base_values = torch.cat((base_values[:, :hold_index],
                                 torch.where(flat, torch.zeros_like(base_values[:, hold_index]),
                                             base_values[:, hold_index]).unsqueeze(1),
                                 base_values[:, hold_index + 1:]), dim=1)
        base = base_values.gather(1, action.long().unsqueeze(1)).squeeze(1)
        action_features = self.action_embedding(action.long())
        features = torch.cat((hidden, action_features, proposed_size.unsqueeze(1)), dim=1)
        return base + self.q_residual(features).squeeze(1)


@dataclass(frozen=True)
class PPOLossConfig:
    clip_ratio: float = 0.2
    value_clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.01


def generalized_advantage_estimate(rewards: torch.Tensor, values: torch.Tensor,
                                   next_values: torch.Tensor,
                                   terminated: torch.Tensor,
                                   truncated: torch.Tensor,
                                   gamma: float = 1.0,
                                   gae_lambda: float = 0.95):
    """GAE that bootstraps truncations but never carries credit across episodes."""
    if not (rewards.shape == values.shape == next_values.shape ==
            terminated.shape == truncated.shape):
        raise ValueError("GAE inputs must have identical shapes")
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for index in range(rewards.numel() - 1, -1, -1):
        not_terminal = (~terminated[index].bool()).to(rewards.dtype)
        continue_episode = (~(terminated[index].bool() | truncated[index].bool())).to(rewards.dtype)
        delta = rewards[index] + gamma * next_values[index] * not_terminal - values[index]
        carry = delta + gamma * gae_lambda * continue_episode * carry
        advantages[index] = carry
    return advantages, advantages + values


def ppo_loss(new_log_prob: torch.Tensor, old_log_prob: torch.Tensor,
             advantages: torch.Tensor, new_q: torch.Tensor, old_q: torch.Tensor,
             returns: torch.Tensor, action_entropy: torch.Tensor,
             config: PPOLossConfig = PPOLossConfig()):
    """Clipped on-policy actor loss and clipped action-conditioned critic loss."""
    ratio = torch.exp(new_log_prob - old_log_prob)
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio) * advantages
    actor_loss = -torch.minimum(unclipped, clipped).mean()
    clipped_q = old_q + (new_q - old_q).clamp(-config.value_clip, config.value_clip)
    critic_error = (new_q - returns).square()
    clipped_error = (clipped_q - returns).square()
    critic_loss = 0.5 * torch.maximum(critic_error, clipped_error).mean()
    entropy = action_entropy.mean()
    total = actor_loss + config.value_weight * critic_loss - config.entropy_weight * entropy
    log_ratio = new_log_prob - old_log_prob
    approximate_kl = (((torch.exp(log_ratio) - 1.0) - log_ratio).mean()).detach()
    clip_fraction = ((ratio - 1.0).abs() > config.clip_ratio).float().mean().detach()
    return {"loss": total, "actor_loss": actor_loss, "critic_loss": critic_loss,
            "entropy": entropy, "approximate_kl": approximate_kl,
            "clip_fraction": clip_fraction}


def load_supervised_init(checkpoint_path, *, map_location="cpu"):
    """Create a PPO model from a supervised checkpoint without modifying it."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    state_dict = checkpoint.get("state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("supervised checkpoint must contain a state_dict")
    source = supervised.ActionDecisionNet()
    source.load_state_dict(state_dict, strict=True)
    model = LayaPPOActorCritic(source, freeze_backbone=True)
    return model, {"source_checkpoint_epoch": checkpoint.get("epoch"),
                   "source_parameter_count": checkpoint.get("parameter_count"),
                   "backbone_frozen": model.freeze_backbone}
