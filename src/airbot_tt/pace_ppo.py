# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""AIRBOT return-study PPO extension of the pinned PACE/RSL implementation.

The clipped policy/value losses and storage contract follow PACE fdb192f8,
``rsl_rl/rsl_rl/algorithms/ppo.py`` (BSD-3-Clause). The original source and
license remain in the verified source package; this module adds fixed noise,
BC mean retention, full-rollout KL stopping, and critic-only preparation.
Call ``train_pace.original_ppo()`` before importing this module so the pinned
package has been verified and selected. No upstream source is modified.
"""
import copy
import math

import torch
from rsl_rl.algorithms import PPO


def complete_episode_returns(rewards, dones, truncated, gamma, *, starts_at_reset=True):
    """Monte Carlo targets for complete, genuinely terminated episodes only.

    Inputs and both outputs have shape [time, env]. Rewards must be the raw
    environment reward, not the runner's timeout-bootstrap-adjusted reward.
    If collection starts mid-episode, pass False (or one bool per environment)
    so its first fragment is excluded. Following any done, the next step is
    assumed to be the reset episode. Trailing fragments and timeouts are absent
    from the valid mask, rather than receiving fabricated zero future value.
    """
    if (rewards.ndim != 2 or dones.shape != rewards.shape or truncated.shape != rewards.shape
            or not torch.isfinite(rewards).all() or not 0 <= gamma <= 1):
        raise ValueError('Expected finite [time, env] rewards and matching done/truncated masks')
    dones = dones.bool()
    truncated = truncated.bool()
    if (truncated & ~dones).any():
        raise ValueError('A truncated transition must also be done')
    starts = torch.as_tensor(starts_at_reset, dtype=torch.bool).expand(rewards.shape[1]).tolist()
    terminal_flags = dones.detach().cpu()
    timeout_flags = truncated.detach().cpu()
    returns = torch.zeros_like(rewards)
    valid = torch.zeros_like(dones)
    for env, known_start in enumerate(starts):
        start = 0
        for end in terminal_flags[:, env].nonzero().flatten().tolist():
            if known_start and not timeout_flags[end, env]:
                total = rewards.new_zeros(())
                for step in range(end, start - 1, -1):
                    total = rewards[step, env] + gamma * total
                    returns[step, env] = total
                valid[start:end + 1, env] = True
            known_start, start = True, end + 1
    return returns, valid


def warmup_critic(policy, critic_obs, returns, valid, *, epochs=10,
                  learning_rate=1e-4, minibatches=4, max_grad_norm=1.):
    """Fit only Critic on complete-episode targets; discard this optimizer.

    The caller collects data with its frozen behavior policy, calls this once,
    then constructs a fresh PPO optimizer and collects a new rollout.
    """
    if (critic_obs.shape[:-1] != returns.shape or valid.shape != returns.shape
            or epochs < 1 or minibatches < 1 or learning_rate <= 0
            or not torch.isfinite(critic_obs).all() or not torch.isfinite(returns).all()):
        raise ValueError('Invalid critic warmup data or optimization settings')
    obs = critic_obs.detach()[valid.bool()]
    targets = returns.detach()[valid.bool()].reshape(-1, 1)
    if not len(obs):
        raise ValueError('Critic warmup has no complete terminated episode samples')
    protected = {name: value.detach().clone() for name, value in policy.state_dict().items()
                 if not name.startswith('critic.')}
    optimizer = torch.optim.Adam(policy.critic.parameters(), lr=learning_rate)
    with torch.no_grad():
        before = float((policy.evaluate(obs) - targets).square().mean())
    updates = 0
    for _ in range(epochs):
        for indices in torch.randperm(len(obs), device=obs.device).tensor_split(min(minibatches, len(obs))):
            loss = (policy.evaluate(obs[indices]) - targets[indices]).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite critic warmup loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), max_grad_norm)
            if not torch.isfinite(norm):
                raise RuntimeError('Non-finite critic warmup gradient')
            optimizer.step()
            updates += 1
    with torch.no_grad():
        after = float((policy.evaluate(obs) - targets).square().mean())
    if any(not torch.equal(value, policy.state_dict()[name]) for name, value in protected.items()):
        raise RuntimeError('Critic warmup changed Actor or noise parameters')
    optimizer.zero_grad(set_to_none=True)
    return dict(samples=len(obs), epochs=epochs, optimizer_steps=updates,
                mse_before=before, mse_after=after, actor_and_std_unchanged=True)


class ReturnPPO(PPO):
    """Feedforward fixed-std PPO with a frozen Actor mean reference.

    Collection, timeout-adjusted processing and GAE use the pinned superclass.
    ``update(prehit_mask)`` takes the [time, env] mask sampled BEFORE each action.
    The returned ``candidate_stop`` is a decision for the caller, not an error
    hidden by rollback. All performed optimizer steps remain in the model.
    """
    def __init__(self, policy, reference_actor, *, fixed_std=.10, anchor_coef=.02,
                 kl_stop=.01, kl_abort=.02, **kwargs):
        if (not math.isfinite(fixed_std) or fixed_std <= 0 or anchor_coef < 0
                or not 0 < kl_stop <= kl_abort or policy.is_recurrent):
            raise ValueError('Invalid return PPO settings or recurrent policy')
        defaults = dict(num_learning_epochs=2, num_mini_batches=4, clip_param=.2,
                        gamma=.998, lam=.98, entropy_coef=0., learning_rate=1e-5,
                        schedule='fixed', desired_kl=None, normalize_advantage_per_mini_batch=False)
        defaults.update(kwargs)
        if (defaults['schedule'] != 'fixed' or defaults['entropy_coef'] != 0
                or defaults['normalize_advantage_per_mini_batch']
                or any(defaults.get(name) is not None for name in ('rnd_cfg', 'symmetry_cfg', 'multi_gpu_cfg'))):
            raise ValueError('Return PPO requires fixed schedule, zero entropy and plain single-device PPO')
        noise = policy.std if policy.noise_std_type == 'scalar' else policy.log_std
        with torch.no_grad():
            noise.fill_(fixed_std if policy.noise_std_type == 'scalar' else math.log(fixed_std))
        noise.requires_grad_(False)
        noise.grad = None
        super().__init__(policy, **defaults)
        self.trainable_parameters = [p for p in policy.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.trainable_parameters, lr=self.learning_rate)
        self.reference_actor = copy.deepcopy(reference_actor).to(self.device).eval()
        self.reference_actor.requires_grad_(False)
        self.fixed_std, self.anchor_coef = float(fixed_std), float(anchor_coef)
        self.kl_stop, self.kl_abort = float(kl_stop), float(kl_abort)

    @torch.no_grad()
    def rollout_kl(self):
        obs = self.storage.observations.flatten(0, 1)
        self.policy.update_distribution(obs)
        mean, std = self.policy.action_mean, self.policy.action_std
        old_mean = self.storage.mu.flatten(0, 1)
        old_std = self.storage.sigma.flatten(0, 1)
        kl = (torch.log(std / old_std)
              + (old_std.square() + (old_mean - mean).square()) / (2 * std.square()) - .5).sum(-1).mean()
        if not torch.isfinite(kl):
            raise RuntimeError('Non-finite full-rollout KL')
        return float(kl.clamp_min(0))

    def update(self, prehit_mask):
        storage = self.storage
        if storage.step != storage.num_transitions_per_env:
            raise ValueError('Return PPO needs a complete rollout buffer')
        if prehit_mask.shape != storage.observations.shape[:2] or prehit_mask.dtype != torch.bool:
            raise ValueError('Expected bool [time, env] pre-action prehit mask')
        obs = storage.observations.flatten(0, 1)
        critic_obs = storage.privileged_observations.flatten(0, 1)
        actions = storage.actions.flatten(0, 1)
        old_log = storage.actions_log_prob.flatten()
        old_values = storage.values.flatten()
        returns = storage.returns.flatten()
        advantages = storage.advantages.flatten()
        prehit = prehit_mask.to(obs.device).flatten()
        count = len(obs)
        if count % self.num_mini_batches:
            raise ValueError('Return PPO minibatches must cover the full rollout without dropped samples')
        with torch.no_grad():
            self.policy.update_distribution(obs)
            storage_error = max(float((self.policy.action_mean - storage.mu.flatten(0, 1)).abs().max()),
                                float((self.policy.action_std - storage.sigma.flatten(0, 1)).abs().max()),
                                float((self.policy.get_actions_log_prob(actions) - old_log).abs().max()))
            if not math.isfinite(storage_error) or storage_error > 1e-4:
                raise RuntimeError(f'Policy/storage mismatch before PPO update: {storage_error}')
            reference = self.reference_actor(obs)
        # As in the pinned Storage generator, use one permutation for all epochs.
        batches = torch.randperm(count, device=obs.device).reshape(self.num_mini_batches, -1)
        sums = dict(value_function=0., surrogate=0., entropy=0., anchor=0.)
        updates, stopped = 0, False
        for _ in range(self.num_learning_epochs):
            for indices in batches:
                if self.rollout_kl() > self.kl_stop:
                    stopped = True
                    break
                self.policy.update_distribution(obs[indices])
                log_prob = self.policy.get_actions_log_prob(actions[indices])
                ratio = (log_prob - old_log[indices]).exp()
                surrogate = torch.maximum(-advantages[indices] * ratio,
                    -advantages[indices] * ratio.clamp(1 - self.clip_param, 1 + self.clip_param)).mean()
                values = self.policy.evaluate(critic_obs[indices]).flatten()
                value_loss = (values - returns[indices]).square()
                if self.use_clipped_value_loss:
                    clipped = old_values[indices] + (values - old_values[indices]).clamp(-self.clip_param, self.clip_param)
                    value_loss = torch.maximum(value_loss, (clipped - returns[indices]).square())
                value_loss = value_loss.mean()
                selected = prehit[indices]
                if selected.any():
                    anchor = ((self.policy.action_mean[selected] - reference[indices][selected]) / self.fixed_std).square().mean()
                else:
                    anchor = surrogate.new_zeros(())
                loss = surrogate + self.value_loss_coef * value_loss + self.anchor_coef * anchor
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite return PPO loss')
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.trainable_parameters, self.max_grad_norm)
                if not torch.isfinite(norm):
                    raise RuntimeError('Non-finite return PPO gradient')
                self.optimizer.step()
                sums['value_function'] += float(value_loss.detach())
                sums['surrogate'] += float(surrogate.detach())
                sums['anchor'] += float(anchor.detach())
                sums['entropy'] += float(self.policy.entropy.mean().detach())
                updates += 1
            if stopped:
                break
        final_kl = self.rollout_kl()
        with torch.no_grad():
            if not torch.allclose(self.policy.action_std, torch.full_like(self.policy.action_std, self.fixed_std), rtol=0., atol=1e-7):
                raise RuntimeError('Fixed exploration noise changed during PPO')
            shift = float(((self.policy.action_mean[prehit] - reference[prehit]) / self.fixed_std).square().mean().sqrt()) if prehit.any() else 0.
        result = {name: total / max(updates, 1) for name, total in sums.items()}
        result.update(optimizer_steps=updates, kl=final_kl, early_stop=stopped,
                      candidate_stop=final_kl > self.kl_abort, bc_mean_shift_std=shift,
                      prehit_samples=int(prehit.sum()), storage_error=storage_error)
        storage.clear()
        return result
