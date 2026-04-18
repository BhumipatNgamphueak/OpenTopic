"""Transformer-XL actor-critic for in-context locomotion adaptation.

This module defines :class:`ActorCriticTXL`, a drop-in replacement for
``rsl_rl.modules.ActorCritic`` that uses a causal transformer backbone instead
of an MLP or LSTM. It satisfies the recurrent actor-critic interface expected
by ``rsl_rl`` (``is_recurrent = True``, ``get_hidden_states``, ``reset``) so
the stock PPO runner can drive it without modification.

Architecture:
- Pre-LN causal transformer with explicit Q/K/V projections (no
  ``nn.MultiheadAttention`` so we can cache K and V).
- ALiBi positional bias (Press et al. 2022) — relative, parameter-free, and
  works natively with KV caches regardless of how the rolling window shifts.
- Per-layer KV cache of shape ``[B, seg_len, n_heads, d_head]``. Rollout
  cost drops from O(seg_len²) per step to O(seg_len), which is what unlocks
  ``seg_len`` values large enough to span multiple trials.
- Actor and critic each have their own encoder, transformer stack, and cache
  so the value function can see asymmetric (privileged) observations.
- Rollout state lives inside the backbones. rsl_rl's hidden-state storage
  receives lightweight placeholder tensors instead — a full KV cache is too
  heavy to push through ``RolloutStorage``'s RNN-shaped buffers and doesn't
  need to: trajectory splits at done boundaries are enough for the PPO update
  path, which rebuilds attention from scratch over each padded segment.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import unpad_trajectories


class MLPEncoder(nn.Module):
    """Two-layer MLP that lifts observations into the transformer latent space."""

    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _alibi_slopes(n_heads: int) -> torch.Tensor:
    """ALiBi slopes — the recipe from Press et al. 2022, Appendix B."""
    def _power_of_2(n):
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * ratio ** i for i in range(n)]

    if math.log2(n_heads).is_integer():
        return torch.tensor(_power_of_2(n_heads))
    # Non-power-of-2: interpolate, cheapest safe fallback.
    closest = 2 ** math.floor(math.log2(n_heads))
    slopes = _power_of_2(closest)
    extra = _power_of_2(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes + extra)


class CausalMHA(nn.Module):
    """Causal multi-head attention with ALiBi bias and KV-cache stepping.

    Two modes:
      * :meth:`forward` — full sequence ``[B, L, d_model]`` → ``[B, L, d_model]``
        used at PPO update time.
      * :meth:`forward_step` — single-token step with a rolling K/V cache used
        at rollout time.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.attn_dropout = nn.Dropout(dropout)

        self.register_buffer("slopes", _alibi_slopes(n_heads), persistent=False)

    # ------- Full-sequence (PPO update) -------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each [B, L, H, d_head]
        q = q.permute(0, 2, 1, 3)  # [B, H, L, d_head]
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, L, L]

        # Causal mask: upper triangle (strictly above the diagonal) = -inf
        causal = torch.triu(
            torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn = attn.masked_fill(causal, float("-inf"))

        # ALiBi bias: -slope_h * (i - j) for i >= j, 0 above the diagonal
        # (the causal mask already nukes i < j so we don't care about those).
        pos = torch.arange(L, device=x.device, dtype=attn.dtype)
        rel = (pos[:, None] - pos[None, :]).clamp_min(0)  # [L, L]
        bias = -self.slopes.to(attn.dtype)[:, None, None] * rel[None, :, :]  # [H, L, L]
        attn = attn + bias[None]

        attn = torch.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)  # [B, H, L, d_head]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, L, self.d_model)
        return self.out_proj(out)

    # ------- Single-step with rolling KV cache (rollout) -------
    def forward_step(
        self,
        x: torch.Tensor,                # [B, 1, d_model]
        k_cache: torch.Tensor,          # [B, L, H, d_head]
        v_cache: torch.Tensor,          # [B, L, H, d_head]
        pad_mask: torch.Tensor,         # [B, L] bool — True = padded slot
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.size(0)
        L = k_cache.size(1)

        qkv = self.qkv(x).view(B, 1, 3, self.n_heads, self.d_head)
        q, k_new, v_new = qkv.unbind(dim=2)  # each [B, 1, H, d_head]

        # Roll the cache left so the oldest slot falls off, then write the new
        # K/V into the now-free final slot.
        k_cache = torch.roll(k_cache, shifts=-1, dims=1)
        v_cache = torch.roll(v_cache, shifts=-1, dims=1)
        k_cache = k_cache.clone()
        v_cache = v_cache.clone()
        k_cache[:, -1:] = k_new
        v_cache[:, -1:] = v_new

        q = q.permute(0, 2, 1, 3)            # [B, H, 1, d_head]
        k = k_cache.permute(0, 2, 1, 3)      # [B, H, L, d_head]
        v = v_cache.permute(0, 2, 1, 3)      # [B, H, L, d_head]

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, 1, L]

        # ALiBi bias: the current query is at "position" L-1, cached keys sit
        # at positions 0..L-1. Relative distance is (L-1) - j, j = 0..L-1.
        dist = torch.arange(L - 1, -1, -1, device=x.device, dtype=attn.dtype)
        bias = -self.slopes.to(attn.dtype)[:, None] * dist[None, :]  # [H, L]
        attn = attn + bias.view(1, self.n_heads, 1, L)

        # Zero-pad slots must not contribute.
        attn = attn.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # [B, H, 1, d_head]
        out = out.permute(0, 2, 1, 3).contiguous().view(B, 1, self.d_model)
        return self.out_proj(out), k_cache, v_cache


class TXLLayer(nn.Module):
    """Pre-LN transformer block wrapping :class:`CausalMHA` and a GELU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalMHA(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.dropout(self.attn(h))
        h = self.ln2(x)
        x = x + self.dropout(self.ff(h))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.ln1(x)
        a, k_cache, v_cache = self.attn.forward_step(h, k_cache, v_cache, pad_mask)
        x = x + self.dropout(a)
        h = self.ln2(x)
        x = x + self.dropout(self.ff(h))
        return x, k_cache, v_cache


class TransformerXLBackbone(nn.Module):
    """Causal transformer with per-layer KV caches for O(L) rollout steps."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 6,
        seg_len: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_layers = n_layers
        self.seg_len = seg_len

        self.layers = nn.ModuleList(
            [TXLLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(d_model)

        # Per-layer rolling KV caches (rollout-time only; no gradients).
        self._k_cache: list[torch.Tensor] | None = None
        self._v_cache: list[torch.Tensor] | None = None
        self._pad_mask: torch.Tensor | None = None  # [B, seg_len] bool

    # ------------------------------------------------------------------
    # Context management
    # ------------------------------------------------------------------
    def reset_context(self, batch_size: int, device: torch.device, dtype: torch.dtype):
        shape = (batch_size, self.seg_len, self.n_heads, self.d_head)
        self._k_cache = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(self.n_layers)
        ]
        self._v_cache = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(self.n_layers)
        ]
        self._pad_mask = torch.ones(
            batch_size, self.seg_len, device=device, dtype=torch.bool
        )

    def reset_dones(self, dones: torch.Tensor | None):
        if self._k_cache is None or dones is None:
            return
        if dones.dtype != torch.bool:
            dones = dones.bool()
        if dones.any():
            for kc in self._k_cache:
                kc[dones] = 0.0
            for vc in self._v_cache:
                vc[dones] = 0.0
            self._pad_mask[dones] = True

    @property
    def has_context(self) -> bool:
        return self._k_cache is not None

    # ------------------------------------------------------------------
    # Rollout (single-step with KV cache)
    # ------------------------------------------------------------------
    def forward_step(self, token: torch.Tensor) -> torch.Tensor:
        """token: ``[B, d_model]`` → returns ``[B, d_model]`` (last position)."""
        batch_size = token.size(0)
        if self._k_cache is None or self._k_cache[0].size(0) != batch_size:
            self.reset_context(batch_size, token.device, token.dtype)

        # Roll the pad mask one step left, mark the fresh slot as valid.
        self._pad_mask = torch.roll(self._pad_mask, shifts=-1, dims=1)
        self._pad_mask[:, -1] = False

        x = token.unsqueeze(1)  # [B, 1, d_model]
        for i, layer in enumerate(self.layers):
            x, self._k_cache[i], self._v_cache[i] = layer.forward_step(
                x, self._k_cache[i], self._v_cache[i], self._pad_mask
            )
        x = self.ln_out(x)
        return x.squeeze(1)

    # ------------------------------------------------------------------
    # Batched update (PPO)
    # ------------------------------------------------------------------
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: ``[B, T, d_model]`` — full causal pass with ALiBi."""
        x = tokens
        for layer in self.layers:
            x = layer(x)
        return self.ln_out(x)


class ActorCriticTXL(nn.Module):
    """Transformer-XL actor-critic compatible with rsl_rl's recurrent interface."""

    is_recurrent = True

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 1024,
        n_layers: int = 6,
        seg_len: int = 128,
        init_noise_std: float = 0.5,
        dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        if kwargs:
            # rsl_rl may forward legacy kwargs (activation, etc.) — ignore them.
            pass

        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.num_actions = num_actions
        self.d_model = d_model

        # Separate encoders + backbones for actor and critic.
        self.actor_encoder = MLPEncoder(num_actor_obs, d_model)
        self.critic_encoder = MLPEncoder(num_critic_obs, d_model)

        self.actor_backbone = TransformerXLBackbone(
            d_model, n_heads, d_ff, n_layers, seg_len, dropout
        )
        self.critic_backbone = TransformerXLBackbone(
            d_model, n_heads, d_ff, n_layers, seg_len, dropout
        )

        # Output heads.
        self.actor_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_actions),
        )
        self.critic_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

        # Gaussian policy with a per-action learnable log_std.
        self.log_std = nn.Parameter(
            math.log(init_noise_std) * torch.ones(num_actions)
        )
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

        # Action mask (LocoFormer Block B). ``True`` at positions the current
        # robot actually drives, ``False`` for zero-padded slots. By default
        # every action dim is active; robots with fewer DoFs can call
        # :meth:`set_action_mask` after construction to disable the tail.
        self.register_buffer(
            "action_mask",
            torch.ones(num_actions, dtype=torch.bool),
            persistent=False,
        )

        print(f"[ActorCriticTXL] actor-obs={num_actor_obs} critic-obs={num_critic_obs} "
              f"actions={num_actions} d_model={d_model} heads={n_heads} "
              f"layers={n_layers} seg_len={seg_len}")

    def set_action_mask(self, mask: torch.Tensor) -> None:
        """Install a ``[num_actions]`` bool mask; False entries are frozen at 0."""
        if mask.shape != self.action_mask.shape:
            raise ValueError(
                f"action_mask shape {tuple(mask.shape)} does not match "
                f"policy num_actions {tuple(self.action_mask.shape)}"
            )
        self.action_mask = mask.to(dtype=torch.bool, device=self.action_mask.device)

    # ------------------------------------------------------------------
    # rsl_rl lifecycle hooks
    # ------------------------------------------------------------------
    def reset(self, dones: torch.Tensor | None = None):
        self.actor_backbone.reset_dones(dones)
        self.critic_backbone.reset_dones(dones)

    def forward(self):
        raise NotImplementedError("Use act / evaluate instead of forward().")

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        super().load_state_dict(state_dict, strict=strict)
        return True

    def get_hidden_states(self):
        """Return placeholder hidden states so rsl_rl's RolloutStorage is happy.

        The real context lives inside the backbones' rolling buffers — we just
        need rsl_rl to allocate storage buffers of a consistent shape. Before
        the first rollout step the context is still None, in which case we
        return ``None`` so rsl_rl skips the save entirely.
        """
        if not self.actor_backbone.has_context:
            return None
        k0 = self.actor_backbone._k_cache[0]
        batch_size = k0.size(0)
        device = k0.device
        placeholder = torch.zeros(1, batch_size, 1, device=device)
        return placeholder, placeholder.clone()

    # ------------------------------------------------------------------
    # Distribution helpers
    # ------------------------------------------------------------------
    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        ent = self.distribution.entropy()
        if not self.action_mask.all():
            ent = ent * self.action_mask.to(dtype=ent.dtype)
        return ent.sum(dim=-1)

    def update_distribution(self, mean: torch.Tensor):
        mask_f = self.action_mask.to(dtype=mean.dtype)
        mean = mean * mask_f  # force masked slots to zero mean
        std = torch.exp(self.log_std).expand_as(mean)
        self.distribution = Normal(mean, std)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        log_prob = self.distribution.log_prob(actions)
        # Masked action slots should contribute zero to the PPO surrogate so
        # the policy doesn't waste capacity on frozen dimensions.
        if not self.action_mask.all():
            log_prob = log_prob * self.action_mask.to(dtype=log_prob.dtype)
        return log_prob.sum(dim=-1)

    # ------------------------------------------------------------------
    # Act / evaluate
    # ------------------------------------------------------------------
    def act(
        self,
        observations: torch.Tensor,
        masks: torch.Tensor | None = None,
        hidden_states=None,
    ) -> torch.Tensor:
        if masks is not None:
            mean = self._actor_batch(observations, masks)
        else:
            mean = self._actor_step(observations)
        self.update_distribution(mean)
        action = self.distribution.sample()
        if not self.action_mask.all():
            action = action * self.action_mask.to(dtype=action.dtype)
        return action

    def act_inference(self, observations: torch.Tensor) -> torch.Tensor:
        mean = self._actor_step(observations)
        if not self.action_mask.all():
            mean = mean * self.action_mask.to(dtype=mean.dtype)
        return mean

    def evaluate(
        self,
        critic_observations: torch.Tensor,
        masks: torch.Tensor | None = None,
        hidden_states=None,
    ) -> torch.Tensor:
        if masks is not None:
            return self._critic_batch(critic_observations, masks)
        return self._critic_step(critic_observations)

    # ------------------------------------------------------------------
    # Private forward paths
    # ------------------------------------------------------------------
    def _actor_step(self, obs: torch.Tensor) -> torch.Tensor:
        token = self.actor_encoder(obs)
        out = self.actor_backbone.forward_step(token)
        return self.actor_head(out)

    def _critic_step(self, obs: torch.Tensor) -> torch.Tensor:
        token = self.critic_encoder(obs)
        out = self.critic_backbone.forward_step(token)
        return self.critic_head(out)

    def _actor_batch(self, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        # obs: [T, B, obs_dim] → tokens: [B, T, d_model]
        tokens = self.actor_encoder(obs).transpose(0, 1)
        out = self.actor_backbone(tokens).transpose(0, 1)  # [T, B, d_model]
        out = unpad_trajectories(out, masks)  # [valid, d_model]
        return self.actor_head(out)

    def _critic_batch(self, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        tokens = self.critic_encoder(obs).transpose(0, 1)
        out = self.critic_backbone(tokens).transpose(0, 1)
        out = unpad_trajectories(out, masks)
        return self.critic_head(out)
