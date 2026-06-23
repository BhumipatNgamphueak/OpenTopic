"""Standalone test for the PG-TXL policy surgery (no Isaac sim needed).

Covers the post-audit (W1) + detached-probe design:
  * critic obs = [proprio | DR(distill) | terrain(value-only)].
  * teacher encoder E^t consumes ONLY the DR block; z_t feeds the value head and
    is the L_rec target. terrain feeds the value head via a separate critic-only
    encoder and is NEVER distilled into the blind actor.
  * L_rec trains ONLY the aux (probe) head: the actor hidden is DETACHED inside
    compute_aux_loss (backprop into the actor backbone degraded locomotion,
    10pp survival drop at DR×2), and the z_t target is detached too. The aux
    head is a passive probe of how much DR info the actor's in-context state
    carries; it does not shape the actor.
  * deploy paths (act_inference / forward_step) are privileged-blind (50-D).
  * plain TXL (critic == actor) leaves privileged OFF.

Run:  conda run -n env_isaaclab python scripts/tests/test_pg_txl_policy.py
"""
import sys
import torch

sys.path.insert(0, "unitree_rl_lab/source/unitree_rl_lab")
from unitree_rl_lab.modules.actor_critic_txl import ActorCriticTXL  # noqa: E402


def _build(num_actor, num_critic, **kw):
    return ActorCriticTXL(
        num_actor_obs=num_actor, num_critic_obs=num_critic, num_actions=12,
        d_model=64, n_heads=4, d_ff=128, n_layers=2, seg_len=8,
        latent_dim=16, priv_dim=16, **kw,
    )


def _grad_sum(module):
    return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)


def _check_aux(p, num_critic):
    B, T = 5, 8
    masks = torch.ones(T, B, dtype=torch.bool)
    obs = torch.randn(T, B, 50)
    crit = torch.randn(T, B, num_critic)
    p.zero_grad(set_to_none=True)
    p.act(obs, masks=masks)
    p.evaluate(crit, masks=masks)
    loss = p.compute_aux_loss()
    assert loss is not None and torch.isfinite(loss), f"aux loss bad: {loss}"
    assert p._last_actor_hidden.shape[:-1] == p._last_z_t.shape[:-1], "row misalignment"
    assert p._last_z_t.shape[-1] == 16, "z_t must be latent_dim=16"
    loss.backward()
    # L_rec must reach ONLY the aux (probe) head. The actor hidden is detached
    # (L_rec into the backbone degraded locomotion), and the teacher / terrain
    # encoders see only detached targets (W1).
    assert _grad_sum(p.aux_head) > 0, "aux head got no L_rec gradient"
    assert _grad_sum(p.actor_backbone) == 0, "actor backbone must NOT get L_rec grad (detached probe)"
    assert _grad_sum(p.actor_encoder) == 0, "actor encoder must NOT get L_rec grad (detached probe)"
    assert _grad_sum(p.teacher_encoder) == 0, "teacher encoder must NOT get L_rec grad (W1)"
    if p.terrain_dim > 0:
        assert _grad_sum(p.terrain_encoder) == 0, "terrain encoder must NOT get L_rec grad (W1)"


def test_dr_only():
    """critic = 50 + 16 DR (no terrain): distill=16, terrain=0."""
    p = _build(50, 66)
    assert p.use_privileged and p.distill_dim == 16 and p.terrain_dim == 0
    assert p.act_inference(torch.randn(5, 50)).shape == (5, 12)
    assert p.evaluate(torch.randn(5, 66)).shape == (5, 1)
    _check_aux(p, 66)
    print("[policy-test] DR-only (critic 66): PASS")


def test_dr_plus_terrain():
    """critic = 50 + 16 DR + 187 terrain: distill=16, terrain=187 value-only."""
    p = _build(50, 253)
    assert p.distill_dim == 16 and p.terrain_dim == 187 and p.terrain_embed_dim > 0
    # critic_head input must be d_model + latent + terrain_embed
    assert p.critic_head[0].in_features == 64 + 16 + p.terrain_embed_dim
    assert p.evaluate(torch.randn(5, 253)).shape == (5, 1)
    _check_aux(p, 253)
    # The value path DOES use terrain: a value backward must reach terrain_encoder.
    p.zero_grad(set_to_none=True)
    v = p.evaluate(torch.randn(6, 253))
    v.sum().backward()
    assert _grad_sum(p.terrain_encoder) > 0, "terrain must feed the value head"
    assert _grad_sum(p.teacher_encoder) > 0, "DR teacher must feed the value head"
    print("[policy-test] DR+terrain (critic 253): PASS")


def test_plain():
    p = _build(50, 50)
    assert not p.use_privileged and p.distill_dim == 0 and p.terrain_dim == 0
    assert p.act_inference(torch.randn(4, 50)).shape == (4, 12)
    assert p.evaluate(torch.randn(4, 50)).shape == (4, 1)
    assert p.compute_aux_loss() is None
    print("[policy-test] plain TXL backward-compat: PASS")


if __name__ == "__main__":
    test_dr_only()
    test_dr_plus_terrain()
    test_plain()
    print("[policy-test] ALL PASS")
