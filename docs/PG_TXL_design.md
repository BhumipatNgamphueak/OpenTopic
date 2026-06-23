# PG-TXL — Privileged-Grounded In-Context Transformer-XL

**Status:** design draft (no code yet) · **Date:** 2026-06-03
**Author:** design doc for review before implementation

> **IMPLEMENTATION UPDATE (2026-06-11) — read before citing this doc.**
> The as-built method deviates from §4 in one critical way: `compute_aux_loss`
> **detaches the actor hidden** before the aux head (added after the original
> grounding gradient cost ~10pp survival vs plain TXL-CPF at DR×2; see
> commit history on `feat/pg-txl`). `L_rec` therefore trains **only the aux
> probe head** — it does *not* shape the actor's in-context representation.
> Mechanically, PG-TXL as trained = **TXL-CPF + asymmetric privileged critic**
> (`z_t` into the value head → lower-variance advantages) **+ a passive probe**
> whose `L_rec` curve measures how much DR information the actor's in-context
> state already carries. The env was also simplified to the TXL-CPF training
> distribution with a 16-D DR critic (66-D total, **no terrain block**) —
> commit `c77e45f`. Any report/paper claim must describe *this* mechanism,
> not §4's original grounding formulation.

Fuses the **CTS** (concurrent teacher–student, privileged-latent distillation) project
into the **TXL** (in-context Transformer-XL adaptation) project. One architecture,
trained end-to-end, deployed with **no privileged information**.

---

## 1. Thesis

TXL adapts *in-context* (attention over multi-trial history, KV cache persists across
continue-past-fall trial boundaries) but learns *what to extract from history* only from
PPO reward — a sparse, badly-shaped signal. CTS has a *dense, well-shaped* learning
signal (a privileged teacher encoder produces a latent `z_t` capturing true dynamics) but
its student is a fixed 1D-CNN over a short window and can't accumulate context across
failures.

**PG-TXL = TXL's mechanism + CTS's supervision.** The TXL stays the actor and keeps doing
in-context adaptation. During training, an auxiliary head decodes the privileged dynamics
latent `z_t` from the transformer's hidden state, grounding the attention summary in
ground-truth system-ID. At deployment the privileged path is dropped entirely — the
rollout path is byte-for-byte the current TXL.

**Falsifiable hypothesis:** PG-TXL reaches the same or higher OOD survival/reward than
plain TXL-CPF in *fewer* iterations, and/or a higher asymptote, because `L_rec` shapes the
context representation faster than reward alone. Ablation against plain TXL-CPF (identical
everything minus the aux loss) is the headline experiment.

---

## 2. The key design decision (resolved)

Chosen forks (from the design discussion):
- **Fusion style:** auxiliary head only — privileged info never feeds the *actor*.
- **Distill target:** learned teacher latent `z_t = E^t(x_priv)` (not raw `x_priv`).

**Trap:** a learned `z_t` used *only* as a detached target gets no gradient → frozen
random target. **Resolution:** `z_t` feeds the **critic** (asymmetric actor-critic), so
`E^t` is trained by the value loss. This mirrors CTS exactly (`critic = [o_t, z_t]`) and is
a standard privileged-critic design. The actor never sees `z_t` or `x_priv`.

```
            x_priv (26)  ──►  E^t  ──►  z_t (latent L)
                                         │            │
                                         │ (feeds)    │ detach()  ← distillation target
                                         ▼            ▼
   critic obs (proprio 50) ─► TXL_c ─► h_c ─► [h_c, z_t] ─► value      L_rec = MSE(ẑ, sg[z_t])
                                                                            ▲
   actor obs  (proprio 50) ─► TXL_a ─► h_a ─────┬─► actor_head ─► action  │
                                                └─► aux_head g ─► ẑ ───────┘
```

Deploy: drop `E^t`, `aux_head`, and the privileged critic. Actor path unchanged.

---

## 3. Components

| Component | What | New? | Trained by |
|---|---|---|---|
| Actor encoder + TXL backbone + actor_head | existing TXL actor | reuse | PPO surrogate **+ `L_rec`** |
| Critic encoder + TXL backbone | existing TXL critic over proprio | reuse | value loss |
| **`E^t` teacher encoder** | MLP `x_priv(26) → z_t(L)` | **new** | value loss (via critic) |
| **critic_head** | `[h_c (d_model), z_t (L)] → value` | **modified** (input += L) | value loss |
| **`aux_head` g** | MLP `h_a (d_model) → ẑ(L)` | **new** | `L_rec` |
| z standardizer | running mean/std of `z_t` for stable MSE | **new** (buffer) | EMA, no grad |

`L` (latent dim) = 16 to start (CTS default 8; 16 gives headroom; ablate 8/16/32).
`E^t` = `[26 → 256 → 128 → L]` ELU, last layer orthogonal gain 0.01 (copied from CTS).
`aux_head` = `[d_model(256) → 128 → L]` ReLU.

**z standardization (port from CTS's lesson):** CTS found raw encoder output magnitude
(~|z|≈48) makes MSE unstable. Track EMA `z_mean`/`z_std` over `z_t`; normalize both `ẑ` and
the target before MSE. Stored as non-persistent buffers, updated under `no_grad`.

---

## 4. Losses

```
L_total = L_PPO(actor)  +  c_v · L_value(critic)  +  λ_rec(t) · L_rec  −  c_ent · H
L_rec   = MSE( g(h_a) ,  detach( standardize(z_t) ) )     # aligned per valid timestep
λ_rec(t)= λ_max · min(1, iter / warmup)                   # warmup ramp (CTS: λ_max=5, warmup=1000)
```

- `L_rec` gradient flows into `aux_head` + actor encoder + actor backbone (shapes the
  in-context representation). It does **not** flow into `E^t` (target is detached).
  **[SUPERSEDED — see Implementation Update at top: as built, the actor hidden is
  also detached, so `L_rec` reaches only `aux_head`.]**
- `E^t` is trained only through `L_value` (critic path). Single optimizer owner — avoids
  the conflicting-momentum bug CTS documented (no separate `_rec_optimizer` needed because,
  unlike CTS, our student *is* the actor and is already in the PPO optimizer).

**Alignment (the implementation crux):** unlike CTS's stateless CNN, `h_a` depends on the
full causal segment. We must read `h_a` from the **same batched forward the PPO update
already runs** (`_actor_batch`), and `z_t` from the critic minibatch's privileged columns,
both unpadded with the **same `masks`** → they line up per valid timestep. Do **not** add a
separate transformer forward pass for `L_rec` (would ~double the heaviest compute).

---

## 5. Integration points (exact)

### 5.1 Policy — `modules/actor_critic_txl.py`
- `__init__`: add `priv_dim`, `latent_dim` args; build `teacher_encoder`, `aux_head`;
  change `critic_head` input from `d_model` to `d_model + latent_dim`; register
  `z_mean`/`z_std` buffers.
- `encode_teacher(x_priv) -> z_t`.
- Critic paths (`_critic_step`, `_critic_batch`, `evaluate`): split critic obs into
  `[proprio | x_priv]`, run backbone over proprio → `h_c`, compute `z_t = E^t(x_priv)`,
  `value = critic_head(cat[h_c, z_t])`.
- Actor batch path (`_actor_batch`): stash the unpadded pre-head hidden `out` as
  `self._last_actor_hidden` so the algorithm can compute `g(out)` without re-running the
  backbone. (Rollout paths untouched → deploy unchanged.)
- New method `aux_predict() -> g(self._last_actor_hidden)`.
- `act_inference` / `forward_step` unchanged → deployment identical to current TXL.

### 5.2 Algorithm — new `algorithms/ppo_aux.py` (subclass of the PPO already in use)
The TXL already runs a patched PPO (reads env `_trial_boundary_this_step`; see
`agents/rsl_rl_ppo_cfg.py:74`). Subclass its `update()` minibatch loop:
after `policy.act(obs, masks)` + `policy.evaluate(critic_obs, masks)` are called for a
minibatch, compute `z_t` from the critic minibatch privileged columns, `ẑ = policy.aux_predict()`,
`L_rec`, scale by `λ_rec(iter)`, add to the loss before `backward()`. Log `L_rec` and
the ramped `λ`. Single optimizer (the existing PPO one) covers actor+critic+`E^t`+`aux_head`.

### 5.3 Environment — `tasks/locomotion/robots/go2/velocity_env_cfg.py`
- `CriticCfg` (line ~463): append a `privileged` ObsTerm (26-D). Critic obs 50 → 76;
  actor obs stays 50. `num_critic_obs` flows to the policy automatically.
- **Privileged obs source (real cost):** CTS reads `env.extras["dr"]` populated by its
  `events.py`. The OpenTopic env's DR events do **not** currently write such a buffer.
  Two options:
  - (A) Port CTS's `privileged_internal_go2` / `privileged_external_go2` and add the
    matching event hooks that stash sampled DR (friction, mass, Kp/Kd, CoM, inertia,
    delay) into a buffer at reset. **Recommended** — clean, matches CTS semantics.
  - (B) Read the values back from Isaac managers directly each step (more fragile).
- The 26-D layout = internal 16 (friction, restitution, Δmass, ΔKp×3, ΔKd×3, Δcom×3,
  Δinertia×3, action_delay) + external 10 (contact force×3, per-foot contact×4, mean
  torque/type×3). External terms are timestep-varying — fine, `z_t` just tracks them.

### 5.4 Config — `agents/rsl_rl_ppo_cfg.py`
- `ActorCriticTxlCfg`: add `latent_dim=16`, `priv_dim=26`.
- New `TxlCtsPPORunnerCfg(TxlCpfPPORunnerCfg)`: `experiment_name="unitree_go2_velocity_txl_cts"`,
  `class_name` for algorithm → `PPOAux`, plus `cts_lambda_rec=5.0`, `cts_rec_warmup=1000`.
- Register task `Unitree-Go2-Velocity-TXL-CTS` in `robots/go2/__init__.py` (CPF env +
  the new runner cfg). The CPF multi-trial structure carries over unchanged.

### 5.5 Resume — `algorithms/runner_patches.py`
No change needed: new params live in the policy `state_dict` (saved by stock save) and the
sidecar already handles `common_step_counter` + command ranges.

---

## 6. Implementation plan (phased)

**Phase 0 — privileged obs plumbing (env).** Port CTS privileged obs fns + DR-stash event;
add `privileged` term to `CriticCfg`; unit-test that critic obs == 76 and the 26 columns
are non-constant across envs and constant within an episode (internal block). *Verify
before touching the policy.*

**Phase 1 — policy surgery.** Add `E^t`, `aux_head`, latent critic head, hidden stash,
z-standardizer. Shape-test: forward_step/act_inference still output 12 actions from 50-dim
obs; `evaluate` consumes 76-dim; `aux_predict` returns `[valid, L]`. Confirm a checkpoint
loads back into the *plain* TXL deploy path (aux/teacher keys ignorable).

**Phase 2 — algorithm.** `PPOAux.update` with aligned `L_rec` + warmup. Sanity run
(`--max_iterations 100 --num_envs 512`): PPO losses finite, `L_rec` decreasing, reward not
collapsing. Assert `_last_actor_hidden` row-count == `z_t` row-count (alignment guard).

**Phase 3 — short training + ablation.** Train `TXL-CTS` to ~1–2k iters next to a plain
`TXL-CPF` rerun (same seed/env). Compare reward curve + `L_rec`. Decide `λ_max`, `warmup`,
`L`.

**Phase 4 — full run + eval.** Train to 7200 (matches the canonical eval checkpoint). Run
through the existing MuJoCo `eval_metrics.py` and Isaac `eval_ood.py` matrices as a 5th
model alongside baseline / txl_cpf / n3 / n10.

---

## 7. Evaluation

Slot PG-TXL into the existing harness as one more model — no new eval code:
- MuJoCo sim2sim: `eval_7200_{dist,nodist}[_terrain]_dr{2,3,4}x_txl_cts.json` via the
  per-model loop in CLAUDE.md.
- Isaac OOD: register `Unitree-Go2-Velocity-TXL-CTS-OOD-{2,3,4}x`; run
  `eval_isaac_new_experiment.sh`.
- **Headline ablation:** PG-TXL vs plain TXL-CPF (only difference = `L_rec`). Report
  iterations-to-threshold, asymptotic OOD survival, T1→T10 adaptation gain.
- **Probe:** linear-decode true DR params from the actor hidden state (R² of `g`) — direct
  evidence the context encodes system-ID. This is a new, cheap, and very citeable figure
  for the report (rubric rows 6, 8).

---

## 8. Risks & mitigations

| Risk | Mitigation |
|---|---|
| `L_rec` fights PPO, destabilizes the actor | warmup ramp; small `λ_max`; gradient on actor backbone is auxiliary, monitor reward in Phase 2 |
| `E^t` frozen (no gradient) | **resolved** — `z_t` feeds critic value head |
| MSE instability from latent magnitude | z-standardization (CTS's documented lesson) |
| `h_a`↔`z_t` misalignment after unpad | shared `masks`; explicit row-count assert in Phase 2 |
| Extra forward pass cost | none added — reuse `_actor_batch` hidden; only `E^t`+`aux_head` MLPs added |
| Privileged buffer wrong/stale | Phase-0 unit test (constant-within-episode for internal block) |
| seg_len/num_steps_per_env invariant | untouched (still 128) |

---

## 9. Open questions for the user

1. **Latent dim `L`** — start at 16, or sweep 8/16/32 from the outset?
2. **`E^t` source** — port CTS's privileged obs + DR-stash events (option A, recommended),
   or do you already have DR values exposed somewhere in the OpenTopic env I should reuse?
3. **Train fresh or warm-start** PG-TXL from the existing `txl_cpf` checkpoint (faster, but
   confounds the iterations-to-threshold claim)?
4. **External privileged block (10-D)** — include it, or distill only the 16-D
   episode-constant internal block (cleaner "system-ID" story, since external signals are
   partly observable already)?
```
