"""unitree_rl_lab: locomotion RL tasks and custom modules for Unitree robots."""

# Importing the modules subpackage registers ActorCriticTXL with rsl_rl so that
# the OnPolicyRunner can resolve it by name when the PPO runner cfg is parsed.
from . import modules  # noqa: F401

# Importing the algorithms subpackage monkey-patches PPO.process_env_step so
# that LocoFormer multi-trial episodes cut GAE across trial boundaries while
# keeping the TXL KV cache rolling. Harmless for the MLP baseline (the patch
# is a no-op when the policy has no ``trial_steps`` attribute).
from . import algorithms  # noqa: F401
