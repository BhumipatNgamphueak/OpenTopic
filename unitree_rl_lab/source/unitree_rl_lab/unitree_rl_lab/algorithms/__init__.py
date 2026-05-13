"""Algorithm-side patches and extensions for rsl_rl.

Importing this package monkey-patches ``rsl_rl.algorithms.ppo.PPO`` to support
LocoFormer multi-trial episodes — see :mod:`.ppo_patches` for details.

Mixed-precision (AMP) and ZeRO-style optimizer patches are applied by
:mod:`.amp_patches` — see that module for details.
"""

from . import ppo_patches  # noqa: F401
from . import amp_patches  # noqa: F401
from . import runner_patches  # noqa: F401
