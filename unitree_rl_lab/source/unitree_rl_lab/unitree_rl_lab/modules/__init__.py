"""Custom neural network modules for PPO training.

Importing this package also injects :class:`ActorCriticTXL` into the rsl_rl
namespace so that rsl_rl's :class:`OnPolicyRunner` can resolve it by name
(``class_name="ActorCriticTXL"``) via its internal ``eval()`` lookup.
"""

from .actor_critic_txl import ActorCriticTXL

__all__ = ["ActorCriticTXL"]


def _register_with_rsl_rl() -> None:
    """Expose custom policy classes to rsl_rl's runner-side eval lookup.

    rsl_rl's OnPolicyRunner does ``policy_class = eval(class_name)``, so the
    class needs to be reachable from that module's global namespace. We patch
    it in here instead of monkey-patching the upstream runner file.
    """
    try:
        import rsl_rl.modules as _rsl_modules
        import rsl_rl.runners.on_policy_runner as _rsl_runner
    except ImportError:
        return

    setattr(_rsl_modules, "ActorCriticTXL", ActorCriticTXL)
    setattr(_rsl_runner, "ActorCriticTXL", ActorCriticTXL)


_register_with_rsl_rl()
