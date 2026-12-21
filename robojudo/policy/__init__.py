import importlib
import pkgutil
from pathlib import Path

from robojudo.utils.module_registry import Registry

from .base_policy import Policy
from .policy_cfgs import PolicyCfg

policy_registry = Registry(package="robojudo.policy", base_class=Policy)

__all__ = [
    "Policy",
    "PolicyCfg",
    "policy_registry",
]


def __getattr__(name: str) -> type[Policy]:
    try:
        policy_class = policy_registry.get(name)
    except Exception as e:
        raise AttributeError(f"module {__name__} has no attribute {name}") from e
    print(f"[Policy] Dynamic import of policy: {name}")
    globals()[name] = policy_class
    return policy_class


# Built-in policies (lazy-loaded on first instantiation)
_BUILTIN_POLICIES = {
    "amo_policy": "AMOPolicy",
    "mirrm_policy": "MirrmPolicy",
    "mirrm_latent_policy": "MirrmLatentPolicy",
}
for _mod, _cls in _BUILTIN_POLICIES.items():
    policy_registry.add(_cls, f".{_mod}")

# Auto-discover any custom `*_policy.py` dropped into `robojudo/policy/` so adding a new Policy
# subclass decorated with `@policy_registry.register` requires zero edits to this file.
for _info in pkgutil.iter_modules([str(Path(__file__).resolve().parent)]):
    if _info.name.endswith("_policy") and _info.name not in _BUILTIN_POLICIES and _info.name != "base_policy":
        importlib.import_module(f".{_info.name}", package=__name__)
