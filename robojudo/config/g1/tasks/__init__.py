"""Auto-discovered Unitree G1 task / pipeline definitions.

Any module named ``*_task.py`` or ``*_tasks.py`` placed in ``robojudo/config/g1/tasks/`` is imported automatically
on startup, registering its ``@cfg_registry.register`` task configs for ``python scripts/run_pipeline.py -c <task>``.
"""

import importlib
import pkgutil
from pathlib import Path

from . import builders, imitation_tasks, switch_tasks  # noqa: F401

_BUILTIN = {"builders", "imitation_tasks", "switch_tasks"}
for _info in pkgutil.iter_modules([str(Path(__file__).resolve().parent)]):
    if (_info.name.endswith("_task") or _info.name.endswith("_tasks")) and _info.name not in _BUILTIN:
        importlib.import_module(f".{_info.name}", package=__name__)
