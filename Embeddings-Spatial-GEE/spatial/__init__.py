"""
spatial/__init__.py — Registry, auto-discovery, and build_spatial() factory.

Adding a new spatial attention method
--------------------------------------
1. Create spatial/<method_name>.py
2. Decorate your class with @register("<method_name>")
3. Inherit from SpatialBase and implement forward()
4. Add a matching block under spatial: in the config
5. Set spatial.type: "<method_name>" in the config

That is all.  No changes to spatial_train.py, spatial_infer.py, or this file.

Auto-discovery
--------------
Every .py file in this folder (except __init__.py and base.py) is imported
automatically at module load time.  The @register decorator populates the
registry as a side effect of the import.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Dict, Type

from .base import SpatialBase

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_REGISTRY: Dict[str, Type[SpatialBase]] = {}


def register(name: str):
    """
    Class decorator — registers a SpatialBase subclass under `name`.

    Usage::

        @register("natten")
        class NATTENSpatial(SpatialBase):
            ...
    """
    def decorator(cls: Type[SpatialBase]) -> Type[SpatialBase]:
        if name in _REGISTRY:
            raise ValueError(
                f"[spatial] '{name}' is already registered "
                f"(by {_REGISTRY[name].__module__}.{_REGISTRY[name].__name__}). "
                f"Choose a different name."
            )
        _REGISTRY[name] = cls
        return cls
    return decorator


# ---------------------------------------------------------------------------
# Auto-discovery: import every *.py in this folder except __init__ and base
# ---------------------------------------------------------------------------
_here = Path(__file__).parent
for _f in sorted(_here.glob("*.py")):
    if _f.stem not in ("__init__", "base"):
        importlib.import_module(f"spatial.{_f.stem}")


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_spatial(cfg: dict) -> SpatialBase:
    """
    Instantiate the spatial attention module specified by cfg["spatial"]["type"].

    The method-specific hyper-parameters are read from cfg["spatial"][<type>].

    Example config::

        spatial:
          type: "natten"
          natten:
            neighborhood: 7
            dim: 64
            heads: 4
            token_chunk: 96

    Args:
        cfg:  full training config dict (top-level, as loaded from YAML)

    Returns:
        SpatialBase subclass instance (not yet moved to device)

    Raises:
        KeyError   if cfg["spatial"]["type"] is not in the registry
        KeyError   if cfg["spatial"][<type>] block is missing
    """
    spatial_cfg = cfg["spatial"]
    name        = spatial_cfg["type"]

    if name not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise KeyError(
            f"[spatial] Unknown method '{name}'. "
            f"Available: {available}. "
            f"To add a new method create spatial/{name}.py with @register('{name}')."
        )

    if name not in spatial_cfg:
        raise KeyError(
            f"[spatial] Config block 'spatial.{name}:' not found. "
            f"Add it to your YAML under the 'spatial:' section."
        )

    return _REGISTRY[name](spatial_cfg[name])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = ["SpatialBase", "register", "build_spatial"]
