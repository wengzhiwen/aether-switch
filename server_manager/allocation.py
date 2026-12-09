"""Select declared GPU recipes and identify persistent instance bindings."""
from hashlib import sha256
import json
import re


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def valid_name(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value) and len(value) <= 64


def valid_instance_id(value):
    return isinstance(value, str) and all(valid_name(part) for part in value.split("--", 1))


def resolve_gpus(machine, names=None):
    from .core import ManagerError

    pool = machine["gpu"]["uuids"]
    aliases = machine["gpu"].get("aliases", {})
    if (not isinstance(pool, list) or not pool or not all(
            isinstance(uuid, str) and re.fullmatch(r"GPU-[a-zA-Z0-9-]+", uuid) for uuid in pool)
            or len(set(pool)) != len(pool)):
        raise ManagerError("Configure distinct GPU UUIDs in [gpu].uuids")
    if not isinstance(aliases, dict) or any(not valid_name(alias) or uuid not in pool for alias, uuid in aliases.items()):
        raise ManagerError("Each [gpu.aliases] entry must map a name to a configured GPU UUID")
    if names is None:
        return tuple(pool)
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(name, str) for name in names):
        raise ManagerError("Supply a nonempty list of GPU aliases or UUIDs")
    selected = tuple(aliases.get(name, name) for name in names)
    if set(selected) - set(pool) or len(set(selected)) != len(selected):
        raise ManagerError("GPU selection has unknown or repeated devices")
    return selected


def recipes(mode, machine):
    from .core import ManagerError

    if mode.version == 1:
        return {"legacy": (resolve_gpus(machine), {})}
    result = {}
    definitions = mode.cfg.get("allocations", {})
    if not isinstance(definitions, dict):
        raise ManagerError("[allocations] must be a table")
    for name, definition in definitions.items():
        if not valid_name(name) or not isinstance(definition, dict) or "gpus" not in definition:
            raise ManagerError("Invalid GPU allocation in mode " + mode.id)
        settings = definition.get("settings", {})
        if not isinstance(settings, dict):
            raise ManagerError("Allocation settings must be a table")
        result[name] = resolve_gpus(machine, definition["gpus"]), settings
    if not result:
        raise ManagerError("Mode has no declared GPU allocations: " + mode.id)
    return result


def select_recipe(mode, machine, names, allocation):
    from .core import ManagerError

    supported = recipes(mode, machine)
    selected = set(resolve_gpus(machine, names)) if names is not None else None
    matches = [name for name, (gpus, _) in supported.items()
               if (allocation is None or name == allocation) and (selected is None or selected == set(gpus))]
    if selected is None and allocation is None and mode.control.get("default_allocation") is not None:
        matches = [name for name in matches if name == mode.control["default_allocation"]]
    if len(matches) != 1:
        raise ManagerError("Select one supported GPU allocation for " + mode.id + ": " + ", ".join(supported))
    name = matches[0]
    return name, *supported[name]
