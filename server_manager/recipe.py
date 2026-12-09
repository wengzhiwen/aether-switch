"""Optional stdlib helpers for adapters; model-specific behavior stays in modes."""
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import stat
import tomllib
import urllib.request


def load(directory):
    directory = Path(directory).resolve()
    project = directory.parent.parent
    cfg = tomllib.loads((directory / "mode.toml").read_text())
    machine = tomllib.loads((project / "machine.toml").read_text())
    return directory, project, cfg, machine


def local_path(directory, value):
    path = Path(value)
    return path if path.is_absolute() else Path(directory) / path


def require_files(paths):
    for path in paths:
        if not Path(path).is_file():
            raise ValueError("Required local file missing: " + str(path))


def require_versions(versions):
    for name, expected in versions.items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise ValueError(f"Expected {name} {expected}, found {actual}; prepare explicitly")


def environment(directory, cfg, machine, *, context=None):
    directory = Path(directory)
    runtime = Path(context["runtime"]) if context else directory.parent.parent / ".runtime" / cfg["id"]
    gpus = context["gpu_uuids"] if context else machine["gpu"]["uuids"]
    # Called only while constructing a launch, never by status/check.
    directories = {"HF_HOME": runtime / "cache/huggingface",
                   "TORCH_HOME": runtime / "cache/torch",
                   "XDG_CACHE_HOME": runtime / "cache/xdg",
                   "XDG_STATE_HOME": runtime / "state",
                   "TRITON_CACHE_DIR": runtime / "cache/triton",
                   "TMPDIR": runtime / "cache/tmp"}
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({key: str(value) for key, value in cfg.get("environment", {}).items()})
    env.update({key: str(value) for key, value in directories.items()})
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus),
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PATH=str(directory / ".venv/bin") + os.pathsep + env.get("PATH", ""))
    return env


def get_json(url, headers=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, headers=headers or {}), timeout=5) as response:
        return json.load(response)


def settled_operation(record_path, lock_path, *, terminal_states, event_terminal_states,
                      require_io_closed=False, verify_result=None):
    """Read a terminal, acknowledged operation under its publisher's lock.

    The adapter owns state names and optional durable-result verification. The
    publisher must hold an exclusive flock while updating the record or doing
    work. Missing evidence, active I/O, unknown events and incomplete ACKs keep
    the operation unsettled. Neither records nor lock files are created.
    """
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        with os.fdopen(os.open(lock_path, flags), "rb") as lock:
            if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
                return False
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            with os.fdopen(os.open(record_path, flags), "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    return False
                record = json.load(source)
            if not isinstance(record, dict) or record.get("state") == "unknown":
                return False
            if record.get("state") not in terminal_states:
                return False
            if require_io_closed and record.get("local_closed") is not True:
                return False
            if "local_closed" in record and record["local_closed"] is not True:
                return False
            events, acked = record.get("events"), record.get("acked_sequence")
            if not isinstance(events, list) or type(acked) is not int or acked != len(events):
                return False
            if any(not isinstance(event, dict) or event.get("state") == "unknown"
                   or event.get("state") not in event_terminal_states for event in events):
                return False
            return verify_result is None or verify_result(record) is True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
