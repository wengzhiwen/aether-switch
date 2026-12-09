"""One lifecycle, backed by user systemd cgroups. State files are evidence only."""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
import ipaddress
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import socket
import stat
import subprocess
import sys
import time
import tomllib
from uuid import uuid4

from .allocation import fingerprint, recipes, resolve_gpus, select_recipe, valid_instance_id, valid_name

USER_RUNTIME_ROOT = Path("/run/user")
USER_BUS_VARIABLES = ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
USER_BUS_UNAVAILABLE = "User systemd bus unavailable. Run in the user session or configure its XDG_RUNTIME_DIR or DBUS_SESSION_BUS_ADDRESS."

LINKS = ("start", "status", "stop", "force-stop", "launch")
LIVE = {"active", "activating", "deactivating", "reloading"}
PROPERTIES = ("Description", "Id", "LoadState", "ActiveState", "SubState", "MainPID", "ControlGroup",
              "InvocationID", "ExecStart", "Transient", "KillMode", "TimeoutStopUSec",
              "Restart", "Result", "ExecMainCode", "ExecMainStatus")


class ManagerError(RuntimeError):
    pass


class UserBusUnavailable(ManagerError):
    pass


def user_bus_environment(environ):
    """Fill missing session variables from the existing bus for this UID."""
    env = dict(environ)
    # An explicit user-session endpoint can be outside the canonical local runtime.
    if any(env.get(name) for name in USER_BUS_VARIABLES):
        return env
    uid = os.getuid()
    runtime = USER_RUNTIME_ROOT / str(uid)
    bus = runtime / "bus"
    try:
        directory = runtime.lstat()
        if (directory.st_uid != uid or not stat.S_ISDIR(directory.st_mode)
                or directory.st_mode & (stat.S_IWGRP | stat.S_IWOTH)):
            return env
        endpoint = bus.lstat()
    except OSError:
        return env
    if endpoint.st_uid == uid and stat.S_ISSOCK(endpoint.st_mode):
        env.update(XDG_RUNTIME_DIR=str(runtime), DBUS_SESSION_BUS_ADDRESS="unix:path=" + str(bus))
    return env


def run(argv, timeout=30, check=True, **kwargs):
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **kwargs)
    if check and result.returncode:
        raise ManagerError(f"{argv[0]} failed ({result.returncode}): {result.stderr.strip() or result.stdout.strip()}")
    return result


def boot_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


TIME_UNITS = {"us": 1e-6, "ms": 1e-3, "s": 1, "min": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_timespan(value):
    """Parse a systemd timespan ('5s', '1min 30s', '500ms') into seconds; None if unreadable."""
    if value in ("infinity", ""):
        return None
    total = 0.0
    for number, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*([a-z]+)", value):
        if unit not in TIME_UNITS:
            return None
        total += float(number) * TIME_UNITS[unit]
    return total


def pid_identity(pid):
    try:
        # comm can contain spaces and parentheses; starttime is field 22.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] in {"Z", "X"} else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


def pid_group(pid):
    try:
        for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                return line[3:]
    except (FileNotFoundError, ProcessLookupError):
        pass
    return ""


def in_group(group, parent):
    return bool(parent) and (group == parent or group.startswith(parent + "/"))


def cgroup_pids(group):
    directory = Path("/sys/fs/cgroup" + group)
    if not group or not directory.exists():
        return []
    values = set()
    for path in directory.rglob("cgroup.procs"):
        try:
            values.update(int(pid) for pid in path.read_text().split())
        except FileNotFoundError:
            pass
    return sorted(values)


def cgroup_empty(group):
    if not group:
        return True
    try:
        return "populated 0" in Path("/sys/fs/cgroup" + group, "cgroup.events").read_text()
    except FileNotFoundError:
        return True


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        os.chmod(temporary, 0o600)
        json.dump(value, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Mode:
    def __init__(self, root, identifier, cfg=None):
        if not valid_name(identifier):
            raise ManagerError("Invalid mode ID")
        self.id = identifier
        self.directory = root / "modes" / identifier
        self.cfg = cfg if cfg is not None else tomllib.loads((self.directory / "mode.toml").read_text())
        if self.cfg.get("id") != identifier:
            raise ManagerError("mode.toml ID must equal directory name: " + identifier)
        self.control = self.cfg.get("control", {})
        self.version = self.control.get("version")
        if type(self.version) is not int or self.version not in (1, 2):
            raise ManagerError("Missing supported [control] contract: " + identifier)
        self.instance = None
        self.instance_id = identifier
        self.context = None
        self.gpus = None
        self.allocation = None
        self.ports = None
        self.unit = "server-mgr-" + identifier + ".service"
        self.launch_backend = self.control.get("runtime", "systemd")
        if self.launch_backend not in ("systemd", "docker"):
            raise ManagerError("Unsupported [control] runtime (systemd/docker): " + identifier)
        self.container = "server-mgr-" + identifier if self.launch_backend == "docker" else None
        self.runtime = root / ".runtime" / identifier
        self.python = self.directory / self.control["interpreter"]
        self.adapter = self.control["adapter"]
        if not self.python.is_absolute() or not self.python.is_relative_to(self.directory):
            raise ManagerError("interpreter must be inside the mode")
        if not (self.directory / self.adapter).resolve().is_relative_to(self.directory.resolve()):
            raise ManagerError("adapter must be inside the mode")


    def bind(self, root, machine, allocation, gpus, instance, settings):
        if self.version == 1:
            if instance is not None:
                raise ManagerError("Named instances require a version 2 adapter")
            self.gpus = gpus
            return self
        instance = allocation if instance is None else instance
        if not valid_name(instance):
            raise ManagerError("Invalid instance name")
        self.instance = instance
        self.instance_id = self.id + "--" + instance
        self.unit = "server-mgr-" + self.instance_id + ".service"
        self.container = "server-mgr-" + self.instance_id if self.container else None
        self.runtime = root / ".runtime" / "instances" / self.instance_id
        self.allocation = allocation
        self.gpus = tuple(gpus)
        self.context = {"mode": self.id, "instance_id": self.instance_id, "instance": instance,
                        "allocation": allocation, "gpu_uuids": list(gpus), "runtime": str(self.runtime),
                        "mode_config": self.cfg, "machine_config": machine, "settings": settings,
                        "container": self.container}
        return self

    def identity(self):
        return {"mode": self.id, "instance": self.instance, "instance_id": self.instance_id,
                "allocation": self.allocation, "gpu_uuids": list(self.gpus or ())}

    def hook_environment(self, env):
        if self.context is not None:
            env["SERVER_MGR_INSTANCE_CONTEXT"] = json.dumps(self.context, default=str)
        return env


class Systemd:
    def run_user(self, argv, **kwargs):
        env = user_bus_environment(os.environ)
        if not any(env.get(name) for name in USER_BUS_VARIABLES):
            raise UserBusUnavailable(USER_BUS_UNAVAILABLE)
        return run(argv, env=env, **kwargs)

    def show(self, mode):
        argv = ["systemctl", "--user", "show", mode.unit]
        for prop in PROPERTIES:
            argv += ["-p", prop]
        result = self.run_user(argv, check=False)
        props = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if not props:
            raise ManagerError("Cannot query user systemd: " + result.stderr.strip())
        return props

    def live_names(self):
        output = self.run_user(["systemctl", "--user", "list-units", "server-mgr-*.service", "--all",
                      "--plain", "--no-legend", "--no-pager"]).stdout
        return {parts[0] for line in output.splitlines() if len(parts := line.split()) >= 4 and parts[2] in LIVE}

    def start(self, mode, nonce, stop_seconds, attempt):
        mode.runtime.mkdir(parents=True, exist_ok=True)
        logfile = mode.runtime / "server.log"
        # Keep failed units until an explicit stop/reset so exit evidence survives.
        self.run_user(["systemctl", "--user", "reset-failed", mode.unit], check=False)
        return self.run_user(["systemd-run", "--user", "--quiet", "--unit=" + mode.unit,
                    "--description=" + attempt,
                    "--property=Type=exec", "--property=KillMode=control-group",
                    f"--property=TimeoutStopSec={stop_seconds}s", "--property=Restart=no",
                    "--property=SendSIGKILL=yes", "--property=Delegate=no", "--property=UMask=0077",
                    "--property=StandardOutput=append:" + str(logfile),
                    "--property=StandardError=append:" + str(logfile),
                    "--setenv=SERVER_MGR_LAUNCH_TOKEN=" + nonce, "--", str(mode.directory / "launch.sh"),
                    *(["--instance", mode.instance] if mode.instance else [])])

    def stop(self, mode, force, expected):
        props = self.show(mode)
        if props.get("LoadState") == "not-found":
            return
        if props.get("InvocationID") != expected:
            raise ManagerError("Unit invocation changed; refusing to stop: " + mode.instance_id)
        if force:
            result = self.run_user(["systemctl", "--user", "kill", "--kill-whom=all", "--signal=SIGKILL", mode.unit], check=False)
            # A unit may finish between show and kill. A populated cgroup still fails below.
            fresh = self.show(mode)
            if fresh.get("LoadState") == "not-found":
                return
            if fresh.get("ActiveState") in LIVE and fresh.get("InvocationID") != expected:
                raise ManagerError("A new invocation appeared during forced stop: " + mode.instance_id)
            if result.returncode and fresh.get("ActiveState") in LIVE:
                raise ManagerError(result.stderr.strip())
        self.run_user(["systemctl", "--user", "stop", mode.unit], timeout=30, check=False)

    def docker_state(self, mode):
        """Container summary for a docker mode; None when the container does not exist."""
        result = run(["docker", "inspect", mode.container], check=False)
        if result.returncode:
            if any(text in result.stderr.lower() for text in ("no such object", "no such container")):
                return None
            raise ManagerError("Cannot establish Docker ownership: " + mode.container)
        try:
            info = json.loads(result.stdout)[0]
        except (ValueError, IndexError) as error:
            raise ManagerError("Cannot parse docker inspect: " + mode.container) from error
        labels = info.get("Config", {}).get("Labels") or {}
        container_id = info.get("Id", "")
        if not re.fullmatch(r"[a-f0-9]{64}", container_id):
            raise ManagerError("Cannot establish Docker container identity: " + mode.container)
        return {"id": container_id, "running": bool(info.get("State", {}).get("Running")),
                "label_ok": labels.get("server_mgr.mode") == mode.id and (
                    mode.instance is None or labels.get("server_mgr.instance") == mode.instance_id),
                "invocation": labels.get("server_mgr.invocation"),
                "ports": [(item["HostIp"], int(item["HostPort"]))
                          for binding in (info.get("NetworkSettings", {}).get("Ports") or {}).values()
                          for item in (binding or [])],
                "cgroup": "/system.slice/docker-" + container_id + ".scope"}

    def docker_remove(self, container_id):
        return run(["docker", "rm", "-f", container_id], timeout=60, check=False)


class Controller:
    def __init__(self, root, backend=None):
        self.root = Path(root).resolve()
        try:
            self.machine = tomllib.loads((self.root / "machine.toml").read_text())
        except FileNotFoundError as error:
            raise ManagerError("Create machine.toml from examples/machine.toml and configure your storage/GPU UUIDs") from error
        self.state = self.root / ".runtime/controller"
        self.backend = backend or Systemd()
        self.operation = None
        self.worker_operation = None

    def modes(self):
        return [self.mode(p.parent.name, alias=False) for p in sorted((self.root / "modes").glob("*/mode.toml"))]

    def mode(self, value, alias=True):
        identifier = self.machine.get("aliases", {}).get(value, value) if alias else value
        try:
            mode = Mode(self.root, identifier)
            if mode.version == 1:
                mode.gpus = resolve_gpus(self.machine)
            return mode
        except FileNotFoundError as error:
            raise ManagerError("Unknown mode: " + str(value)) from error

    def select(self, mode, gpus=None, allocation=None, instance=None):
        name, uuids, settings = select_recipe(mode, self.machine, gpus, allocation)
        return mode.bind(self.root, self.machine, name, uuids, instance, settings)

    def recipe_list(self, mode=None):
        return [{"mode": item.id, "name": item.cfg.get("name", item.id),
                 "enabled": item.cfg.get("enabled", True),
                 "allocations": {name: list(gpus) for name, (gpus, _) in recipes(item, self.machine).items()}}
                for item in ([mode] if mode else self.modes())]

    def binding_path(self, instance_id):
        if not valid_instance_id(instance_id):
            raise ManagerError("Invalid instance ID")
        return self.state / "bindings" / (instance_id + ".json")

    def binding(self, instance_id):
        path = self.binding_path(instance_id)
        try:
            record = json.loads(path.read_text())
        except FileNotFoundError as error:
            raise ManagerError("Unknown instance: " + instance_id) from error
        context = record["context"]
        mode = Mode(self.root, context["mode"], cfg=context["mode_config"])
        mode.bind(self.root, context["machine_config"], context["allocation"], context["gpu_uuids"],
                  context["instance"], context["settings"])
        if mode.instance_id != instance_id or not mode.context:
            raise ManagerError("Invalid saved instance binding: " + instance_id)
        mode.ports = self.valid_ports(record["ports"])
        return mode

    def bindings(self):
        return ([mode for mode in self.modes() if mode.version == 1] +
                [self.binding(path.stem) for path in sorted((self.state / "bindings").glob("*.json"))])

    def select_instances(self, mode=None, gpus=None, instance=None):
        if mode and mode.context:
            return [mode]
        selected = set(resolve_gpus(self.machine, gpus)) if gpus is not None else None
        if instance is not None and not valid_instance_id(instance):
            raise ManagerError("Invalid instance selector")
        return [item for item in self.bindings() if (not mode or mode.id == item.id)
                and (instance is None or instance in (item.instance, item.instance_id))
                and (selected is None or selected.intersection(self.binding_gpus(item)))]

    def logfile(self, mode=None, gpus=None, instance=None):
        matches = self.select_instances(mode, gpus, instance)
        logs = [item.runtime / "server.log" for item in matches if (item.runtime / "server.log").is_file()]
        if len(logs) != 1:
            raise ManagerError("Specify an instance with exactly one server log")
        return logs[0]

    def configured_gpus(self):
        return resolve_gpus(self.machine)

    def binding_gpus(self, mode):
        return mode.gpus or self.configured_gpus()

    def registered(self, mode):
        for name in LINKS:
            path = mode.directory / (name + ".sh")
            if not path.is_symlink() or path.resolve() != self.root / "scripts/mode-entry.sh":
                raise ManagerError(f"Lifecycle entry must be shared symlink: {path}; use mgr register")
        if not mode.python.is_file() or not os.access(mode.python, os.X_OK):
            raise ManagerError("Mode interpreter missing; explicitly prepare first: " + str(mode.python))

    def register(self, mode):
        # Never overwrite an independent lifecycle script silently.
        for name in LINKS:
            path = mode.directory / (name + ".sh")
            if path.exists() and (not path.is_symlink() or path.resolve() != self.root / "scripts/mode-entry.sh"):
                raise ManagerError("Back up/remove the independent lifecycle script first: " + str(path))
        for name in LINKS:
            path = mode.directory / (name + ".sh")
            if not path.is_symlink():
                path.symlink_to("../../scripts/mode-entry.sh")
        self.registered(mode)
        return {"mode": mode.id, "registered": True, "shared_entry": "scripts/mode-entry.sh"}

    def note(self, stage, **details):
        if self.operation is None:
            return
        self.operation.update(stage=stage, updated_at=datetime.now(timezone.utc).isoformat(), **details)
        write_json(self.state / "operations" / (self.operation["operation_id"] + ".json"), self.operation)
        with (self.state / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(self.operation, ensure_ascii=False) + "\n")
        print(f"[{stage}] {details.get('mode', self.operation.get('target', ''))}", file=sys.stderr, flush=True)

    def inspect_reservations(self, keys):
        for key in set(keys):
            try:
                stream = (self.state / "locks" / (key + ".lock")).open()
            except FileNotFoundError:
                continue
            with stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ManagerError("Another lifecycle operation holds " + key) from error

    @contextmanager
    def reserve(self, keys, legacy=False):
        directory = self.state / "locks"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with ExitStack() as locks:
            if legacy:
                stream = locks.enter_context((self.state / "lock").open("a"))
                try:
                    fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ManagerError("Another lifecycle operation uses the legacy full-pool lock") from error
            # Nonblocking acquisition holds no partial reservation after a conflict.
            for key in sorted(set(keys)):
                stream = locks.enter_context((directory / (key + ".lock")).open("a"))
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise ManagerError("Another lifecycle operation holds " + key) from error
            yield

    @contextmanager
    def lock(self, action, target, gpus=None, instances=()):
        selected = self.configured_gpus() if gpus is None else gpus
        keys = ["gpu-" + uuid for uuid in selected] + ["instance-" + name for name in instances]
        with self.reserve(keys, legacy=True):
            self.operation = self.worker_operation or {
                "operation_id": uuid4().hex, "action": action, "target": target,
                "boot_id": boot_id(), "pid": os.getpid(), "pid_start": pid_identity(os.getpid()),
                "started_at": datetime.now(timezone.utc).isoformat()}
            self.operation["affected_gpu_uuids"] = list(selected)
            self.note("begin")
            try:
                yield
            except BaseException as error:
                self.note("failed", error=str(error) or type(error).__name__)
                raise
            else:
                if self.worker_operation is None:
                    self.note("complete")
            finally:
                self.operation = None

    def operations(self):
        from .operations import operation_records

        return operation_records(self.state)

    def operation_status(self):
        records = self.operations()
        return next((item for item in records if item["in_progress"]), records[0] if records else None)

    def ownership(self, mode, props, check_container=True):
        if props.get("LoadState") == "not-found":
            return
        if mode.container and check_container:
            state = self.backend.docker_state(mode)
            if state is not None and not state["label_ok"]:
                raise ManagerError("Foreign container uses the mode name; inspect without killing: " + mode.container)
        expected = f"path={mode.directory / 'launch.sh'} ;"
        shown_stop = parse_timespan(props.get("TimeoutStopUSec", ""))
        machine = mode.context["machine_config"] if mode.context else self.machine
        valid = (props.get("Id") == mode.unit and props.get("Transient") == "yes" and
                 props.get("KillMode") == "control-group" and props.get("Restart") == "no" and
                 shown_stop is not None and abs(shown_stop - machine["lifecycle"]["stop_timeout_seconds"]) < 0.5 and
                 expected in props.get("ExecStart", ""))
        group = props.get("ControlGroup", "")
        if group:
            valid = valid and group.endswith("/" + mode.unit) and f"/user@{os.getuid()}.service/" in group
        if mode.instance:
            valid = valid and f"argv[]={mode.directory / 'launch.sh'} --instance {mode.instance} ;" in props.get("ExecStart", "")
        if props.get("ActiveState") in LIVE:
            valid = valid and bool(group) and bool(props.get("InvocationID"))
        if not valid:
            raise ManagerError("Unit ownership/properties cannot be confirmed; inspect without killing: " + mode.unit)
        pid = int(props.get("MainPID", 0))
        if pid and pid_identity(pid) and not in_group(pid_group(pid), group):
            raise ManagerError("MainPID is outside its expected cgroup: " + mode.unit)

    def inventory(self, selected=None):
        names = self.backend.live_names() if selected is None else None
        pairs = [(mode, self.backend.show(mode)) for mode in (self.bindings() if selected is None else selected)]
        if names is not None:
            unknown = names - {mode.unit for mode, _ in pairs}
            if unknown:
                raise ManagerError("Unregistered server_mgr units; inspect without killing: " + ", ".join(sorted(unknown)))
        occupied = []
        for mode, props in pairs:
            active = props.get("ActiveState") in LIVE or not cgroup_empty(props.get("ControlGroup", ""))
            if active:
                self.ownership(mode, props, check_container=False)
            container = self.backend.docker_state(mode) if mode.container else None
            if container is not None and not container["label_ok"]:
                raise ManagerError("Foreign container uses the mode name; inspect without killing: " + mode.container)
            if active or container is not None:
                occupied.append((mode, {**props, "managed_container_id": container["id"] if container else None}))
        seen = set()
        for mode, _ in occupied:
            selected = self.binding_gpus(mode)
            if set(selected) - set(self.configured_gpus()):
                raise ManagerError("An occupied instance references a GPU outside machine.toml")
            if seen.intersection(selected):
                raise ManagerError("Managed instance GPU assignments overlap; inspect without killing")
            seen.update(selected)
        return occupied

    def devices(self, gpus=None):
        result = run(["nvidia-smi", "--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader,nounits"], timeout=15)
        found = {}
        unified = []
        for line in result.stdout.splitlines():
            uuid, used, total = [item.strip() for item in line.split(",")]
            entry = {"memory_used_mib": int(used) if used.isdigit() else None,
                     "memory_total_mib": int(total) if total.isdigit() else None}
            if entry["memory_used_mib"] is None or entry["memory_total_mib"] is None:
                unified.append(uuid)
            found[uuid] = entry
        required = self.configured_gpus() if gpus is None else tuple(gpus)
        if set(required) - found.keys():
            raise ManagerError("Required GPUs missing: " + str(set(required) - found.keys()))
        unified = set(unified).intersection(required)
        if unified:
            # Unified-memory devices (for example GB10) report [N/A] per-GPU accounting;
            # sum per-process allocations and take the capacity from machine configuration.
            apps = self.compute()
            for uuid in unified:
                found[uuid] = {"memory_used_mib": sum(app["used_mib"] or 0 for app in apps if app["gpu"] == uuid),
                               "memory_total_mib": self.machine["gpu"].get("memory_total_mib"),
                               "memory_source": "compute-apps"}
        return {uuid: found[uuid] for uuid in required}

    def compute(self):
        result = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader,nounits"], timeout=15)
        found = []
        for line in result.stdout.splitlines():
            parts = [item.strip() for item in line.split(",", 3)]
            if len(parts) == 4 and parts[0] in self.machine["gpu"]["uuids"]:
                pid = int(parts[1])
                found.append({"gpu": parts[0], "pid": pid, "used_mib": int(parts[2]) if parts[2].isdigit() else None,
                              "name": parts[3], "cgroup": pid_group(pid)})
        return found

    def machine_check(self, mode):
        machine = mode.context["machine_config"] if mode.context else self.machine
        storage = machine["storage"]
        mounted = run(["findmnt", "-rn", "-M", storage["mountpoint"], "-o", "UUID"], timeout=10).stdout.strip()
        if mounted != storage["filesystem_uuid"]:
            raise ManagerError(f"Wrong model mount UUID: {mounted!r}")
        self.devices(self.binding_gpus(mode))

    def adapter(self, mode, action):
        timeout = mode.control.get("probe_timeout_seconds", 35)
        if action == "check":
            timeout = mode.control.get("check_timeout_seconds", 300)
        elif action == "ports":
            timeout = 30
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("SERVER_MGR_LAUNCH_TOKEN", None)
        env.pop("SERVER_MGR_INSTANCE_CONTEXT", None)
        mode.hook_environment(env)
        if action in {"check", "ports", "probe"}:
            env["CUDA_VISIBLE_DEVICES"] = ""
        result = run([str(mode.python), "-B", str(self.root / "scripts/adapter-runner.py"),
                      str(mode.directory), mode.adapter, action], timeout=timeout, env=env, cwd=mode.directory)
        try:
            value = json.loads(result.stdout)
        except ValueError as error:
            raise ManagerError("Adapter must emit one JSON object: " + mode.id) from error
        if not isinstance(value, dict):
            raise ManagerError("Invalid adapter response: " + mode.id)
        return value

    def check(self, mode):
        self.registered(mode)
        if not mode.cfg.get("enabled", True):
            raise ManagerError("Mode is disabled: " + mode.id)
        self.machine_check(mode)
        result = self.adapter(mode, "check")
        ports = self.valid_ports(result["listen_ports"])
        return {**mode.identity(), "check_passed": True, "listen_ports": ports, "details": result}

    def valid_ports(self, ports):
        result = []
        for host, port in ports:
            if host == "localhost":
                host = "127.0.0.1"
            if not isinstance(host, str) or str(ipaddress.IPv4Address(host)) != host:
                raise ManagerError("A declared TCP listener must use an IPv4 address")
            if type(port) is not int or not 1 <= port <= 65535:
                raise ManagerError("A declared TCP listener must use a port from 1 to 65535")
            if any(self.ports_overlap((host, port), other) for other in result):
                raise ManagerError("Recipe declares conflicting TCP listeners: " + str(port))
            result.append((host, port))
        return result

    @staticmethod
    def ports_overlap(first, second):
        return first[1] == second[1] and (first[0] == second[0] or "0.0.0.0" in (first[0], second[0]))

    def listen_ports(self, mode):
        return mode.ports if mode.ports is not None else self.valid_ports(self.adapter(mode, "ports")["listen_ports"])

    def managed_groups(self, live):
        """All cgroups legitimately holding GPU work for the identified live modes."""
        groups = [props.get("ControlGroup", "") for _, props in live]
        for mode, props in live:
            if mode.container and props.get("ActiveState") in LIVE:
                state = self.backend.docker_state(mode)
                if state is not None:
                    if not state["label_ok"]:
                        raise ManagerError("Foreign container uses the mode name; inspect without killing: " + mode.container)
                    if state["running"]:
                        groups.append(state["cgroup"])
        return groups

    def preflight_ports(self, ports, victims=None, retained=()):
        # Only listeners from invocations selected to stop qualify for reuse.
        victims = self.inventory() if victims is None else victims
        for mode, _ in retained:
            for port in self.listen_ports(mode):
                if any(self.ports_overlap(port, target) for target in ports):
                    raise ManagerError(f"Target port reserved by retained instance {mode.instance_id}: {port[0]}:{port[1]}")
        allowed_inodes = set()
        allowed_ports = set()
        for mode, props in victims:
            if mode.container:
                state = self.backend.docker_state(mode)
                if state is not None and state["label_ok"] and state["running"]:
                    allowed_ports.update(state["ports"])
                    container_group = state["cgroup"]
                else:
                    container_group = ""
            else:
                container_group = ""
            pids = set(cgroup_pids(props.get("ControlGroup", ""))) | set(cgroup_pids(container_group))
            for pid in pids:
                try:
                    for fd in Path(f"/proc/{pid}/fd").iterdir():
                        try:
                            target = os.readlink(fd)
                            if target.startswith("socket:["):
                                allowed_inodes.add(target[8:-1])
                        except (FileNotFoundError, PermissionError):
                            pass
                except (FileNotFoundError, PermissionError):
                    pass
        for host, port in ports:
            declared = ((host, port) in allowed_ports or ("0.0.0.0", port) in allowed_ports
                        or ("::", port) in allowed_ports)
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                try:
                    probe.bind((host, port))
                except OSError as error:
                    if declared:
                        continue
                    listeners = set()
                    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
                        for line in Path(table).read_text().splitlines()[1:]:
                            columns = line.split()
                            if columns[3] == "0A" and int(columns[1].split(":")[1], 16) == port:
                                listeners.add(columns[9])
                    if not listeners or not listeners.issubset(allowed_inodes):
                        raise ManagerError(f"Target port unavailable before stopping old mode: {host}:{port}: {error}") from error

    def status_one(self, mode, probe=True):
        props = self.backend.show(mode)
        report = {**mode.identity(), "unit": mode.unit, "systemd": props,
                  "state": "stopped", "healthy": False, "accepting_requests": False, "busy": False}
        if mode.container:
            state = self.backend.docker_state(mode)
            if state is not None:
                report["container"] = {"running": state["running"], "cgroup": state["cgroup"], "id": state["id"][:12]}
        if props.get("ActiveState") in LIVE:
            try:
                self.ownership(mode, props)
            except ManagerError as error:
                report.update(state="conflict", error=str(error))
                return report
            if props.get("ActiveState") == "deactivating":
                report["state"] = "stopping"
            elif probe:
                try:
                    result = self.adapter(mode, "probe")
                    fresh = self.backend.show(mode)
                    if fresh.get("InvocationID") != props.get("InvocationID") or fresh.get("ActiveState") not in {"active", "activating"}:
                        raise ManagerError("Unit changed while probing")
                    healthy = result.get("healthy") is True
                    report.update(healthy=healthy, accepting_requests=result.get("accepting_requests") is True,
                                  busy=result.get("busy") is True, probe=result,
                                  state=("busy" if result.get("busy") else "ready") if healthy else "unready")
                except (ManagerError, OSError, subprocess.SubprocessError) as error:
                    loading = any(item["in_progress"] and item.get("target") == mode.instance_id
                                  and item.get("stage") in {"starting", "loading"} for item in self.operations())
                    report.update(state="loading" if loading else "unready", error=str(error)[-2000:])
            else:
                report["state"] = "running"
        elif props.get("ActiveState") == "failed":
            report["state"] = "failed"
        elif not cgroup_empty(props.get("ControlGroup", "")):
            report["state"] = "conflict"
        if mode.container and report.get("container", {}).get("running") and props.get("ActiveState") not in LIVE:
            report.update(state="conflict", error="Container outlives its unit: " + mode.container)
        return report

    def status(self, mode=None, gpus=None, instance=None):
        names = self.backend.live_names()
        modes = self.bindings()
        selected = self.select_instances(mode, gpus, instance) if (mode or gpus is not None or instance) else modes
        reports = [self.status_one(item) for item in selected]
        active = [item for item in reports if item["systemd"].get("ActiveState") in LIVE]
        considered = {item.id for item in selected}
        unbound = [] if (gpus is not None or instance) else [
            {**item.identity(), "unit": None, "systemd": {}, "state": "stopped", "healthy": False,
             "accepting_requests": False, "busy": False}
            for item in self.modes() if item.id not in considered and (mode is None or mode.id == item.id)]
        processes = self.compute()
        conflicts = []
        unknown = names - {item.unit for item in modes}
        if unknown:
            conflicts.append("unregistered units: " + ", ".join(sorted(unknown)))
        devices = self.devices()
        try:
            live = self.inventory()
            self.assert_no_unknown_compute(live, processes=processes)
        except ManagerError as error:
            conflicts.append(str(error))
            live = []
        self.annotate_gpus(devices, live)
        operations = self.operations()
        return {"modes": reports + unbound, "instances": reports, "operations": operations, "conflicts": conflicts,
                "operation": next((op for op in operations if op["in_progress"]), operations[0] if operations else None),
                "current_mode": active[0]["mode"] if len(active) == 1 else None,
                "gpus": devices, "compute_processes": processes}

    def annotate_gpus(self, devices, live):
        for uuid, device in devices.items():
            device["aliases"] = sorted(name for name, value in self.machine["gpu"].get("aliases", {}).items()
                                       if uuid == value)
            device["instances"] = [mode.identity() for mode, _ in live if uuid in self.binding_gpus(mode)]
        return devices

    def gpu_status(self, gpus=None):
        selected = resolve_gpus(self.machine, gpus)
        live = self.inventory()
        return self.annotate_gpus(self.devices(selected), live)

    def assert_no_unknown_compute(self, live, gpus=None, processes=None):
        selected = set(self.configured_gpus() if gpus is None else gpus)
        groups = {gpu: self.managed_groups([(mode, props) for mode, props in live
                                            if gpu in self.binding_gpus(mode)]) for gpu in selected}
        processes = self.compute() if processes is None else processes
        conflicts = [item for item in processes if item["gpu"] in selected and not any(
            in_group(item["cgroup"], group) for group in groups[item["gpu"]])]
        if conflicts:
            raise ManagerError("Unmanaged GPU compute processes; no processes stopped: " + json.dumps(conflicts))

    def wait_idle(self, gpus=None):
        selected = self.configured_gpus() if gpus is None else tuple(gpus)
        deadline = time.monotonic() + self.machine["gpu"]["release_timeout_seconds"]
        while True:
            processes = [item for item in self.compute() if item["gpu"] in selected]
            devices = self.devices(selected)
            if not processes and all(gpu["memory_used_mib"] <= self.machine["gpu"]["released_memory_max_mib"] for gpu in devices.values()):
                return {"compute_processes": [], "gpus": devices}
            if time.monotonic() >= deadline:
                raise ManagerError("GPU release not confirmed; no next mode started: " + json.dumps({"processes": processes, "gpus": devices}))
            time.sleep(0.5)

    def stop_observed(self, mode, props, force=False):
        if mode.container:
            return self.stop_one(mode, force=force, expected=props.get("InvocationID"),
                                 expected_container_id=props.get("managed_container_id") or "")
        if force:
            return self.stop_one(mode, force=True, expected=props.get("InvocationID"))
        return self.stop_one(mode, expected=props.get("InvocationID"))

    def stop_one(self, mode, force=False, expected=None, expected_container_invocation=None,
                 expected_container_id=None):
        props = self.backend.show(mode)
        container = self.backend.docker_state(mode) if mode.container else None
        if container is not None and not container["label_ok"]:
            raise ManagerError("Foreign container uses the mode name; inspect without killing: " + mode.container)
        known_container_id = container["id"] if container else ""
        if expected_container_id is not None and container and known_container_id != expected_container_id:
            raise ManagerError("Container identity changed; inspect without killing: " + mode.container)
        if container and expected_container_invocation and container.get("invocation") != expected_container_invocation:
            raise ManagerError("Container invocation does not match startup attempt; inspect without killing")
        unit_stopped = props.get("LoadState") == "not-found" or (props.get("ActiveState") not in LIVE and cgroup_empty(props.get("ControlGroup", "")))
        if unit_stopped and container is None:
            return {"mode": mode.id, "stopped": True, "already_stopped": True}
        if not unit_stopped:
            self.ownership(mode, props, check_container=False)
            if expected and props.get("InvocationID") != expected:
                raise ManagerError("Unit invocation changed; refusing to stop: " + mode.id)
        group = props.get("ControlGroup", "")
        identities = {pid: pid_identity(pid) for pid in cgroup_pids(group)}
        if container and container["running"]:
            identities.update({pid: pid_identity(pid) for pid in cgroup_pids(container["cgroup"])})
        self.note("force-stopping" if force else "stopping", mode=mode.id)
        if not unit_stopped:
            self.backend.stop(mode, force, props.get("InvocationID"))
        if mode.container:
            # The container's processes live in a system.slice docker scope, outside the
            # user unit cgroup; remove the labeled container and verify below like any worker.
            if container:
                self.backend.docker_remove(container["id"])
        deadline = time.monotonic() + self.machine["gpu"]["release_timeout_seconds"]
        while True:
            fresh = self.backend.show(mode)
            if fresh.get("ActiveState") in LIVE and fresh.get("InvocationID") != props.get("InvocationID"):
                raise ManagerError("A new invocation appeared during cleanup; inspect without killing")
            same_pids = [pid for pid, identity in identities.items() if identity and pid_identity(pid) == identity]
            gpu_pids = [item for item in self.compute() if item["pid"] in identities or in_group(item["cgroup"], group)
                        or (container is not None and in_group(item["cgroup"], container["cgroup"]))]
            container_gone = self.backend.docker_state(mode) is None if mode.container else True
            if fresh.get("ActiveState") not in LIVE and cgroup_empty(group) and not same_pids and not gpu_pids and container_gone:
                break
            if time.monotonic() >= deadline:
                raise ManagerError("Owned processes have not exited: " + json.dumps(
                    {"pids": same_pids, "gpu": gpu_pids, "container": mode.container if not container_gone else None}))
            time.sleep(0.5)
        proof = {**mode.identity(), "stopped": True, "forced": force, "boot_id": boot_id(),
                 "invocation_id": props.get("InvocationID"), "cgroup": group, "cgroup_empty": True,
                 "process_identities": identities, "result": fresh.get("Result"),
                 "exit_status": fresh.get("ExecMainStatus")}
        if mode.container:
            proof["container_removed"] = True
        write_json(mode.runtime / "last-stop.json", proof)
        return proof

    def topology(self, mode, live):
        target = set(self.binding_gpus(mode))
        victims, retained = [], []
        for old, props in live:
            overlap = target.intersection(self.binding_gpus(old))
            if old.instance_id == mode.instance_id and set(self.binding_gpus(old)) != target:
                raise ManagerError("Instance name is already bound to a different GPU set: " + mode.instance_id)
            (victims if overlap else retained).append((old, props))
        affected = target.union(*(self.binding_gpus(old) for old, _ in victims))
        return victims, retained, tuple(sorted(affected))

    def switch_state(self, mode, live, restart):
        victims, retained, affected = self.topology(mode, live)
        self.assert_no_unknown_compute(live, affected)
        unchanged = None
        for old, props in victims:
            same_config = old.context == mode.context
            if not restart and old.instance_id == mode.instance_id and same_config and props.get("ActiveState") in LIVE:
                current = self.status_one(old)
                if current["healthy"]:
                    unchanged = current
        return victims, retained, affected, unchanged

    def switch_fingerprint(self, mode, victims, affected, ports, restart):
        old = [{"identity": item.identity(), "ports": item.ports, "invocation": props.get("InvocationID"),
                "state": props.get("ActiveState"), "cgroup": props.get("ControlGroup"),
                "container_id": props.get("managed_container_id")}
               for item, props in victims]
        adapter = mode.directory / mode.adapter
        adapter_digest = sha256(adapter.read_bytes()).hexdigest() if adapter.is_file() else None
        return fingerprint({"target": mode.identity(), "config": mode.cfg, "machine": self.machine,
                            "adapter_digest": adapter_digest,
                            "occupants": old, "ports": ports, "affected": affected, "restart": restart})

    def plan(self, mode, restart=False):
        if mode.version == 2 and mode.context is None:
            mode = self.select(mode)
        report = {"target": mode.identity(), "victims": [], "affected_gpu_uuids": [],
                  "listen_ports": [], "conflicts": [], "preflight": {"passed": False}, "fingerprint": None}
        kind = "inventory"
        try:
            live = self.inventory()
            victims, retained, affected = self.topology(mode, live)
            report["affected_gpu_uuids"] = list(affected)
            report["victims"] = [item.identity() for item, _ in victims]
            kind = "reservation"
            self.inspect_reservations("gpu-" + gpu for gpu in affected)
            kind = "gpu_conflict"
            victims, retained, affected, unchanged = self.switch_state(mode, live, restart)
            report["victims"] = [] if unchanged else [item.identity() for item, _ in victims]
            kind = "preflight"
            check = None if unchanged else self.check(mode)
            ports = self.listen_ports(victims[0][0]) if unchanged else check["listen_ports"]
            report["listen_ports"] = ports
            report["fingerprint"] = self.switch_fingerprint(mode, victims, affected, ports, restart)
            if not unchanged:
                kind = "port_conflict"
                self.inspect_reservations("tcp-" + str(port) for _, port in ports)
                self.preflight_ports(ports, victims, retained)
            report.update(preflight={"passed": True, "unchanged": bool(unchanged)})
        except (ManagerError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            if isinstance(error, UserBusUnavailable):
                kind = "user_bus_unavailable"
            report["conflicts"].append({"kind": kind, "message": str(error)})
        return report

    def switch(self, mode, restart=False, plan_fingerprint=None):
        if mode.version == 2 and mode.context is None:
            mode = self.select(mode)
        observed = self.inventory()
        initial_victims, _, affected = self.topology(mode, observed)
        instances = {mode.instance_id, *(item.instance_id for item, _ in initial_victims)}
        with self.lock("restart" if restart else "switch", mode.instance_id, affected, instances):
            live = self.inventory()
            victims, _, actual, unchanged = self.switch_state(mode, live, restart)
            if actual != affected or {item.instance_id for item, _ in victims} - instances:
                raise ManagerError("GPU assignments changed while reserving them; plan again")
            if unchanged and plan_fingerprint is None:
                return {"unchanged": True, **unchanged}
            self.note("checking", mode=mode.id)
            before_check = self.switch_fingerprint(mode, victims, affected, [], restart)
            check = None if unchanged else self.check(mode)
            ports = self.listen_ports(victims[0][0]) if unchanged else check["listen_ports"]
            with self.reserve("tcp-" + str(port) for _, port in ports):
                if self.switch_fingerprint(mode, victims, affected, [], restart) != before_check:
                    raise ManagerError("Adapter changed during preflight; plan again")
                self.preflight_and_switch_guard(mode, victims, affected, ports, restart, plan_fingerprint, unchanged)
                if unchanged:
                    return {"unchanged": True, **unchanged}
                for old, props in victims:
                    self.stop_observed(old, props)
                self.note("releasing", mode=mode.id)
                self.wait_idle(affected)
                return self.start_one(mode, ports)

    def preflight_and_switch_guard(self, mode, victims, affected, ports, restart, expected, unchanged):
        # A non-overlapping operation can publish a binding during a slow adapter check.
        live = self.inventory()
        current, retained, actual = self.topology(mode, live)
        before = self.switch_fingerprint(mode, victims, affected, ports, restart)
        after = self.switch_fingerprint(mode, current, actual, ports, restart)
        if before != after or (expected is not None and expected != after):
            raise ManagerError("Switch plan no longer matches current state; plan again")
        self.assert_no_unknown_compute(live, actual)
        if not unchanged:
            self.preflight_ports(ports, current, retained)
            if self.valid_ports(self.adapter(mode, "ports")["listen_ports"]) != ports:
                raise ManagerError("Adapter listener declarations changed during preflight")

    def start_one(self, mode, ports):
        nonce = secrets.token_hex(32)
        attempt = "server_mgr instance " + mode.instance_id + " attempt " + uuid4().hex
        grant = self.state / "grants" / (mode.instance_id + ".json")
        if mode.context:
            mode.ports = ports
            write_json(self.binding_path(mode.instance_id), {"context": mode.context, "ports": ports})
        write_json(grant, {"boot_id": boot_id(), "token": nonce, "attempt": attempt,
                           "pid": os.getpid(), "pid_start": pid_identity(os.getpid()), "ports": ports})
        self.note("starting", mode=mode.id)
        try:
            self.backend.start(mode, nonce, self.machine["lifecycle"]["stop_timeout_seconds"], attempt)
            deadline = time.monotonic() + mode.control.get("startup_timeout_seconds", 900)
            announced = time.monotonic()
            current = {}
            while time.monotonic() < deadline:
                props = self.backend.show(mode)
                if props.get("Description") != attempt or props.get("ActiveState") not in {"active", "activating"}:
                    raise ManagerError("Attempted unit exited before readiness")
                current = self.status_one(mode)
                if current["healthy"]:
                    status = current.get("systemd", props)
                    if status.get("InvocationID") != props.get("InvocationID") or status.get("Description") != attempt:
                        raise ManagerError("Unit invocation changed before readiness")
                    self.note("ready", mode=mode.id, invocation_id=props.get("InvocationID"))
                    return {"unchanged": False, **current}
                if time.monotonic() - announced >= 25:
                    self.note("loading", mode=mode.id)
                    announced = time.monotonic()
                time.sleep(2)
            raise ManagerError("Startup timed out: " + current.get("error", mode.id))
        except BaseException as error:
            try:
                snapshot = self.backend.show(mode)
                self.note("startup-failed", mode=mode.id, error=str(error) or type(error).__name__,
                          unit_snapshot=snapshot)
                if snapshot.get("Description") == attempt:
                    self.ownership(mode, snapshot)
                    invocation = snapshot.get("InvocationID")
                    if mode.version == 2 and mode.container:
                        self.stop_one(mode, force=True, expected=invocation, expected_container_invocation=invocation)
                    else:
                        self.stop_one(mode, force=True, expected=invocation)
                    self.wait_idle(self.binding_gpus(mode))
            except BaseException as cleanup:
                raise ManagerError(f"Startup failed: {error}; cleanup also failed: {cleanup}") from cleanup
            raise
        finally:
            grant.unlink(missing_ok=True)

    def stop(self, mode=None, force=False, *, gpus=None, instance=None, all_instances=False):
        scoped = mode is not None or gpus is not None or instance is not None
        if all_instances and scoped:
            raise ManagerError("--all cannot be combined with instance filters")
        selected = self.select_instances(mode, gpus, instance)
        selected_ids = {item.instance_id for item in selected}
        occupied = self.inventory(selected if scoped else None)
        if len(occupied) > 1 and gpus is None and not all_instances:
            raise ManagerError("Multiple instances match; select an instance or use --all")
        if not occupied and not (all_instances or scoped):
            return {"stopped": True, "already_stopped": True}
        affected = set(self.configured_gpus()) if all_instances else set()
        if gpus is not None:
            affected.update(resolve_gpus(self.machine, gpus))
        for item, _ in occupied:
            affected.update(self.binding_gpus(item))
        ids = {item.instance_id for item, _ in occupied}
        if not ids:
            ids = selected_ids
            for item in selected:
                affected.update(self.binding_gpus(item))
            if instance:
                ids.add(mode.id + "--" + instance if mode and "--" not in instance else instance)
        target = next(iter(ids)) if len(ids) == 1 else ("all" if all_instances else "selected-gpus")
        with self.lock("force-stop" if force else "stop", target, sorted(affected), ids):
            candidates = self.select_instances(mode, gpus, instance) if scoped else None
            current = self.inventory(candidates)
            def proof(items):
                return [(item.instance_id, props.get("InvocationID"), props.get("managed_container_id"))
                        for item, props in items]
            if proof(current) != proof(occupied):
                raise ManagerError("Instance state changed while reserving the stop; retry")
            if not current:
                return {"stopped": True, "already_stopped": True}
            results = [self.stop_observed(item, props, force) for item, props in current]
            release = self.wait_idle(sorted(set().union(*(self.binding_gpus(item) for item, _ in current))))
            if len(results) == 1:
                return {**results[0], "resource_release": release}
            return {"stopped": True, "instances": results, "resource_release": release}

    def internal_run(self, mode, instance=None):
        if instance:
            if not valid_name(instance):
                raise ManagerError("Invalid instance name")
            mode = self.binding(mode.id + "--" + instance)
        elif mode.version != 1:
            raise ManagerError("Missing instance for version 2 launch")
        self.registered(mode)
        props = self.backend.show(mode)
        self.ownership(mode, props)
        if mode.container and self.backend.docker_state(mode) is not None:
            raise ManagerError("Stale container exists for this mode; use mgr stop first: " + mode.container)
        own_group = pid_group(os.getpid())
        if not in_group(own_group, props.get("ControlGroup", "")) or not own_group.endswith("/" + mode.unit):
            raise ManagerError("launch.sh is internal; use start.sh or mgr switch")
        grant = self.state / "grants" / (mode.instance_id + ".json")
        try:
            value = json.loads(grant.read_text())
        except FileNotFoundError as error:
            raise ManagerError("No controller launch grant; use start.sh or mgr switch") from error
        token = os.environ.pop("SERVER_MGR_LAUNCH_TOKEN", "")
        if (value.get("boot_id") != boot_id() or not token
                or not secrets.compare_digest(token, value.get("token", ""))
                or props.get("Description") != value.get("attempt")
                or not value.get("pid_start") or pid_identity(value.get("pid")) != value["pid_start"]):
            raise ManagerError("Invalid controller launch grant")
        grant.unlink()
        live = self.inventory()
        selected = self.binding_gpus(mode)
        if any(other.instance_id != mode.instance_id and set(selected).intersection(self.binding_gpus(other))
               for other, _ in live):
            raise ManagerError("Another instance owns the selected GPUs")
        self.machine_check(mode)
        if any(item["gpu"] in selected for item in self.compute()):
            raise ManagerError("GPU processes appeared before exec; inspect without killing")
        argv = [str(mode.python), "-B", str(self.root / "scripts/adapter-runner.py"),
                str(mode.directory), mode.adapter, "run"]
        env = mode.hook_environment(dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        env["SERVER_MGR_LISTEN_PORTS"] = json.dumps(value["ports"])
        os.execve(argv[0], argv, env)
