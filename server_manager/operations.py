"""Persistent operation receipts and a detached, one-shot lifecycle worker."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Thread
from uuid import uuid4

from .allocation import fingerprint
from .core import Controller, ManagerError, USER_BUS_VARIABLES, UserBusUnavailable
from .core import boot_id, pid_identity, user_bus_environment, write_json

TERMINAL = {"complete", "failed", "interrupted"}


def read_record(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return None


def observed(record):
    record = dict(record)
    stage = record.get("stage")
    alive = bool(record.get("pid_start")) and record.get("boot_id") == boot_id() and (
        pid_identity(record.get("pid")) == record["pid_start"])
    record["in_progress"] = stage not in TERMINAL and alive
    if stage not in TERMINAL and not alive:
        record["last_stage"] = stage
        record["stage"] = "interrupted"
    return record


def operation_records(state):
    records = [observed(item) for path in (state / "operations").glob("*.json")
               if (item := read_record(path)) is not None]
    legacy = read_record(state / "operation.json")
    if legacy is not None:
        records.append(observed(legacy))
    return sorted(records, key=lambda item: item.get("started_at", ""), reverse=True)


def operation_record(state, operation_id):
    if not re.fullmatch(r"[a-f0-9]{32}", operation_id):
        raise ManagerError("Invalid operation ID")
    record = read_record(state / "operations" / (operation_id + ".json"))
    if record is None:
        raise ManagerError("Unknown operation ID")
    return observed(record)


def worker_lock(state, key):
    path = state / "requests" / (key + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX)
    except BaseException:
        stream.close()
        raise
    return stream


def submit(controller, action, key, request):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", key):
        raise ManagerError("Idempotency key must contain 1 to 128 letters, digits, dots, colons, underscores or hyphens")
    key_digest = fingerprint(key)
    signature = fingerprint({"action": action, "arguments": request})
    with worker_lock(controller.state, key_digest):
        index = controller.state / "requests" / (key_digest + ".json")
        previous = read_record(index)
        if previous is not None:
            if previous["signature"] != signature:
                raise ManagerError("Idempotency key already identifies a different operation")
            return operation_record(controller.state, previous["operation_id"])
        operation_id = uuid4().hex
        path = controller.state / "operations" / (operation_id + ".json")
        record = {"operation_id": operation_id, "action": action, "request": request,
                  "target": request.get("mode") or request.get("instance") or "current",
                  "stage": "queued", "boot_id": boot_id(), "started_at": datetime.now(timezone.utc).isoformat(),
                  "pid": os.getpid(), "pid_start": pid_identity(os.getpid())}
        write_json(path, record)
        write_json(index, {"operation_id": operation_id, "signature": signature})
        argv = [sys.executable, "-B", "-c", "from server_manager.operations import worker; worker()",
                str(controller.root), operation_id, key_digest]
        # The SDK session and server can exit immediately after receiving this receipt.
        env = user_bus_environment({name: os.environ[name] for name in
                                    ("PATH", "HOME", "LANG", "LC_ALL", *USER_BUS_VARIABLES)
                                    if name in os.environ})
        try:
            child = subprocess.Popen(argv, cwd=Path(__file__).resolve().parent.parent, env=env,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError as error:
            record.update(stage="failed", error=str(error))
        else:
            record.update(pid=child.pid, pid_start=pid_identity(child.pid))
            Thread(target=child.wait, daemon=True).start()
        write_json(path, record)
        return observed(record)


def worker():
    root, operation_id, key_digest = sys.argv[1:]
    controller = Controller(root)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with worker_lock(controller.state, key_digest):
        path = controller.state / "operations" / (operation_id + ".json")
        record = read_record(path)
        if not record or record.get("stage") != "queued" or record.get("pid") != os.getpid() or (
                not observed(record)["in_progress"]):
            return
        controller.operation = record
        controller.note("dispatching")
        controller.worker_operation = record
    try:
        args = record["request"]
        mode = controller.mode(args["mode"]) if args.get("mode") else None
        if record["action"] in {"switch", "restart"}:
            target = controller.select(mode, gpus=args.get("gpus"), allocation=args.get("allocation"),
                                       instance=args.get("instance"))
            record["target"] = target.instance_id
            result = controller.switch(target, restart=record["action"] == "restart",
                                       plan_fingerprint=args.get("plan_fingerprint"))
        elif record["action"] in {"stop", "force-stop"}:
            result = controller.stop(mode, force=record["action"] == "force-stop",
                                     gpus=args.get("gpus"), instance=args.get("instance"),
                                     all_instances=args.get("all_instances", False))
        else:
            raise ManagerError("Unknown lifecycle action")
        controller.operation = record
        controller.note("complete", result=result)
    except BaseException as error:
        controller.operation = record
        details = {"error": str(error) or type(error).__name__}
        if isinstance(error, UserBusUnavailable):
            details["error_code"] = "user_bus_unavailable"
        controller.note("failed", **details)
    finally:
        controller.operation = None
