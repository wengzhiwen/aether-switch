import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys

from .core import Controller, ManagerError
from .operations import operation_record


def main():
    parser = argparse.ArgumentParser(prog="mgr", description="AetherSwitch GPU instance orchestration")
    parser.add_argument("action", choices=("list", "gpus", "status", "check", "plan", "switch", "start", "restart",
                                           "stop", "force-stop", "logs", "operations", "operation", "register", "_run"))
    parser.add_argument("mode", nargs="?", help="Mode ID, mode alias or operation ID (operation only)")
    parser.add_argument("--gpus", help="Comma-separated GPU aliases or UUIDs")
    parser.add_argument("--allocation", help="Named allocation from mode.toml")
    parser.add_argument("--instance", help="Instance name or full instance ID (read/stop actions)")
    parser.add_argument("--all", action="store_true", help="Explicitly stop all instances")
    parser.add_argument("--plan-fingerprint", help="Require the state fingerprint produced by mgr plan")
    parser.add_argument("--restart", action="store_true", help="Plan an explicit restart")
    parser.add_argument("--json", action="store_true", help="Machine-readable output")
    parser.add_argument("--follow", "-f", action="store_true", help="Follow logs")
    args = parser.parse_args()
    if args.action in {"check", "plan", "switch", "start", "restart", "register", "_run", "operation"} and not args.mode:
        parser.error("this action requires a mode or operation ID")
    if args.all and args.action not in {"stop", "force-stop"}:
        parser.error("--all is for stop or force-stop")
    if args.restart and args.action != "plan":
        parser.error("--restart is for plan; use mgr restart to execute")
    if args.plan_fingerprint and args.action not in {"switch", "start", "restart"}:
        parser.error("--plan-fingerprint is for switch or restart")
    if args.allocation and args.action not in {"check", "plan", "switch", "start", "restart"}:
        parser.error("--allocation is for check, plan, switch or restart")
    if args.gpus and args.action not in {"list", "gpus", "status", "check", "plan", "switch", "start", "restart",
                                         "stop", "force-stop", "logs"}:
        parser.error("--gpus is unavailable for this action")
    if args.instance and args.action in {"list", "gpus", "register", "operations", "operation"}:
        parser.error("--instance is unavailable for this action")
    if args.mode and args.action in {"gpus", "operations"}:
        parser.error("this action takes no mode")

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    gpus = [name.strip() for name in args.gpus.split(",")] if args.gpus is not None else None
    try:
        controller = Controller(Path(__file__).resolve().parent.parent)
        mode = controller.mode(args.mode) if args.mode and args.action != "operation" else None
        if args.action == "list":
            result = controller.recipe_list(mode)
            if gpus:
                from .allocation import resolve_gpus
                selected = set(resolve_gpus(controller.machine, gpus))
                result = [item for item in result if any(set(uuids) == selected for uuids in item["allocations"].values())]
        elif args.action == "gpus":
            result = controller.gpu_status(gpus)
        elif args.action == "operations":
            result = controller.operations()
        elif args.action == "operation":
            result = operation_record(controller.state, args.mode)
        elif args.action == "status":
            result = controller.status(mode, gpus, args.instance)
            if not args.json:
                for item in result["modes"]:
                    print(f"{item.get('instance_id', item['mode'])}: {item['state']}")
                    if item.get("error"):
                        print("  " + item["error"].replace("\n", " "))
                for conflict in result["conflicts"]:
                    print("conflict: " + conflict)
                for op in result["operations"]:
                    if op["in_progress"]:
                        print(f"operation: {op['action']} {op['target']} / {op['stage']}")
                return
        elif args.action in {"switch", "start", "restart", "check", "plan"}:
            target = controller.select(mode, gpus, args.allocation, args.instance)
            if args.action == "check":
                plan = controller.plan(target, restart=True)
                if not plan["preflight"]["passed"]:
                    raise ManagerError("\n".join(item["message"] for item in plan["conflicts"]))
                result = {"check_passed": True, **plan}
            elif args.action == "plan":
                result = controller.plan(target, restart=args.restart)
            else:
                result = controller.switch(target, restart=args.action == "restart",
                                           plan_fingerprint=args.plan_fingerprint)
        elif args.action in {"stop", "force-stop"}:
            result = controller.stop(mode, force=args.action == "force-stop", gpus=gpus,
                                     instance=args.instance, all_instances=args.all)
        elif args.action == "register":
            with controller.lock("register", mode.id):
                result = controller.register(mode)
        elif args.action == "_run":
            controller.internal_run(mode, args.instance)
            return
        elif args.action == "logs":
            logfile = controller.logfile(mode, gpus, args.instance)
            subprocess.run(["tail", "-n", "80", *(["-F"] if args.follow else []), str(logfile)], check=True)
            return

        if args.json or args.action not in {"switch", "start", "restart", "stop", "force-stop"}:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.action in {"switch", "start", "restart"}:
            print(f"{result['instance_id']}: {result['state']}" + (" (unchanged)" if result.get("unchanged") else ""))
        else:
            print(f"{result.get('instance_id', 'machine')}: stopped")
    except KeyboardInterrupt:
        print("Interrupted; inspect mgr status. Logs and completed cleanup are preserved.", file=sys.stderr)
        sys.exit(130)
    except (ManagerError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
