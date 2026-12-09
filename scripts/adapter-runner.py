"""Shared adapter protocol runner, executed ONLY with the selected mode's Python."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys


def check_ports(ports):
    for host, port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, int(port)))


def validate_container(argv, context):
    # The version 2 Docker contract grants exactly one named, foreground container.
    if Path(argv[0]).name != "docker" or argv[1] != "run":
        raise ValueError("Docker hook must return a foreground docker run command")
    options = argv[2:]
    canonical = []
    positions = set()
    if any("server_mgr.invocation=" in arg for arg in options):
        raise ValueError("Docker launch invocation label is provided by the controller")
    for option, value in (
        ("--name", context["container"]),
        ("--label", "server_mgr.mode=" + context["mode"]),
        ("--label", "server_mgr.instance=" + context["instance_id"]),
        ("--gpus", '"' + "device=" + ",".join(context["gpu_uuids"]) + '"'),
    ):
        occurrences = [i for i, arg in enumerate(options) if arg == option]
        if option == "--label":
            matches = [options[i + 1] for i in occurrences if i + 1 < len(options)
                       and options[i + 1].partition("=")[0] == value.partition("=")[0]]
        else:
            matches = [options[i + 1] for i in occurrences if i + 1 < len(options)]
        if matches != [value] or any(arg.startswith(option + "=") for arg in options):
            raise ValueError("Docker launch requires canonical instance name, labels and GPU binding")
        index = next(i for i in occurrences if i + 1 < len(options) and options[i + 1] == value)
        positions.update((index, index + 1))
        canonical.extend((option, value))
    if "--rm" not in options or any(arg in {"-d", "--detach", "--privileged"} or arg.startswith(
            ("--detach=", "--privileged=", "--device")) for arg in options):
        raise ValueError("Docker launch must run the selected container in the foreground")
    return [*argv[:2], *canonical, *(arg for i, arg in enumerate(options) if i not in positions)]


def main():
    directory, filename, action = sys.argv[1:]
    directory = Path(directory)
    context = json.loads(os.environ.pop("SERVER_MGR_INSTANCE_CONTEXT", "null"))
    args = (context,) if context else ()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("mode_adapter", directory / filename)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    if action == "run":
        launch = adapter.build_launch(*args)
        argv, cwd, env = launch["argv"], launch["cwd"], launch["env"]
        if not argv or not all(isinstance(item, str) for item in argv) or not Path(argv[0]).is_absolute():
            raise ValueError("build_launch.argv must begin with an absolute executable")
        if not Path(cwd).is_absolute() or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise ValueError("build_launch requires an absolute cwd and string environment")
        ports = [(("127.0.0.1" if host == "localhost" else host), port)
                 for host, port in adapter.listen_ports(*args)]
        declared = json.loads(os.environ.pop("SERVER_MGR_LISTEN_PORTS", "null"))
        env.pop("SERVER_MGR_LISTEN_PORTS", None)
        if declared is not None and json.loads(json.dumps(ports)) != declared:
            raise ValueError("Adapter listener declarations changed since preflight")
        check_ports(ports)
        if context:
            if context["container"]:
                argv = validate_container(argv, context)
                invocation = os.environ.get("INVOCATION_ID")
                if not invocation:
                    raise ValueError("A systemd InvocationID is required for Docker launch")
                argv = [*argv[:2], "--label", "server_mgr.invocation=" + invocation, *argv[2:]]
            else:
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = ",".join(context["gpu_uuids"])
        recover = getattr(adapter, "recover_before_launch", None)
        if recover:
            recover(*args)
        os.umask(0o077)
        os.chdir(cwd)
        # Do not log environment or arguments: adapters can reference private credentials.
        print("server_mgr: exec prepared mode recipe", flush=True)
        os.execve(argv[0], argv, env)
    else:
        if action == "ports":
            result = {"listen_ports": adapter.listen_ports(*args)}
        else:
            result = adapter.check(*args) if action == "check" else adapter.probe(*args)
            if not isinstance(result, dict):
                raise ValueError("adapter hooks must return objects")
            if action == "check":
                result["listen_ports"] = adapter.listen_ports(*args)
            if action == "probe":
                for key in ("healthy", "accepting_requests", "busy"):
                    if type(result.get(key)) is not bool:
                        raise ValueError("probe must return boolean " + key)
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
