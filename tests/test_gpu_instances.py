"""GPU assignment and operation fixtures with no user systemd manager or NVIDIA runtime."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from server_manager.core import Controller, ManagerError, Systemd, boot_id, pid_identity, write_json
from server_manager.operations import operation_record, submit
from test_controller import ROOT, load_file, make_project

GPU_A, GPU_B, GPU_C = "GPU-TEST-A", "GPU-TEST-B", "GPU-TEST-C"
FROZEN_VALUE = "fixture-value-for-local-adapter"
HOOK = '''
import os
from pathlib import Path
import sys

def check(context):
    if context["settings"].get("blocked"):
        raise ValueError("fixture check failure")
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    return {"runtime": context["runtime"], "gpu_uuids": context["gpu_uuids"],
            "setting": context["settings"].get("evidence")}

def listen_ports(context):
    return [("127.0.0.1", context["settings"]["port"])]

def probe(context):
    return {"healthy": not context["settings"].get("unready", False),
            "accepting_requests": False, "busy": True}

def build_launch(context):
    from json import dumps
    runtime = Path(context["runtime"])
    runtime.mkdir(parents=True, exist_ok=True)
    output = runtime / "launch-evidence.json"
    code = "import json, os; open(" + repr(str(output)) + ", 'w').write(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], " + repr(context["instance_id"]) + "]))"
    return {"argv": [sys.executable, "-c", code], "cwd": str(runtime), "env": dict(os.environ)}
'''


def add_mode(project, identifier, allocations):
    directory = project / "modes" / identifier
    directory.mkdir()
    cfg = (f'id = "{identifier}"\n[control]\nversion = 2\ninterpreter = ".venv/bin/python"\n'
           'adapter = "mode.py"\nstartup_timeout_seconds = 0.1\n')
    for allocation, (gpu_aliases, port) in allocations.items():
        cfg += (f"\n[allocations.{allocation}]\ngpus = {json.dumps(gpu_aliases)}\n"
                f'[allocations.{allocation}.settings]\nport = {port}\nevidence = "{FROZEN_VALUE}"\n')
    (directory / "mode.toml").write_text(cfg)
    (directory / "mode.py").write_text(HOOK)
    (directory / ".venv/bin").mkdir(parents=True)
    (directory / ".venv/bin/python").symlink_to(sys.executable)
    for command in ("start", "stop", "status", "force-stop", "launch"):
        (directory / (command + ".sh")).symlink_to("../../scripts/mode-entry.sh")
    return directory


class FakeSystemd:
    def __init__(self):
        self.units = {}
        self.calls = []

    def live_names(self):
        return {name for name, props in self.units.items() if props["ActiveState"] == "active"}

    def show(self, mode):
        return self.units.get(mode.unit, {"ActiveState": "inactive", "LoadState": "not-found"})

    def start(self, mode, nonce, stop_seconds, attempt):
        self.calls.append(("start", mode.instance_id))
        args = "--instance " + mode.instance if mode.instance else ""
        launch = mode.directory / "launch.sh"
        self.units[mode.unit] = {
            "Id": mode.unit, "Description": attempt, "ActiveState": "active", "LoadState": "loaded",
            "MainPID": "0", "Transient": "yes", "KillMode": "control-group", "Restart": "no",
            "TimeoutStopUSec": f"{stop_seconds}s", "InvocationID": uuid4().hex,
            "ControlGroup": f"/user.slice/user@{os.getuid()}.service/app.slice/{mode.unit}",
            "ExecStart": f"{{ path={launch} ; argv[]={launch} {args} ; }}",
        }
        if mode.context["settings"].get("crash"):
            self.units[mode.unit]["ActiveState"] = "failed"
            raise ManagerError("fixture startup failure")

    def stop(self, mode, force, expected):
        assert self.units[mode.unit]["InvocationID"] == expected
        self.calls.append(("force-stop" if force else "stop", mode.instance_id))
        self.units[mode.unit] = {**self.units[mode.unit], "ActiveState": "inactive"}


class FixtureController(Controller):
    def __init__(self, root, backend):
        super().__init__(root, backend)
        self.procs = []
        self.checked = []
        self.released = []

    def compute(self):
        return self.procs

    def devices(self, gpus=None):
        selected = self.configured_gpus() if gpus is None else gpus
        return {gpu: {"memory_used_mib": 0, "memory_total_mib": 32768} for gpu in selected}

    def machine_check(self, mode):
        self.checked.append(mode.instance_id)

    def wait_idle(self, gpus=None):
        self.released.append(set(gpus))
        return super().wait_idle(gpus)


class GPUFixtureTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.project = make_project(directory)
        shutil.rmtree(self.project / "modes")
        (self.project / "modes").mkdir()
        (self.project / "machine.toml").write_text(
            '[gpu]\nuuids = ["GPU-TEST-A", "GPU-TEST-B", "GPU-TEST-C"]\n'
            'released_memory_max_mib = 40\nrelease_timeout_seconds = 0\n'
            '[gpu.aliases]\na = "GPU-TEST-A"\nb = "GPU-TEST-B"\nc = "GPU-TEST-C"\n'
            '[lifecycle]\nstop_timeout_seconds = 5\n')
        shutil.copy2(ROOT / "scripts/adapter-runner.py", self.project / "scripts")
        self.backend = FakeSystemd()
        self.controller = FixtureController(self.project, self.backend)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]

    def install(self, name, entries):
        return add_mode(self.project, name, {allocation: (gpus, self.port + offset)
                                             for allocation, (gpus, offset) in entries.items()})

    def target(self, mode, gpus, instance=None):
        c = self.controller
        return c.select(c.mode(mode), gpus=gpus, instance=instance)

    def test_disjoint_same_mode_instances_and_whole_combo_replacement(self):
        c = self.controller
        self.install("fixture", {"dual": (["b", "a"], 0), "single-a": (["a"], 0), "single-c": (["c"], -1)})
        dual = self.target("fixture", ["a", "b"])
        apart = self.target("fixture", ["c"])
        partial = self.target("fixture", ["a"])
        self.assertEqual(dual.gpus, (GPU_B, GPU_A))
        self.assertTrue(c.switch(dual)["busy"])
        self.assertTrue(c.switch(apart)["busy"])
        self.assertTrue(c.switch(apart)["unchanged"])
        self.assertEqual(len(c.status()["instances"]), 2)
        plan = c.plan(partial)
        self.assertTrue(plan["preflight"]["passed"], plan)
        self.assertEqual(plan["affected_gpu_uuids"], [GPU_A, GPU_B])
        self.assertEqual([item["instance_id"] for item in plan["victims"]], [dual.instance_id])
        self.assertTrue(c.switch(partial, plan_fingerprint=plan["fingerprint"])["healthy"])
        self.assertEqual(self.backend.calls, [("start", dual.instance_id), ("start", apart.instance_id),
                                               ("stop", dual.instance_id), ("start", partial.instance_id)])
        self.assertEqual(c.released[-1], {GPU_A, GPU_B})
        self.assertEqual(c.gpu_status()[GPU_B]["instances"], [])
        self.assertTrue(c.status(instance=apart.instance_id)["instances"][0]["healthy"])

    def test_partial_gpu_filter_and_multi_owner_stop(self):
        c = self.controller
        self.install("fixture", {"dual": (["a", "b"], 0), "single": (["c"], -1)})
        dual, single = self.target("fixture", ["a", "b"]), self.target("fixture", ["c"])
        c.switch(dual)
        c.switch(single)
        self.assertEqual([item["instance_id"] for item in c.status(gpus=["b"])["instances"]], [dual.instance_id])
        with self.assertRaisesRegex(ManagerError, "Multiple instances"):
            c.stop(c.mode("fixture"))
        c.stop(gpus=["b"])
        self.assertEqual(c.released[-1], {GPU_A, GPU_B})
        self.assertTrue(c.status(instance=single.instance_id)["instances"][0]["healthy"])
        c.switch(dual)
        self.assertEqual(len(c.stop(gpus=["b", "c"])["instances"]), 2)
        self.assertEqual(c.released[-1], {GPU_A, GPU_B, GPU_C})

    def test_retained_ports_and_unknown_processes_are_scoped(self):
        c = self.controller
        self.install("fixture", {"one": (["a"], 0), "retained": (["c"], -1), "collision": (["b"], -1)})
        start = self.target("fixture", ["a"])
        c.procs = [{"gpu": GPU_C, "pid": 99, "cgroup": "/unknown"}]
        self.assertTrue(c.switch(start)["healthy"])
        with self.assertRaisesRegex(ManagerError, "Unmanaged GPU"):
            c.switch(self.target("fixture", ["c"]))
        c.procs.clear()
        retain = self.target("fixture", ["c"])
        c.switch(retain)
        before = list(self.backend.calls)
        collision = self.target("fixture", ["b"])
        self.assertEqual(c.plan(collision)["conflicts"][0]["kind"], "port_conflict")
        with self.assertRaisesRegex(ManagerError, "retained instance"):
            c.switch(collision)
        self.assertEqual(self.backend.calls, before)

    def test_stale_plan_and_failed_start_do_not_interrupt_unrelated_instance(self):
        c = self.controller
        self.install("fixture", {"dual": (["a", "b"], 0), "solo": (["c"], -1), "target": (["a"], -2)})
        dual, solo, target = (self.target("fixture", names) for names in (["a", "b"], ["c"], ["a"]))
        c.switch(dual)
        c.switch(solo)
        saved_plan = c.plan(target)["fingerprint"]
        c.switch(dual, restart=True)
        snapshot = list(self.backend.calls)
        with self.assertRaisesRegex(ManagerError, "plan no longer matches"):
            c.switch(target, plan_fingerprint=saved_plan)
        self.assertEqual(self.backend.calls, snapshot)
        target.context["settings"]["unready"] = True
        target.control["startup_timeout_seconds"] = 0
        with self.assertRaisesRegex(ManagerError, "Startup timed out"):
            c.switch(target)
        self.assertEqual(self.backend.calls[-3:], [("stop", dual.instance_id), ("start", target.instance_id),
                                                     ("force-stop", target.instance_id)])
        self.assertEqual(c.released[-1], {GPU_A})
        self.assertTrue(c.status(instance=solo.instance_id)["instances"][0]["healthy"])

    def test_runner_reads_independent_immutable_instance_context_and_gpu_order(self):
        c = self.controller
        path = self.install("fixture", {"dual": (["b", "a"], 0), "solo": (["c"], -1)})
        dual, solo = self.target("fixture", ["a", "b"], "custom"), self.target("fixture", ["c"])
        c.switch(dual)
        c.switch(solo)
        config = path / "mode.toml"
        config.write_text(config.read_text().replace(FROZEN_VALUE, "different-new-setting"))
        for name, target in ((dual.instance_id, dual), (solo.instance_id, solo)):
            saved = c.binding(name)
            self.assertNotEqual(dual.runtime, solo.runtime)
            self.assertNotEqual(c.listen_ports(dual), c.listen_ports(solo))
            self.assertEqual(c.adapter(saved, "check")["setting"], FROZEN_VALUE)
            self.assertEqual(c.adapter(saved, "check")["runtime"], str(target.runtime))
            env = saved.hook_environment(dict(os.environ, CUDA_VISIBLE_DEVICES="incorrect"))
            env["SERVER_MGR_LISTEN_PORTS"] = json.dumps(saved.ports)
            subprocess.run([sys.executable, str(self.project / "scripts/adapter-runner.py"),
                            str(saved.directory), "mode.py", "run"], env=env, check=True, capture_output=True)
            self.assertEqual(json.loads((saved.runtime / "launch-evidence.json").read_text()),
                             [",".join(saved.gpus), name])

    def test_gpu_locks_overlap_across_processes(self):
        c = self.controller
        code = ("from server_manager.core import Controller; import sys; "
                "c=Controller(sys.argv[1]); "
                "exec('with c.lock(\\\"fixture\\\", \\\"other\\\", [sys.argv[2]]):\\n pass')")
        with c.lock("fixture", "parent", [GPU_A, GPU_B]):
            for gpu, success in ((GPU_A, False), (GPU_C, True)):
                result = subprocess.run([sys.executable, "-c", code, str(self.project), gpu], cwd=ROOT,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode == 0, success, result.stderr)
                if not success:
                    self.assertIn("Another lifecycle operation holds", result.stderr)

    def test_stop_conflicts_with_in_flight_start_even_before_binding(self):
        c = self.controller
        self.install("fixture", {"dual": (["a", "b"], 0)})
        with c.lock("switch", "fixture--dual", [GPU_A, GPU_B], ["fixture--dual"]):
            with self.assertRaisesRegex(ManagerError, "lifecycle operation"):
                c.stop(gpus=["b"])
            with self.assertRaisesRegex(ManagerError, "lifecycle operation"):
                c.stop(c.mode("fixture"), instance="dual")
            with self.assertRaisesRegex(ManagerError, "lifecycle operation"):
                c.stop(all_instances=True)
            self.assertTrue(c.stop(gpus=["c"])["already_stopped"])

    def test_legacy_exclusive_lock_blocks_new_scoped_mutation(self):
        c = self.controller
        c.state.mkdir(parents=True)
        with (c.state / "lock").open("a") as external:
            fcntl.flock(external, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(ManagerError, "legacy full-pool lock"):
                with c.lock("stop", "fixture--dual", [GPU_A, GPU_B]):
                    self.fail("legacy holder must exclude this mutation")

    def test_docker_uses_exact_gpu_binding_and_distinct_instance_identity(self):
        c = self.controller
        directory = self.install("docker-test", {"dual": (["b", "a"], 0)})
        config = directory / "mode.toml"
        config.write_text(config.read_text().replace("[control]", '[control]\nruntime = "docker"'))
        mode = self.target("docker-test", ["a", "b"], "first")
        runner = load_file("fixture_docker_runner", ROOT / "scripts/adapter-runner.py")
        argv = ["/usr/bin/docker", "run", "--rm", "--name", "server-mgr-docker-test--first",
                "--label", "server_mgr.mode=docker-test", "--label", "server_mgr.instance=docker-test--first",
                "--gpus", '"device=GPU-TEST-B,GPU-TEST-A"', "fixture-image"]
        checked = runner.validate_container(argv, mode.context)
        self.assertEqual(checked[2:4], ["--name", mode.container])
        self.assertIn('"device=GPU-TEST-B,GPU-TEST-A"', checked[:-1])
        with self.assertRaisesRegex(ValueError, "GPU binding"):
            runner.validate_container([*argv[:-2], "all", argv[-1]], mode.context)
        with self.assertRaisesRegex(ValueError, "instance name"):
            runner.validate_container([item.replace("--first", "--second") for item in argv], mode.context)
        label = {"server_mgr.mode": mode.id, "server_mgr.instance": mode.instance_id}
        metadata = [{"Id": "a" * 64, "Config": {"Labels": label}, "State": {"Running": True}}]
        with patch("server_manager.core.run", return_value=Mock(returncode=0, stdout=json.dumps(metadata))):
            self.assertTrue(Systemd().docker_state(mode)["label_ok"])
            other = self.target("docker-test", ["a", "b"], "second")
            self.assertFalse(Systemd().docker_state(other)["label_ok"])

    def test_docker_stop_refuses_a_replaced_container(self):
        c = self.controller
        directory = self.install("docker-test", {"dual": (["a", "b"], 0)})
        config = directory / "mode.toml"
        config.write_text(config.read_text().replace("[control]", '[control]\nruntime = "docker"'))
        mode = self.target("docker-test", ["a", "b"])
        self.backend.docker_state = Mock(return_value={"id": "b" * 64, "label_ok": True})
        self.backend.docker_remove = Mock()
        with self.assertRaisesRegex(ManagerError, "Container identity changed"):
            c.stop_one(mode, expected_container_id="a" * 64)
        self.backend.docker_remove.assert_not_called()
        self.assertEqual(self.backend.calls, [])

    def test_zombie_worker_is_reported_interrupted_before_reaping(self):
        c = self.controller
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(process.wait, timeout=5)
        operation_id = uuid4().hex
        write_json(c.state / "operations" / (operation_id + ".json"),
                   {"operation_id": operation_id, "stage": "loading", "pid": process.pid,
                    "pid_start": pid_identity(process.pid), "boot_id": boot_id()})
        self.assertTrue(operation_record(c.state, operation_id)["in_progress"])
        process.kill()
        deadline = time.monotonic() + 5
        while operation_record(c.state, operation_id)["in_progress"] and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(operation_record(c.state, operation_id)["stage"], "interrupted")

    def test_retry_of_operation_keeps_accepted_id_and_failed_preflight_evidence(self):
        c = self.controller
        first = submit(c, "switch", "fixture-retry", {"mode": "missing"})
        again = submit(c, "switch", "fixture-retry", {"mode": "missing"})
        self.assertEqual(first["operation_id"], again["operation_id"])
        with self.assertRaisesRegex(ManagerError, "different operation"):
            submit(c, "stop", "fixture-retry", {})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            report = operation_record(c.state, first["operation_id"])
            if not report["in_progress"]:
                break
            time.sleep(0.01)
        self.assertEqual(report["stage"], "failed")
        self.assertIn("Unknown mode", report["error"])


if __name__ == "__main__":
    unittest.main()
