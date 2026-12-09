"""Optional MCP integration tests using actual SDK clients and transports."""
from contextlib import asynccontextmanager
import importlib.metadata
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

from test_controller import ROOT, make_project

try:
    HAS_SDK = importlib.metadata.version("mcp") == "2.3.0"
except importlib.metadata.PackageNotFoundError:
    HAS_SDK = False

if HAS_SDK:
    import anyio
    import httpx2
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters
    from mcp.client.streamable_http import streamable_http_client

EXPECTED = {"gpus", "list", "status", "plan_switch", "switch", "restart", "stop", "force_stop",
            "operations", "operation", "logs"}
READ = "fixture-public-test-read-token-31-characters"
CONTROL = "fixture-public-test-control-token-31-characters"
FORCE = "fixture-public-test-force-token-31-characters"


@unittest.skipUnless(HAS_SDK, "Install requirements-mcp.txt to test the SDK transports")
class MCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.project = make_project(self.temp)
        # This fixture never calls the operator's systemd, Docker, findmnt or GPU driver.
        shutil.rmtree(self.project / "modes")
        (self.project / "modes").mkdir()
        fakebin = self.project / "fixture-bin"
        fakebin.mkdir()
        self.runtime_root = self.project / "fixture-runtime"
        runtime = self.runtime_root / str(os.getuid())
        runtime.mkdir(parents=True, mode=0o700)
        bus = self.enterContext(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
        bus.bind(str(runtime / "bus"))
        systemctl = fakebin / "systemctl"
        systemctl.write_text(
            "#!/bin/sh\n"
            '[ "$2" = list-units ] && [ -S "$XDG_RUNTIME_DIR/bus" ] && '
            '[ "$DBUS_SESSION_BUS_ADDRESS" = "unix:path=$XDG_RUNTIME_DIR/bus" ] || exit 5\n')
        systemctl.chmod(0o755)
        nvidia = fakebin / "nvidia-smi"
        nvidia.write_text(
            "#!/bin/sh\n"
            'if [ "$1" = "--query-gpu=uuid,memory.used,memory.total" ]; then\n'
            "    printf '%s\\n' 'GPU-REPLACE-FIRST, 0, 100' 'GPU-REPLACE-SECOND, 0, 100'\n"
            "fi\n")
        nvidia.chmod(0o755)
        self.environment = {**os.environ, "PATH": str(fakebin) + os.pathsep + os.environ["PATH"],
                            "XDG_RUNTIME_DIR": str(runtime),
                            "DBUS_SESSION_BUS_ADDRESS": "unix:path=" + str(runtime / "bus")}

    async def wait_for_terminal(self, client, operation_id):
        with anyio.fail_after(5):
            while True:
                result = await client.call_tool("operation", {"operation_id": operation_id})
                self.assertFalse(result.is_error, result)
                record = result.structured_content
                if not record["in_progress"]:
                    return record
                await anyio.sleep(0.02)

    async def test_real_stdio_latest_protocol_with_local_operation(self):
        code = """
import os
from pathlib import Path
import sys
from server_manager import core
from server_manager.mcp_server import server

assert not any(key in os.environ for key in core.USER_BUS_VARIABLES)
os.environ["PATH"] = sys.argv[2]
core.USER_RUNTIME_ROOT = Path(sys.argv[3])
server(Path(sys.argv[1])).run("stdio")
"""
        params = StdioServerParameters(command=sys.executable,
                                       args=["-B", "-c", code, str(self.project), self.environment["PATH"],
                                             str(self.runtime_root)],
                                       cwd=str(ROOT))
        async with Client(params) as client:
            listed = await client.list_tools()
            self.assertEqual({tool.name for tool in listed.tools}, EXPECTED)
            annotations = {tool.name: tool.annotations for tool in listed.tools}
            self.assertTrue(annotations["list"].read_only_hint)
            self.assertTrue(annotations["switch"].destructive_hint)
            result = await client.call_tool("list", {})
            self.assertEqual(result.structured_content, {"modes": []})
            status = await client.call_tool("status", {})
            self.assertFalse(status.is_error, status)
            self.assertEqual(len(status.structured_content["gpus"]), 2)
            receipt = await client.call_tool("stop", {"idempotency_key": "stdio-first"})
            self.assertFalse(receipt.is_error, receipt)
            op = await self.wait_for_terminal(client, receipt.structured_content["operation_id"])
            self.assertEqual(op["stage"], "complete", op)
            self.assertTrue(op["result"]["already_stopped"])
            (self.runtime_root / str(os.getuid()) / "bus").unlink()
            unavailable = await client.call_tool("status", {})
            self.assertTrue(unavailable.is_error)
            self.assertIn("User systemd bus unavailable", unavailable.content[0].text)

    def start_http(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        path = self.project / "tokens.json"
        path.write_text(json.dumps({"read": READ, "control": CONTROL, "force": FORCE}))
        path.chmod(0o600)
        # Delay one receipt after the real operation was accepted so a client can time out
        # between acceptance and response. The retry must resolve to the same record.
        code = """
from pathlib import Path
import sys
import time
import server_manager.mcp_server as mcp
submit = mcp.submit
def delayed(controller, action, key, request):
    result = submit(controller, action, key, request)
    if key == "retry-after-timeout":
        try:
            (controller.root / "delayed-first-request").touch(exist_ok=False)
        except FileExistsError:
            pass
        else:
            time.sleep(0.8)
    return result
mcp.submit = delayed
mcp.serve_http(Path(sys.argv[1]), mcp.token_file(sys.argv[2]), "127.0.0.1", int(sys.argv[3]))
"""
        logfile = self.enterContext((self.project / "fixture-http.log").open("w+"))
        process = subprocess.Popen([sys.executable, "-B", "-c", code, str(self.project), str(path), str(port)],
                                   cwd=ROOT, env=self.environment, stdout=logfile, stderr=logfile)

        def cleanup():
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

        self.addCleanup(cleanup)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and process.poll() is None:
            with socket.socket() as client:
                if client.connect_ex(("127.0.0.1", port)) == 0:
                    return f"http://127.0.0.1:{port}/mcp"
            time.sleep(0.02)
        logfile.seek(0)
        self.fail(logfile.read())

    @asynccontextmanager
    async def http_mcp(self, url, token, *, mode="auto"):
        async with httpx2.AsyncClient(headers={"Authorization": "Bearer " + token}) as http:
            transport = streamable_http_client(url, http_client=http)
            async with Client(transport, mode=mode) as client:
                yield client

    async def test_real_streamable_http_checks_host_origin_and_tool_permissions(self):
        url = self.start_http()
        async with httpx2.AsyncClient() as http:
            response = await http.post(url)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.headers["WWW-Authenticate"], "Bearer")
            headers = {"Authorization": "Bearer " + READ, "Host": "wrong.example"}
            self.assertEqual((await http.post(url, headers=headers)).status_code, 421)
            del headers["Host"]
            headers["Origin"] = "https://wrong.example"
            self.assertEqual((await http.post(url, headers=headers)).status_code, 403)
        async with self.http_mcp(url, READ) as reader:
            result = await reader.call_tool("list", {})
            self.assertEqual(result.structured_content, {"modes": []})
            denied = await reader.call_tool("stop", {"idempotency_key": "denied-read"})
            self.assertTrue(denied.is_error)
            self.assertIn("permission", denied.content[0].text)
        async with self.http_mcp(url, CONTROL, mode="legacy") as operator:
            denied = await operator.call_tool("force_stop", {"idempotency_key": "denied-force"})
            self.assertTrue(denied.is_error)
            result = await operator.call_tool("stop", {"idempotency_key": "allowed-control"})
            self.assertFalse(result.is_error, result)
            report = await self.wait_for_terminal(operator, result.structured_content["operation_id"])
            self.assertEqual(report["stage"], "complete", report)
        async with self.http_mcp(url, FORCE) as force:
            receipt = await force.call_tool("force_stop", {"idempotency_key": "allowed-force"})
            self.assertFalse(receipt.is_error, receipt)
            self.assertEqual((await self.wait_for_terminal(force, receipt.structured_content["operation_id"]))["stage"],
                             "complete")
        self.assertEqual(len(list((self.project / ".runtime/controller/operations").glob("*.json"))), 2)

    async def test_http_client_timeout_does_not_replay_operation(self):
        url = self.start_http()
        arguments = {"idempotency_key": "retry-after-timeout"}
        async with self.http_mcp(url, CONTROL) as client:
            with anyio.move_on_after(0.3) as timeout:
                await client.call_tool("stop", arguments)
            self.assertTrue(timeout.cancel_called)
        async with self.http_mcp(url, CONTROL) as client:
            receipt = await client.call_tool("stop", arguments)
            self.assertFalse(receipt.is_error, receipt)
            operation_id = receipt.structured_content["operation_id"]
            report = await self.wait_for_terminal(client, operation_id)
            self.assertEqual(report["stage"], "complete", report)
            same = await client.call_tool("stop", arguments)
            self.assertEqual(same.structured_content["operation_id"], operation_id)
            different = await client.call_tool("force_stop", arguments)
            self.assertTrue(different.is_error)
        records = list((self.project / ".runtime/controller/operations").glob("*.json"))
        self.assertEqual([item.stem for item in records], [operation_id])
