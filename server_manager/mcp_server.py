"""Optional per-machine MCP facade for the shared controller."""
import argparse
from hmac import compare_digest
import ipaddress
import json
import os
from pathlib import Path
from typing import Any
import re
import stat
import subprocess
from urllib.parse import urlsplit

from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import PlainTextResponse
import uvicorn

from .allocation import resolve_gpus
from .core import Controller, ManagerError, USER_BUS_UNAVAILABLE, UserBusUnavailable
from .operations import operation_record, submit

PERMISSIONS = {"read": 1, "control": 2, "force": 3}
INSTANCE_FIELDS = ("mode", "instance", "instance_id", "allocation", "gpu_uuids", "unit",
                   "state", "healthy", "accepting_requests", "busy", "unchanged")
OPERATION_FIELDS = ("operation_id", "action", "target", "stage", "in_progress", "last_stage",
                    "started_at", "updated_at", "affected_gpu_uuids", "invocation_id", "error_code")
LOG_LIMIT = 32 * 1024


def fields(source, names):
    return {key: source[key] for key in names if key in source}


def public_operation(record):
    result = fields(record, OPERATION_FIELDS)
    if "result" in record:
        result["result"] = fields(record["result"], (*INSTANCE_FIELDS, "stopped", "already_stopped"))
        if "instances" in record["result"]:
            result["result"]["instances"] = [fields(item, (*INSTANCE_FIELDS, "stopped", "forced"))
                                             for item in record["result"]["instances"]]
    if record.get("error_code") == "user_bus_unavailable":
        result["error"] = USER_BUS_UNAVAILABLE
    elif "error" in record:
        result["error"] = "Lifecycle operation failed. Inspect the local operation record."
    return result


def token_file(filename):
    fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "r") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ManagerError("MCP token file must be a regular owner-only file")
        try:
            tokens = json.loads(stream.read(16384))
        except ValueError as error:
            raise ManagerError("Invalid MCP token file JSON") from error
    if (not isinstance(tokens, dict) or not tokens or set(tokens) - PERMISSIONS.keys()
            or any(not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_~+./=-]{32,512}", token)
                   for token in tokens.values()) or len(set(tokens.values())) != len(tokens)):
        raise ManagerError("Use unique bearer tokens (32–512 characters) under read, control or force")
    return tokens


def permission(headers, tokens):
    values = headers.getlist("authorization")
    if len(values) != 1:
        return 0
    scheme, _, token = values[0].partition(" ")
    if scheme.lower() != "bearer" or not token.isascii():
        return 0
    result = 0
    for scope, secret in tokens.items():
        if compare_digest(secret, token):
            result = PERMISSIONS[scope]
    return result


class AuthenticatedHTTP:
    def __init__(self, app, tokens, hosts, origins):
        self.app = app
        self.tokens = tokens
        self.hosts = hosts
        self.origins = origins

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        from starlette.datastructures import Headers

        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        origins = headers.getlist("origin")
        if len(hosts) != 1 or hosts[0] not in self.hosts:
            response = PlainTextResponse("Host not allowed", status_code=421)
        elif origins and (len(origins) != 1 or origins[0] not in self.origins):
            response = PlainTextResponse("Origin not allowed", status_code=403)
        elif not permission(headers, self.tokens):
            response = PlainTextResponse("Bearer authorization required", status_code=401,
                                         headers={"WWW-Authenticate": "Bearer"})
        else:
            await self.app(scope, receive, send)
            return
        await response(scope, receive, send)


def server(root, tokens=None):
    mcp = MCPServer("AetherSwitch", instructions="Inspect and change GPU-bound instances on this machine. "
                    "Use plan_switch before selecting resources and poll operation after a mutation is accepted.")

    def authorize(ctx, required="read"):
        request = ctx.request_context.request if tokens is not None else None
        if tokens is not None and (request is None or permission(request.headers, tokens) < PERMISSIONS[required]):
            raise ToolError("Bearer token lacks the required permission")
        return Controller(root)

    def mutate(ctx, required, action, key, **request):
        controller = authorize(ctx, required)
        try:
            return public_operation(submit(controller, action, key, request))
        except ManagerError as error:
            raise ToolError(str(error)) from error

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def gpus(ctx: Context, gpus: list[str] | None = None) -> dict[str, Any]:
        """List configured GPU UUIDs, aliases, usage and current bindings."""
        try:
            return authorize(ctx).gpu_status(gpus)
        except UserBusUnavailable as error:
            raise ToolError(str(error)) from error

    @mcp.tool(name="list", structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def list_modes(ctx: Context, mode: str | None = None, gpus: list[str] | None = None) -> dict[str, Any]:
        """List deployed recipes and their supported GPU selections."""
        controller = authorize(ctx)
        modes = controller.recipe_list(controller.mode(mode) if mode else None)
        if gpus is not None:
            selected = set(resolve_gpus(controller.machine, gpus))
            modes = [item for item in modes if any(set(uuids) == selected for uuids in item["allocations"].values())]
        return {"modes": modes}

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def status(ctx: Context, mode: str | None = None, gpus: list[str] | None = None,
               instance: str | None = None) -> dict[str, Any]:
        """Read instance health, request acceptance, busy state and operations."""
        controller = authorize(ctx)
        try:
            info = controller.status(controller.mode(mode) if mode else None, gpus, instance)
        except UserBusUnavailable as error:
            raise ToolError(str(error)) from error
        return {"instances": [fields(item, INSTANCE_FIELDS) for item in info["instances"]],
                "gpus": info["gpus"], "operations": [public_operation(item) for item in info["operations"][:25]],
                "has_conflicts": bool(info["conflicts"])}

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def plan_switch(ctx: Context, mode: str, gpus: list[str] | None = None, allocation: str | None = None,
                    instance: str | None = None, restart: bool = False) -> dict[str, Any]:
        """Preflight a GPU assignment and show the affected instances and state fingerprint."""
        controller = authorize(ctx)
        target = controller.select(controller.mode(mode), gpus, allocation, instance)
        result = controller.plan(target, restart=restart)
        # Adapters can produce arbitrary diagnostics. Remote clients receive the failed check category.
        result["conflicts"] = [item["kind"] for item in result["conflicts"]]
        return result

    @mcp.tool(structured_output=True, annotations={"destructiveHint": True, "idempotentHint": True, "openWorldHint": False})
    def switch(ctx: Context, mode: str, idempotency_key: str, gpus: list[str] | None = None,
               allocation: str | None = None, instance: str | None = None,
               plan_fingerprint: str | None = None) -> dict[str, Any]:
        """Accept a switch operation and return its persistent operation ID."""
        return mutate(ctx, "control", "switch", idempotency_key, mode=mode, gpus=gpus,
                      allocation=allocation, instance=instance, plan_fingerprint=plan_fingerprint)

    @mcp.tool(structured_output=True, annotations={"destructiveHint": True, "idempotentHint": True, "openWorldHint": False})
    def restart(ctx: Context, mode: str, idempotency_key: str, gpus: list[str] | None = None,
                allocation: str | None = None, instance: str | None = None,
                plan_fingerprint: str | None = None) -> dict[str, Any]:
        """Accept an explicit restart, including a healthy or busy same-instance binding."""
        return mutate(ctx, "control", "restart", idempotency_key, mode=mode, gpus=gpus,
                      allocation=allocation, instance=instance, plan_fingerprint=plan_fingerprint)

    @mcp.tool(structured_output=True, annotations={"destructiveHint": True, "idempotentHint": True, "openWorldHint": False})
    def stop(ctx: Context, idempotency_key: str, mode: str | None = None, gpus: list[str] | None = None,
             instance: str | None = None, all_instances: bool = False) -> dict[str, Any]:
        """Accept a graceful stop. Specify the intended instance when several match."""
        return mutate(ctx, "control", "stop", idempotency_key, mode=mode, gpus=gpus,
                      instance=instance, all_instances=all_instances)

    @mcp.tool(structured_output=True, annotations={"destructiveHint": True, "idempotentHint": True, "openWorldHint": False})
    def force_stop(ctx: Context, idempotency_key: str, mode: str | None = None, gpus: list[str] | None = None,
                   instance: str | None = None, all_instances: bool = False) -> dict[str, Any]:
        """Accept an immediate stop restricted to the owned unit and container."""
        return mutate(ctx, "force", "force-stop", idempotency_key, mode=mode, gpus=gpus,
                      instance=instance, all_instances=all_instances)

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def operations(ctx: Context, limit: int = 25) -> dict[str, Any]:
        """Read recent operation receipts and worker liveness."""
        controller = authorize(ctx)
        if not 1 <= limit <= 100:
            raise ValueError("limit must be from 1 to 100")
        return {"operations": [public_operation(item) for item in controller.operations()[:limit]]}

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def operation(ctx: Context, operation_id: str) -> dict[str, Any]:
        """Read one operation receipt by its returned ID."""
        return public_operation(operation_record(authorize(ctx).state, operation_id))

    @mcp.tool(structured_output=True, annotations={"readOnlyHint": True, "openWorldHint": False})
    def logs(ctx: Context, mode: str | None = None, instance: str | None = None, lines: int = 80) -> dict[str, Any]:
        """Read a bounded tail of the selected instance's server log."""
        controller = authorize(ctx)
        if not 1 <= lines <= 200:
            raise ValueError("lines must be from 1 to 200")
        path = controller.logfile(controller.mode(mode) if mode else None, instance=instance)
        if path.resolve() != path:
            raise ValueError("The server log path must stay in its instance runtime")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("The server log must be a regular file")
            size = stream.seek(0, os.SEEK_END)
            stream.seek(max(0, size - LOG_LIMIT))
            data = stream.read(LOG_LIMIT).decode("utf-8", errors="replace")
        if size > LOG_LIMIT:
            data = data.partition("\n")[2]
        for token in (tokens or {}).values():
            data = data.replace(token, "[redacted]")
        return {"lines": data.splitlines()[-lines:], "truncated_bytes": size > LOG_LIMIT}

    return mcp


def serve_http(root, tokens, host, port, allowed_hosts=(), allowed_origins=(), cert=None, key=None):
    loopback = ipaddress.ip_address(host).is_loopback
    if bool(cert) != bool(key) or (not loopback and not cert):
        raise ManagerError("Direct non-loopback MCP requires --tls-cert and --tls-key")
    if not loopback and not allowed_hosts:
        raise ManagerError("Direct non-loopback MCP requires an explicit --allow-host")
    default_hosts = [f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"] if loopback else []
    hosts = sorted(set(default_hosts + list(allowed_hosts)))
    if any(not re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?", name) for name in hosts):
        raise ManagerError("Each allowed Host must be a literal hostname or IP with optional port")
    scheme = "https" if cert else "http"
    origins = sorted(set([scheme + "://" + name for name in default_hosts] + list(allowed_origins)))
    for origin in origins:
        parsed = urlsplit(origin)
        if parsed.scheme not in ("http", "https") or parsed.netloc not in hosts or origin != f"{parsed.scheme}://{parsed.netloc}":
            raise ManagerError("Each allowed Origin must match an allowed Host and include a scheme")
    security = TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins)
    app = server(root, tokens).streamable_http_app(json_response=True, stateless_http=True,
                                                   max_request_body_size=65536, transport_security=security)
    uvicorn.run(AuthenticatedHTTP(app, tokens, hosts, origins), host=host, port=port,
                ssl_certfile=cert, ssl_keyfile=key, proxy_headers=False, access_log=False)


def main():
    parser = argparse.ArgumentParser(description="AetherSwitch MCP server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token-file")
    parser.add_argument("--allow-host", action="append", default=[])
    parser.add_argument("--allow-origin", action="append", default=[])
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    args = parser.parse_args()
    try:
        root = Path(__file__).resolve().parent.parent
        if args.transport == "stdio":
            server(root).run("stdio")
        else:
            if not args.token_file or not 1 <= args.port <= 65535:
                raise ManagerError("HTTP requires --token-file and a port from 1 to 65535")
            serve_http(root, token_file(args.token_file), args.host, args.port, args.allow_host, args.allow_origin,
                       args.tls_cert, args.tls_key)
    except (ManagerError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
