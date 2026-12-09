# Controller and adapter contract

The project entry point is `mgr` → `server_manager/`. The controller uses Python's standard library and user systemd transient services. The CLI requires no controller daemon. An optional per-host [MCP gateway](mcp.md) adds stdio/Streamable HTTP tools and one-shot operation workers; all entry points use this same controller.

## Switch sequence

1. Resolve one declared, ordered GPU allocation and identify all overlapping old instances. A partially overlapping multi-GPU combination is displaced in full.
2. Take nonblocking locks for the target and the full GPU sets of every displaced instance, plus instance identities. Disjoint operations may coexist; status/log queries do not wait for mutation locks.
3. Recheck unit properties, absolute ExecStart, user cgroup, InvocationID and process identities. Unknown ownership blocks mutation; unknown compute processes on the affected GPUs are never killed.
4. Check model mount UUID, selected GPUs, target recipe/environment and host-wide listener conflicts. Only displaced instances' positively identified listeners can be reused. Reserve target ports across operations. Preflight failure leaves all old services running.
5. TERM each whole displaced cgroup; systemd KILLs leftovers after the shared timeout (default five seconds). Verify empty cgroups, original PID/starttime exit, NVML PID disappearance and release thresholds for affected GPUs. Other instances continue running.
6. Persist the target binding and create its transient unit. A one-use launch grant identifies this attempt and authorizes the internal foreground entry. Wait for the instance-specific probe before reporting readiness.

`force-stop` immediately KILLs the owned cgroup, then uses the same release verification. A failed start or interrupted startup wait cleans only the attempted mode, preserves logs, and does not replay work or reload the old mode. Arbitrary admin commands, driver faults and power loss can bypass normal control; they are not repaired automatically.

Selecting a healthy identical binding is a no-op even if it is busy. `restart` explicitly stops/reloads. A GPU-scoped stop stops each selected owner in full. Targetless `mgr stop` requires an unambiguous single instance; use explicit `--all` for a host-wide stop. See [allocation selection and migration](gpu-allocation.md).

## Deployment layout

```text
machine.toml                 # Operator hardware configuration; ignored
modes/<mode-id>/              # Operator application/environment; ignored
  README.md
  mode.toml
  mode.py                    # Adapter, configurable name
  .venv/                     # Mode-local Python
  start.sh       -> ../../scripts/mode-entry.sh
  status.sh      -> ../../scripts/mode-entry.sh
  stop.sh        -> ../../scripts/mode-entry.sh
  force-stop.sh  -> ../../scripts/mode-entry.sh
  launch.sh      -> ../../scripts/mode-entry.sh
.runtime/<mode-id>/           # Logs/state/cache/inputs/outputs; ignored
.runtime/instances/<mode-id>--<instance>/  # Version 2 instance runtime; ignored
.runtime/controller/          # Shared operation evidence; ignored
```

Prepare the interpreter and run `mgr register <mode-id>` to create links. Registration refuses independent lifecycle scripts instead of silently replacing them. Start validates that all links still point to the shared implementation. `launch.sh` is internal: use `start.sh` or `mgr switch`, never another systemd supervisor.

A minimum control declaration in the mode's TOML:

```toml
id = "example-mode"
enabled = false

[control]
version = 1
interpreter = ".venv/bin/python"
adapter = "mode.py"
startup_timeout_seconds = 900
check_timeout_seconds = 300
probe_timeout_seconds = 35
```

That is the legacy version 1 contract: no-argument hooks, existing unit/runtime names and exclusive ownership of the entire configured pool. It remains supported. Version 2 uses `version = 2`, `[allocations.<name>]` with an ordered `gpus` list, and optional allocation `settings`. The mode template and vLLM example demonstrate version 2; do not infer a reduced ownership set from an old adapter's private CUDA environment.

## Version 2 adapter context

Each version 2 hook accepts one context mapping. It contains `mode`, `instance`, `instance_id`, `allocation`, ordered `gpu_uuids`, absolute instance `runtime`, `settings`, optional container identity, and snapshots of `mode_config` and `machine_config`. These snapshots are private adapter inputs, not MCP output. Hooks must use the binding's GPU list, runtime, settings and listener ports rather than reread a shared file to decide placement.

Native execution sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` to the assigned UUIDs. A two-card recipe sees logical CUDA devices 0 and 1 in allocation order. Application-specific stage/helper mapping and child environments remain adapter responsibilities. Version 2 instances use `server-mgr-<mode-id>--<instance>.service` and independent runtime directories; version 1 names remain unchanged.

Saved bindings preserve the running configuration for status and ownership checks even when an operator edits a recipe. Launch grants are single-use and tied to the boot, controller process identity and attempted unit. A failed startup must not clean an unrelated invocation that happened to reuse the same name.

## Docker modes

A mode may declare `[control] runtime = "docker"` when its service runs containerized. The adapter returns a foreground `docker run --rm` argv, so container stdout streams into the unit log and the unit lifecycle follows the client. The mode-local interpreter still runs hooks on the host. Legacy containers retain the mode-based name and `server_mgr.mode` label; version 2 additionally binds the instance name, identity and selected GPU UUIDs. Use the canonical launch format validated by the shared runner.

Differences from native modes, all in the controller:

- The container name and label are the ownership proof for the container; a foreign container with the mode's name is reported, never removed.
- Stopping stops the unit (TERM reaches the container through the client), then removes the labeled container (`docker rm -f`) and verifies the container is gone, original identities exited and GPU release exactly like a native mode. A stale labeled container is cleaned even when its unit already disappeared.
- Container processes live in a `system.slice/docker-<id>.scope` cgroup outside the user unit. GPU processes in that scope count as managed only while the identified mode is live, and a container that outlives its unit surfaces as a status conflict.
- Container listeners can be root-owned. Preflight uses the positively identified container's actual published port mappings, or socket inodes that can be attributed to its cgroup. A static `listen_ports()` declaration alone does not establish ownership. A host-network listener that cannot be attributed is rejected before stopping the old instance.

## Unified-memory GPUs

Some devices (for example GB10-class unified memory) answer `[N/A]` for per-GPU memory accounting. When that happens the controller sums `nvidia-smi --query-compute-apps` allocations per GPU and uses the operator-declared `[gpu] memory_total_mib` from `machine.toml` as the capacity; release checks then mean "no compute processes hold allocations". `TimeoutStopSec` unit properties are compared as parsed timespans, not strings, so distributions that render `90s` as `1min 30s` verify correctly.

Machine-wide stop/release policy comes from `machine.toml`. The existing internal unit prefix `server-mgr-<mode-id>.service` and `SERVER_MGR_LAUNCH_TOKEN` are retained for compatibility; public branding does not require renaming running units.

## Adapter hooks

`adapter-runner.py` imports the adapter with its own interpreter, in a separate process. Hook output must be a dictionary; the runner emits one JSON object. Do not print secrets or unrelated text to stdout.

| Hook | Responsibility |
| --- | --- |
| `check(context) -> dict` | Validate prepared files, pinned versions, frozen application resources and final parameter combinations before stopping old instances. No CUDA initialization, preparation, generation or downloads. |
| `listen_ports(context) -> list` | Prepared IPv4 TCP `(host, port)` listeners, including request-scoped workers if needed. Used before stopping and again before exec; the declarations must agree. |
| `build_launch(context) -> dict` | Return `argv` (absolute executable first), absolute `cwd`, and a string-to-string `env`; writing this instance's runtime config is allowed. No systemd management, killing or exec. |
| `probe(context) -> dict` | Read-only checks for this instance's application/API; return boolean `healthy`, `accepting_requests`, `busy`. May include non-secret diagnostics. |
| `recover_before_launch(context)` | Optional application-owned settlement of positively identified interrupted jobs. Preserve original data; never replay. |

Omit `context` for version 1 hooks. Every hook runs in a separate process with the mode-local interpreter. Read-only hooks receive no visible CUDA devices; querying metadata with `nvidia-smi` and querying existing application endpoints remains possible.

`healthy` means initialized and matching the intended protocol/configuration. `accepting_requests` means currently able to accept another job; `busy` reports active work if the application exposes it. The vLLM/Strata samples do not report per-request occupancy: `busy=false` there does not mean there is no active generation.

The shared runner handles port binding with SO_REUSEADDR, umask, chdir and execve. The controller handles locking, mount/device identity, ownership, cgroup stop/kill, timeouts and resource handoff. Never source a mode environment or activate its venv in the controller parent.

Optional `server_manager.recipe` helpers implement TOML loading, local paths, dependency/file checks, explicit cache environments and proxy-free local JSON HTTP requests. They do not know any model family or business protocol. They expect an installed `modes/<id>/` layout; copy examples there before using them.

For adapters that inspect an operation ledger, `settled_operation(record_path, lock_path, terminal_states=..., event_terminal_states=..., require_io_closed=True, verify_result=...)` reads existing files under a nonblocking shared `flock`. The application must hold an exclusive lock while doing work or updating that record. Completion requires an allowed terminal state, explicit I/O closure when requested, known terminal events and an ACK count covering every event. Missing/malformed evidence or a held lock returns false. An optional adapter-owned callback verifies durable results while the lock is held; it must return literal `True`. The helper creates no files and acknowledges or resumes nothing. State names, application identity and durable-result policy remain in the adapter.

An adapter may include unsettled responsibilities in its `busy` result. This does not change the switch contract: switching to another mode still interrupts old work after target preflight; the controller does not wait for a busy mode to finish.

## Status and persistence

- Actual unit/cgroup/API state is authoritative. `.runtime/controller/operations/<operation-id>.json` contains progress with boot ID, PID and starttime; stale records are not treated as running operations. Legacy `operation.json` remains readable.
- stdout/stderr append the selected instance runtime's `server.log`; engine/task logs stay adapter-owned. Select an instance when several logs match.
- Stop evidence is the instance's `last-stop.json`; transitions append `.runtime/controller/events.jsonl`. Failed startup preserves a unit snapshot before cleanup. Private binding snapshots and idempotency receipts live under the controller runtime, never in Git.
- User systemd services depend on the user's manager. Decide separately whether linger is required after the last logout; AetherSwitch never changes linger or boot policy.
- MCP clients may filter session environment variables. When those variables are missing, control can identify an existing runtime directory and user bus owned by the current UID. It does not create a manager or change another user's session. Explicit operator environment values take precedence.
- Mount checks do not edit fstab, mount filesystems or alter DNS. Model files and GPU driver setup remain explicit operator work.
- The tool assumes a trusted operator and trusted adapter code. It is not an isolation boundary for untrusted tenants. API bind addresses and authentication are application decisions.
